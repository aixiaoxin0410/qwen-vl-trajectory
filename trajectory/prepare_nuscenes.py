#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""nuScenes -> CAM_FRONT image + weak instruction + future 6x2 trajectory GT."""

from __future__ import annotations
import argparse, json, math
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np

NUM_POINTS = 6


@dataclass(frozen=True)
class RuleConfig:
    min_travel_m: float = 2.0
    straight_lateral_m: float = 1.2
    straight_yaw_deg: float = 8.0
    turn_yaw_deg: float = 18.0
    horizon_tolerance_s: float = 0.20


@dataclass(frozen=True)
class InstructionDecision:
    code: str
    text_zh: str
    detail: str
    terminal_lateral_m: float
    max_abs_lateral_m: float
    yaw_change_deg: float
    travel_m: float
    reason: str


def quaternion_to_rotation_matrix(q: Sequence[float]) -> np.ndarray:
    if len(q) != 4 or not np.isfinite(q).all():
        raise ValueError("quaternion must contain four finite values [w,x,y,z]")
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n == 0:
        raise ValueError("zero quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def global_pose_to_current_ego(current_pose, target_pose) -> Tuple[float, float, float]:
    pc = np.asarray(current_pose["translation"], dtype=np.float64)
    pt = np.asarray(target_pose["translation"], dtype=np.float64)
    if pc.shape != (3,) or pt.shape != (3,) or not np.isfinite([pc, pt]).all():
        raise ValueError("translations must be finite 3D vectors")
    rc = quaternion_to_rotation_matrix(current_pose["rotation"])
    rt = quaternion_to_rotation_matrix(target_pose["rotation"])
    local = rc.T @ (pt - pc)
    rel_r = rc.T @ rt
    yaw = math.atan2(rel_r[1, 0], rel_r[0, 0])
    return float(local[0]), float(local[1]), math.degrees(yaw)


def get_sample_data_and_pose(nusc, sample, channel):
    sd = nusc.get("sample_data", sample["data"][channel])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    return sd, pose


def extract_future(nusc, sample_token, pose_channel, num_points=NUM_POINTS):
    current_sample = nusc.get("sample", sample_token)
    current_sd, current_pose = get_sample_data_and_pose(
        nusc, current_sample, pose_channel
    )
    t0 = int(current_sd["timestamp"])
    future, cursor = [], current_sample.get("next", "")
    while cursor and len(future) < num_points:
        s = nusc.get("sample", cursor)
        sd, pose = get_sample_data_and_pose(nusc, s, pose_channel)
        dt = (int(sd["timestamp"]) - t0) / 1_000_000.0
        x, y, yaw = global_pose_to_current_ego(current_pose, pose)
        future.append(
            {
                "sample_token": s["token"],
                "t_s": round(dt, 4),
                "x_forward_m": round(x, 4),
                "y_left_m": round(y, 4),
                "relative_yaw_deg": round(yaw, 4),
                "global_translation": [float(v) for v in pose["translation"]],
            }
        )
        cursor = s.get("next", "")
    return {
        "current_sample": current_sample,
        "current_pose": current_pose,
        "future": future,
        "actual_horizon_s": future[-1]["t_s"] if future else 0.0,
    }


def classify_instruction(future_xy, final_yaw_deg, cfg):
    if len(future_xy) == 0:
        return InstructionDecision(
            "uncertain", "不确定", "missing_future", 0, 0, 0, 0, "没有未来轨迹"
        )
    pts = np.asarray(future_xy, dtype=np.float64)
    if (
        pts.ndim != 2
        or pts.shape[1] != 2
        or not np.isfinite(pts).all()
        or not math.isfinite(final_yaw_deg)
    ):
        raise ValueError("future_xy must be finite [N,2], with a finite final yaw")
    tail = min(3, len(pts))
    lateral = float(np.mean(pts[-tail:, 1]))
    max_lateral = float(np.max(np.abs(pts[:, 1])))
    travel = float(np.linalg.norm(pts[-1]))
    yaw = float(final_yaw_deg)
    common = dict(
        terminal_lateral_m=round(lateral, 4),
        max_abs_lateral_m=round(max_lateral, 4),
        yaw_change_deg=round(yaw, 4),
        travel_m=round(travel, 4),
    )
    if travel < cfg.min_travel_m:
        return InstructionDecision(
            "uncertain",
            "不确定",
            "low_motion",
            reason=f"净位移 {travel:.2f}m 太小",
            **common,
        )
    lat_on = abs(lateral) >= cfg.straight_lateral_m
    yaw_on = abs(yaw) >= cfg.straight_yaw_deg
    if not lat_on and not yaw_on:
        return InstructionDecision(
            "straight",
            "保持直行",
            "straight",
            reason=f"|y|={abs(lateral):.2f}, |yaw|={abs(yaw):.1f}",
            **common,
        )
    lat_sign = 0 if not lat_on else (1 if lateral > 0 else -1)
    yaw_sign = 0 if not yaw_on else (1 if yaw > 0 else -1)
    if lat_sign and yaw_sign and lat_sign != yaw_sign:
        return InstructionDecision(
            "uncertain",
            "不确定",
            "conflicting_motion",
            reason="横移与航向方向冲突",
            **common,
        )
    direction = lat_sign or yaw_sign
    if direction == 0:
        return InstructionDecision(
            "uncertain", "不确定", "weak_signal", reason="运动信号不足", **common
        )
    is_turn = abs(yaw) >= cfg.turn_yaw_deg
    if direction > 0:
        return InstructionDecision(
            "left",
            "向左行驶",
            "left_turn" if is_turn else "left_offset",
            reason=f"y={lateral:.2f}, yaw={yaw:.1f}",
            **common,
        )
    return InstructionDecision(
        "right",
        "向右行驶",
        "right_turn" if is_turn else "right_offset",
        reason=f"y={lateral:.2f}, yaw={yaw:.1f}",
        **common,
    )


def get_map_name(nusc, sample):
    scene = nusc.get("scene", sample["scene_token"])
    log = nusc.get("log", scene["log_token"])
    return str(log["location"])


def connected_lane_steps(nusc_map, start_lane, end_lane, max_depth=12) -> Optional[int]:
    if not start_lane or not end_lane:
        return None
    if start_lane == end_lane:
        return 0
    q, visited = deque([(start_lane, 0)]), {start_lane}
    while q:
        lane, depth = q.popleft()
        if depth >= max_depth:
            continue
        try:
            outgoing = nusc_map.get_outgoing_lane_ids(lane)
        except ValueError:
            outgoing = []
        for nxt in outgoing:
            if nxt == end_lane:
                return depth + 1
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, depth + 1))
    return None


def inspect_lane_relation(nusc_map, current_xy, future_xy, radius_m=5.0):
    try:
        a = nusc_map.get_closest_lane(
            float(current_xy[0]), float(current_xy[1]), radius=radius_m
        )
        b = nusc_map.get_closest_lane(
            float(future_xy[0]), float(future_xy[1]), radius=radius_m
        )
    except ValueError:
        a, b = "", ""
    if not a or not b:
        relation, steps = "lane_unavailable", None
    else:
        steps = connected_lane_steps(nusc_map, a, b)
        relation = (
            "same_lane_token"
            if steps == 0
            else ("connected_forward" if steps is not None else "not_connected")
        )
    return {
        "current_lane_token": a,
        "future_lane_token": b,
        "relation": relation,
        "outgoing_steps": steps,
        "map_consistent": relation in {"same_lane_token", "connected_forward"},
    }


def build_record(
    nusc, sample_token, dataroot, image_channel, pose_channel, cfg, map_cache, use_map
):
    ext = extract_future(nusc, sample_token, pose_channel)
    sample, current_pose, future = (
        ext["current_sample"],
        ext["current_pose"],
        ext["future"],
    )
    image_sd = nusc.get("sample_data", sample["data"][image_channel])
    future_xy = [[p["x_forward_m"], p["y_left_m"]] for p in future]
    final_yaw = future[-1]["relative_yaw_deg"] if future else 0.0
    decision = classify_instruction(future_xy, final_yaw, cfg)
    enough = len(future) == NUM_POINTS and all(
        abs(point["t_s"] - (i + 1) * 0.5) <= cfg.horizon_tolerance_s
        for i, point in enumerate(future)
    )
    lane_info = {
        "current_lane_token": "",
        "future_lane_token": "",
        "relation": "map_disabled",
        "outgoing_steps": None,
        "map_consistent": None,
    }
    map_name = get_map_name(nusc, sample)
    if use_map and future:
        if map_name not in map_cache:
            from nuscenes.map_expansion.map_api import NuScenesMap

            map_cache[map_name] = NuScenesMap(dataroot=dataroot, map_name=map_name)
        lane_info = inspect_lane_relation(
            map_cache[map_name],
            current_pose["translation"][:2],
            future[-1]["global_translation"][:2],
        )
    eligible = (
        decision.code != "uncertain"
        and enough
        and lane_info["relation"] != "not_connected"
    )
    return {
        "sample_token": sample_token,
        "scene_token": sample["scene_token"],
        "image_relpath": image_sd["filename"],
        "image_channel": image_channel,
        "pose_channel": pose_channel,
        "instruction": asdict(decision),
        "future_xy": future_xy,
        "future_ego_trajectory": future,
        "lane_relation": lane_info,
        "actual_horizon_s": ext["actual_horizon_s"],
        "training_eligible": eligible,
        "weak_supervision": True,
        "instruction_source": "future_trajectory_rule",
        "coordinate_frame": "current_ego_x_forward_y_left_m",
        "synthetic": False,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataroot", required=True)
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--split", default="mini_train")
    p.add_argument("--output", required=True)
    p.add_argument("--image-channel", default="CAM_FRONT")
    p.add_argument("--pose-channel", default="CAM_FRONT")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no-map", action="store_true")
    p.add_argument("--only-eligible", action="store_true")
    args = p.parse_args()
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=True)
    splits = create_splits_scenes()
    allowed = None if args.split == "all" else set(splits[args.split])
    names = {s["token"]: s["name"] for s in nusc.scene}
    samples = [
        s for s in nusc.sample if allowed is None or names[s["scene_token"]] in allowed
    ]
    if args.limit > 0:
        samples = samples[: args.limit]
    cfg, cache, counts = RuleConfig(), {}, Counter()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i, sample in enumerate(samples, 1):
            try:
                rec = build_record(
                    nusc,
                    sample["token"],
                    args.dataroot,
                    args.image_channel,
                    args.pose_channel,
                    cfg,
                    cache,
                    not args.no_map,
                )
            except Exception as exc:
                counts["error"] += 1
                print(f'[WARN] {sample["token"]}: {exc}')
                continue
            counts[rec["instruction"]["code"]] += 1
            if rec["training_eligible"]:
                counts["eligible"] += 1
            if len(rec["future_xy"]) != NUM_POINTS:
                continue
            if args.only_eligible and not rec["training_eligible"]:
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 100 == 0:
                print(i, dict(counts))
    print("Done:", out, dict(counts))


if __name__ == "__main__":
    main()
