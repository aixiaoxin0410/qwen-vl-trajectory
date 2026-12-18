"""Deterministic synthetic poses -> real coordinate/rule functions -> auditable PNG/JSON."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from prepare_nuscenes import (
    RuleConfig,
    global_pose_to_current_ego,
    quaternion_to_rotation_matrix,
    classify_instruction,
)
from trajectory_io import FRAME
from visuals import (
    BG,
    CARD,
    TEXT,
    MUTED,
    BLUE,
    GREEN,
    AMBER,
    label,
    card,
    topdown,
    save_png,
)


def quaternion(yaw_deg):
    angle = math.radians(yaw_deg) / 2
    return [math.cos(angle), 0.0, 0.0, math.sin(angle)]


def make_case(name, yaw_rate_deg_s, speed=6.0, conflict=False):
    current = {"translation": [100.0, 200.0, 0.0], "rotation": quaternion(37.0)}
    rotation = quaternion_to_rotation_matrix(current["rotation"])
    frames = []
    for timestamp in np.arange(0.5, 3.01, 0.5):
        yaw = yaw_rate_deg_s * float(timestamp)
        angular_speed = math.radians(yaw_rate_deg_s)
        if angular_speed:
            radius = speed / angular_speed
            local = np.asarray(
                [
                    radius * math.sin(math.radians(yaw)),
                    radius * (1 - math.cos(math.radians(yaw))),
                    0.0,
                ]
            )
        else:
            local = np.asarray([speed * timestamp, 0.0, 0.0])
        global_position = np.asarray(current["translation"]) + rotation @ local
        target = {
            "translation": global_position.tolist(),
            "rotation": quaternion(37.0 + (-yaw if conflict else yaw)),
        }
        x, y, relative_yaw = global_pose_to_current_ego(current, target)
        frames.append(
            {
                "t_s": float(timestamp),
                "global_pose": target,
                "x_forward_m": x,
                "y_left_m": y,
                "relative_yaw_deg": relative_yaw,
            }
        )
    xy = [[f["x_forward_m"], f["y_left_m"]] for f in frames]
    decision = classify_instruction(xy, frames[-1]["relative_yaw_deg"], RuleConfig())
    return {
        "case": name,
        "synthetic": True,
        "coordinate_frame": FRAME,
        "instruction_source": "future_trajectory_rule",
        "current_global_pose": current,
        "future_ego_trajectory": frames,
        "future_xy": xy,
        "instruction": asdict(decision),
    }


def build_demo():
    return {
        "title": "SYNTHETIC / RULE DEMO",
        "provenance": "Generated analytic global poses; no nuScenes images, no Qwen checkpoint or predictions.",
        "sampling_s": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        "rules": asdict(RuleConfig()),
        "cases": [
            make_case("left", 12.0),
            make_case("straight", 0.0),
            make_case("right", -12.0),
            make_case("low_motion", 0.0, speed=0.2),
            make_case("conflicting_motion", 12.0, conflict=True),
        ],
    }


def render_demo(result, path):
    image = Image.new("RGB", (1600, 1080), BG)
    draw = ImageDraw.Draw(image)
    label(draw, (54, 34), "Language-guided trajectory prototype", 45, bold=True)
    label(
        draw,
        (57, 100),
        "Coordinate conversion + weak instruction rules | Reproducible without GPU or datasets",
        22,
        MUTED,
    )
    draw.rounded_rectangle((56, 146, 403, 186), 10, fill="#443622")
    label(draw, (74, 154), "SYNTHETIC / RULE DEMO", 20, AMBER, bold=True)
    label(
        draw,
        (426, 155),
        "Analytic poses. These curves are NOT model predictions.",
        21,
        MUTED,
    )

    colors = [BLUE, GREEN, AMBER]
    names = ["LEFT", "STRAIGHT", "RIGHT"]
    for index, case in enumerate(result["cases"][:3]):
        left = 56 + index * 500
        card(draw, (left, 218, left + 482, 782))
        label(
            draw,
            (left + 27, 241),
            f"0{index+1}  {names[index]}",
            27,
            colors[index],
            bold=True,
        )
        label(draw, (left + 27, 279), "6 future samples | 3.0 s horizon", 17, MUTED)
        topdown(
            draw,
            (left + 65, 340, left + 405, 655),
            case["future_xy"],
            color=colors[index],
        )
        dec = case["instruction"]
        label(
            draw,
            (left + 27, 728),
            f"Rule: {dec['detail']}  |  yaw {dec['yaw_change_deg']:+.0f} deg",
            18,
            TEXT,
        )

    for index, case in enumerate(result["cases"][3:]):
        left = 56 + index * 750
        card(draw, (left, 806, left + 732, 906))
        label(
            draw,
            (left + 24, 824),
            f"ABSTAIN / {case['case'].replace('_',' ').upper()}",
            21,
            AMBER,
            bold=True,
        )
        detail = (
            "Net travel below 2.0 m: direction is ambiguous."
            if index == 0
            else "Lateral motion and heading disagree: reject the label."
        )
        label(draw, (left + 24, 862), detail, 19, MUTED)

    label(draw, (58, 942), "GLOBAL POSE", 19, BLUE, bold=True)
    label(draw, (258, 942), "->", 22, MUTED)
    label(draw, (316, 942), "CURRENT EGO FRAME", 19, BLUE, bold=True)
    label(draw, (623, 942), "->", 22, MUTED)
    label(draw, (685, 942), "RULE + REASON", 19, BLUE, bold=True)
    label(draw, (920, 942), "->", 22, MUTED)
    label(draw, (980, 942), "AUDITABLE JSON", 19, BLUE, bold=True)
    label(
        draw,
        (58, 1007),
        "Future-derived instructions are weak supervision; they are not independent navigation commands.",
        22,
        MUTED,
    )
    save_png(image, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "assets"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parent / "examples" / "demo_manifest.json",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = build_demo()
    output = args.output_dir / "trajectory_demo.json"
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    render_demo(result, args.output_dir / "trajectory_demo.png")
    from visualize_gallery import generate_gallery

    gallery = generate_gallery(result, args.output_dir)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "project": "trajectory",
        "demo_kind": "synthetic_rule_demo",
        "model_inference": False,
        "model_metrics": None,
        "reproduce": "python demo.py",
        "functions_executed": ["global_pose_to_current_ego", "classify_instruction"],
        "cases": [r["case"] for r in result["cases"]],
        "visual_gallery": gallery,
        "artifacts": {
            name: Path(
                os.path.relpath(args.output_dir / name, args.manifest.parent)
            ).as_posix()
            for name in [
                "trajectory_demo.png",
                "trajectory_demo.json",
                *gallery["artifacts"],
            ]
        },
    }
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Wrote {output}, four PNG figures and one GIF (synthetic rules and architecture)."
    )


if __name__ == "__main__":
    main()
