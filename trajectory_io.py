"""Dependency-light record validation and displacement metrics (meters)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

NUM_POINTS = 6
FRAME = "current_ego_x_forward_y_left_m"
EXTERNAL_SOURCES = {"user_command", "route_command"}


def prepare_training_output(path):
    """Never mix a fresh training run with existing artifacts."""
    output = Path(path)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(
            "output directory must be new or empty; use a new directory for each training run"
        )
    output.mkdir(parents=True, exist_ok=True)
    return output


def validate_xy(points, name="trajectory"):
    value = np.asarray(points, dtype=np.float64)
    if value.shape != (NUM_POINTS, 2) or not np.isfinite(value).all():
        raise ValueError(
            f"{name} must be finite [{NUM_POINTS},2] coordinates in meters"
        )
    return value


def displacement_metrics(prediction, target):
    pred = validate_xy(prediction, "prediction_xy")
    gt = validate_xy(target, "future_xy")
    distances = np.linalg.norm(pred - gt, axis=-1)
    return {"ade_m": float(distances.mean()), "fde_m": float(distances[-1])}


def read_records(path):
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{number}: expected an object")
            records.append(record)
    if not records:
        raise ValueError(f"empty dataset: {path}")
    return records


def load_training_records(path):
    records = []
    for record in read_records(path):
        if record.get("training_eligible") is not True:
            continue
        validate_xy(record.get("future_xy"))
        for field in ("sample_token", "scene_token", "image_relpath"):
            if not isinstance(record.get(field), str) or not record[field]:
                raise ValueError(f"missing {field}")
        if not record.get("instruction", {}).get("text_zh", "").strip():
            raise ValueError("missing instruction.text_zh")
        records.append(record)
    if not records:
        raise ValueError(f"no eligible records: {path}")
    return records


def validate_splits(train, validation):
    for name, records in (("train", train), ("validation", validation)):
        tokens = [r["sample_token"] for r in records]
        if len(tokens) != len(set(tokens)):
            raise ValueError(f"duplicate sample_token in {name}")
    scenes = {r["scene_token"] for r in train} & {r["scene_token"] for r in validation}
    samples = {r["sample_token"] for r in train} & {
        r["sample_token"] for r in validation
    }
    if scenes or samples:
        raise ValueError(
            "train/validation overlap: split by scene, not adjacent frames"
        )


def validate_instruction_protocol(records, protocol):
    if protocol not in {"external", "weak-oracle"}:
        raise ValueError("instruction protocol must be external or weak-oracle")
    expected = (
        EXTERNAL_SOURCES if protocol == "external" else {"future_trajectory_rule"}
    )
    for record in records:
        if record.get("instruction_source") not in expected:
            raise ValueError(
                f"instruction_source does not match {protocol}; no silent oracle evaluation"
            )


def accumulation_divisor(step, total_steps, grad_accum):
    """One-based step; average the final partial group by its actual size."""
    if grad_accum < 1 or not 1 <= step <= total_steps:
        raise ValueError("invalid accumulation schedule")
    group_start = ((step - 1) // grad_accum) * grad_accum
    return min(grad_accum, total_steps - group_start)
