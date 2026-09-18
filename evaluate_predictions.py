"""Evaluate supplied predictions; this script never generates model results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from trajectory_io import (
    read_records,
    displacement_metrics,
    validate_instruction_protocol,
    FRAME,
)


def evaluate(records, protocol):
    if not records:
        raise ValueError("cannot evaluate an empty set")
    validate_instruction_protocol(records, protocol)
    if any(r.get("coordinate_frame") != FRAME for r in records):
        raise ValueError(f"every record must declare coordinate_frame={FRAME}")
    tokens = [r.get("sample_token") for r in records]
    if any(not token for token in tokens) or len(set(tokens)) != len(tokens):
        raise ValueError("sample_token must be present and unique")
    if any(r.get("synthetic") is not False for r in records):
        raise ValueError(
            "only explicitly non-synthetic predictions are accepted for this report"
        )
    rows = [displacement_metrics(r["prediction_xy"], r["future_xy"]) for r in records]
    return {
        "samples": len(rows),
        "horizon_s": 3.0,
        "points": 6,
        "coordinate_frame": FRAME,
        "instruction_protocol": protocol,
        "scope": "offline point displacement only; no collision, closed-loop or safety claim",
        "ade_m": float(np.mean([r["ade_m"] for r in rows])),
        "fde_m": float(np.mean([r["fde_m"] for r in rows])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSONL with prediction_xy and future_xy",
    )
    parser.add_argument(
        "--protocol", choices=["external", "weak-oracle"], required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(read_records(args.input), args.protocol)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
