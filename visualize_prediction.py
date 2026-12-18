"""Visualize an actual /predict response or an explicit prediction_xy JSON."""

import argparse
import json
from pathlib import Path
from trajectory_io import validate_xy, FRAME
from visuals import prediction_figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.input.read_text(encoding="utf-8"))
    if record.get("coordinate_frame") != FRAME:
        parser.error(f"coordinate_frame must be {FRAME}")
    points = record.get("prediction_xy")
    if points is None:
        points = [[p["x_forward_m"], p["y_left_m"]] for p in record["trajectory"]]
    target = record.get("future_xy")
    validate_xy(points)
    if target is not None:
        validate_xy(target)
    if record.get("synthetic") is True:
        provenance = "SYNTHETIC INPUT / NOT A MODEL BENCHMARK"
    elif record.get("synthetic") is False:
        provenance = "EXTERNAL PREDICTION JSON / PROVENANCE DECLARED BY INPUT"
    else:
        provenance = "UNVERIFIED PROVENANCE / NO BENCHMARK CLAIM"
    prediction_figure(points, args.output, target, provenance)
    print(args.output)


if __name__ == "__main__":
    main()
