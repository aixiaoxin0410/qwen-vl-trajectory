#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, mimetypes, json
from pathlib import Path
import requests


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--instruction", required=True)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument(
        "--output", type=Path, help="save response JSON for visualize_prediction.py"
    )
    a = p.parse_args()
    path = Path(a.image)
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    with path.open("rb") as f:
        r = requests.post(
            a.url,
            files={"image": (path.name, f, mime)},
            data={"instruction": a.instruction},
            timeout=a.timeout,
        )
    r.raise_for_status()
    result = r.json()
    print("instruction:", result["instruction"])
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    for pnt in result["trajectory"]:
        print(
            f't={pnt["t_s"]:.1f}s x_forward={pnt["x_forward_m"]:.3f}m y_left={pnt["y_left_m"]:.3f}m'
        )


if __name__ == "__main__":
    main()
