#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, io, threading
from typing import Any, Dict
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from trajectory_model import (
    QwenTrajectoryModel,
    load_backbone_and_processor,
    move_inputs,
    prepare_qwen_inputs,
)
from trajectory_io import validate_xy, FRAME

app = FastAPI(title="Qwen nuScenes Trajectory API")
STATE: Dict[str, Any] = {}
INFERENCE_LOCK = threading.Lock()


@torch.no_grad()
def predict(image, instruction):
    inp = move_inputs(
        prepare_qwen_inputs(STATE["processor"], image, instruction), STATE["device"]
    )
    pred = STATE["model"](inp)[0].float().cpu().tolist()
    validate_xy(pred)
    return [
        {
            "t_s": round((i + 1) * 0.5, 1),
            "x_forward_m": float(xy[0]),
            "y_left_m": float(xy[1]),
        }
        for i, xy in enumerate(pred)
    ]


@app.get("/health")
def health():
    return {
        "status": "ready" if "model" in STATE else "not_loaded",
        "model_id": STATE.get("model_id", ""),
    }


@app.post("/predict")
def predict_api(image: UploadFile = File(...), instruction: str = Form(...)):
    if "model" not in STATE:
        raise HTTPException(503, "load a trained checkpoint before inference")
    instruction = instruction.strip()
    if not instruction or len(instruction) > 500:
        raise HTTPException(422, "instruction must contain 1 to 500 characters")
    content = image.file.read(10 * 1024 * 1024 + 1)
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "image is limited to 10 MiB")
    try:
        with Image.open(io.BytesIO(content)) as source:
            pil = source.convert("RGB")
    except (OSError, ValueError) as exc:
        raise HTTPException(422, "invalid image") from exc
    with INFERENCE_LOCK:
        trajectory = predict(pil, instruction)
    return {
        "instruction": instruction,
        "trajectory": trajectory,
        "instruction_source": "user_command",
        "coordinate_frame": FRAME,
        "synthetic": False,
        "model_id": STATE["model_id"],
        "checkpoint_epoch": STATE["checkpoint_epoch"],
    }


def load_service(checkpoint):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    backbone, processor = load_backbone_and_processor(
        ck["model_id"], device, ck.get("max_visual_tokens", 768)
    )
    model = QwenTrajectoryModel(backbone, ck["head_dim"]).to(device)
    model.load_trainable_state_dict(ck["trajectory_state"])
    model.eval()
    STATE.update(
        model=model,
        processor=processor,
        device=device,
        model_id=ck["model_id"],
        checkpoint_epoch=ck.get("epoch"),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    a = p.parse_args()
    load_service(a.checkpoint)
    import uvicorn

    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
