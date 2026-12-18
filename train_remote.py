#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import torch
import torch.nn as nn
from PIL import Image
from trajectory_model import (
    QwenTrajectoryModel,
    load_backbone_and_processor,
    move_inputs,
    prepare_qwen_inputs,
    trajectory_metrics,
)
from trajectory_io import (
    load_training_records,
    validate_splits,
    validate_instruction_protocol,
    accumulation_divisor,
    prepare_training_output,
)


def load_records(path):
    return load_training_records(path)


def load_one(rec, dataroot, processor, device):
    with Image.open(dataroot / rec["image_relpath"]) as im:
        image = im.convert("RGB")
    inputs = move_inputs(
        prepare_qwen_inputs(processor, image, rec["instruction"]["text_zh"]), device
    )
    gt = torch.tensor(rec["future_xy"], dtype=torch.float32, device=device).unsqueeze(0)
    return inputs, gt


@torch.no_grad()
def evaluate(model, records, dataroot, processor, device, max_samples=0):
    model.eval()
    loss_fn = nn.SmoothL1Loss(beta=1.0)
    L = A = F = 0.0
    n = 0
    data = records[:max_samples] if max_samples > 0 else records
    for r in data:
        inp, gt = load_one(r, dataroot, processor, device)
        pred = model(inp)
        loss = loss_fn(pred, gt)
        ade, fde = trajectory_metrics(pred, gt)
        L += loss.item()
        A += ade.item()
        F += fde.item()
        n += 1
    return {"loss": L / max(n, 1), "ade": A / max(n, 1), "fde": F / max(n, 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataroot", required=True)
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--val-jsonl", required=True)
    p.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--output-dir", default="./traj_ckpt")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--head-dim", type=int, default=512)
    p.add_argument("--max-visual-tokens", type=int, default=768)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--validation-instruction-mode",
        choices=["external", "weak-oracle"],
        default="external",
        help="external requires commands independent of future GT; weak-oracle reports an explicitly oracle-conditioned diagnostic",
    )
    args = p.parse_args()
    if args.epochs < 1 or args.grad_accum < 1 or args.lr <= 0:
        p.error("epochs, grad-accum and lr must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val = load_records(args.train_jsonl), load_records(args.val_jsonl)
    dataroot = Path(args.dataroot)
    validate_splits(train, val)
    validate_instruction_protocol(val, args.validation_instruction_mode)
    out = prepare_training_output(args.output_dir)
    backbone, processor = load_backbone_and_processor(
        args.model_id, device, args.max_visual_tokens
    )
    model = QwenTrajectoryModel(backbone, args.head_dim).to(device)
    params = [x for x in model.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.SmoothL1Loss(beta=1.0)
    best = float("inf")
    (out / "run_config.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        ids = list(range(len(train)))
        random.shuffle(ids)
        opt.zero_grad(set_to_none=True)
        running = 0.0
        for step, idx in enumerate(ids, 1):
            inp, gt = load_one(train[idx], dataroot, processor, device)
            pred = model(inp)
            raw_loss = loss_fn(pred, gt)
            loss = raw_loss / accumulation_divisor(step, len(ids), args.grad_accum)
            loss.backward()
            running += raw_loss.item()
            if step % args.grad_accum == 0 or step == len(ids):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if step % 20 == 0:
                with torch.no_grad():
                    ade, fde = trajectory_metrics(pred, gt)
                print(
                    f"epoch={epoch} step={step}/{len(ids)} loss={running/step:.4f} ADE={ade.item():.3f} FDE={fde.item():.3f}"
                )
        m = evaluate(model, val, dataroot, processor, device, args.val_limit)
        m["instruction_protocol"] = args.validation_instruction_mode
        print("[VAL]", epoch, m)
        with (out / "history.jsonl").open("a", encoding="utf-8") as history:
            history.write(
                json.dumps({"epoch": epoch, "train_loss": running / len(ids), **m})
                + "\n"
            )
        ck = {
            "model_id": args.model_id,
            "head_dim": args.head_dim,
            "max_visual_tokens": args.max_visual_tokens,
            "epoch": epoch,
            "metrics": m,
            "trajectory_state": model.trainable_state_dict(),
        }
        torch.save(ck, out / "last.pt")
        if m["ade"] < best:
            best = m["ade"]
            torch.save(ck, out / "best.pt")
            print("saved best.pt")


if __name__ == "__main__":
    main()
