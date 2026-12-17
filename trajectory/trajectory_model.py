#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen2.5-VL hidden states -> 6 learnable trajectory tokens -> 6x2 coordinates."""

from __future__ import annotations
from typing import Dict, Any
import torch
import torch.nn as nn
from PIL import Image

NUM_POINTS = 6


def build_messages(image: Image.Image, instruction: str):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": f"驾驶指令：{instruction}。请结合当前前视图像理解驾驶场景。",
                },
            ],
        }
    ]


def prepare_qwen_inputs(processor, image: Image.Image, instruction: str):
    from qwen_vl_utils import process_vision_info

    messages = build_messages(image.convert("RGB"), instruction)
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    image_inputs, video_inputs = process_vision_info(messages)
    return processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )


def move_inputs(inputs: Dict[str, Any], device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}


class TrajectoryQueryHead(nn.Module):
    def __init__(
        self,
        qwen_hidden_size,
        d_model=512,
        num_points=NUM_POINTS,
        nhead=8,
        num_layers=2,
    ):
        super().__init__()
        if d_model < 2 or d_model % nhead != 0:
            raise ValueError("head dimension must be positive and divisible by nhead")
        self.memory_proj = nn.Sequential(
            nn.LayerNorm(qwen_hidden_size), nn.Linear(qwen_hidden_size, d_model)
        )
        self.traj_tokens = nn.Parameter(torch.randn(1, num_points, d_model) * 0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.coord_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 2)
        )

    def forward(self, memory, attention_mask):
        memory = self.memory_proj(memory.float())
        queries = self.traj_tokens.expand(memory.shape[0], -1, -1)
        x = self.decoder(
            tgt=queries, memory=memory, memory_key_padding_mask=~attention_mask.bool()
        )
        return self.coord_head(self.norm(x))


class QwenTrajectoryModel(nn.Module):
    def __init__(self, backbone, head_dim=512):
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        hidden = self.backbone.config.text_config.hidden_size
        self.trajectory_head = TrajectoryQueryHead(hidden, d_model=head_dim)

    def forward(self, model_inputs):
        self.backbone.eval()
        with torch.no_grad():
            memory = self.backbone(
                **model_inputs, return_dict=True, use_cache=False
            ).last_hidden_state
        return self.trajectory_head(memory, model_inputs["attention_mask"])

    def trainable_state_dict(self):
        return {
            f"trajectory_head.{k}": v.detach().cpu()
            for k, v in self.trajectory_head.state_dict().items()
        }

    def load_trainable_state_dict(self, state):
        prefix = "trajectory_head."
        if not state or any(not key.startswith(prefix) for key in state):
            raise ValueError("checkpoint must contain trajectory_head weights only")
        self.trajectory_head.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items()}, strict=True
        )


def load_backbone_and_processor(model_id, device, max_visual_tokens=768):
    if max_visual_tokens < 256:
        raise ValueError("max_visual_tokens must be at least 256")
    from transformers import AutoProcessor, Qwen2_5_VLModel

    processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=256 * 28 * 28, max_pixels=max_visual_tokens * 28 * 28
    )
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif device.type == "cuda":
        dtype = torch.float16
    else:
        dtype = torch.float32
    backbone = Qwen2_5_VLModel.from_pretrained(
        model_id, torch_dtype=dtype, attn_implementation="sdpa"
    ).to(device)
    return backbone, processor


def trajectory_metrics(pred, gt):
    dist = torch.linalg.norm(pred - gt, dim=-1)
    return dist.mean(), dist[:, -1].mean()
