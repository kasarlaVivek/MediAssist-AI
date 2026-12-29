"""Shared model and checkpoint contract for training, evaluation and inference."""
from pathlib import Path
import json
import os
import tempfile

import torch
from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


def build_model(pretrained=False):
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    return model


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".checkpoint-", suffix=".tmp")
    os.close(fd)
    try:
        torch.save(payload, name)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(payload, path):
    path = Path(path)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".json-", suffix=".tmp")
    os.close(fd)
    try:
        Path(name).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("schema_version") != 1 or checkpoint.get("architecture") != "efficientnet_b0":
        raise ValueError("Unsupported model checkpoint.")
    if checkpoint.get("class_to_index") != {"benign": 0, "malignant": 1}:
        raise ValueError("Unexpected class mapping.")
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval(), checkpoint
