"""Dataset integrity, deterministic seeding and epoch execution."""
from pathlib import Path
import hashlib
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from ml.data.prepare import audit_splits
from ml.classification.metrics import calculate_metrics

ROOT = Path(__file__).resolve().parents[2]
DATA_CONFIG = ROOT / "config/breakhis.json"
TRAIN_CONFIG = ROOT / "config/efficientnet_b0.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. In Colab select a GPU runtime; use --device cpu only for local testing.")
    return torch.device(requested)


def manifest_fingerprints(directory):
    directory = Path(directory)
    frames = {s: pd.read_csv(directory / f"{s}.csv") for s in ("train", "val", "test")}
    for split, frame in frames.items():
        if set(frame.split) != {split}:
            raise ValueError(f"Incorrect split in {split}.csv")
    audit_splits(pd.concat(frames.values(), ignore_index=True))
    hashes = {}
    columns = ["path", "label", "patient_group", "specimen_id", "sha256", "pixel_sha256", "split"]
    for split, frame in frames.items():
        records = frame[columns].sort_values("path").to_csv(index=False, lineterminator="\n")
        hashes[split] = hashlib.sha256(records.encode("utf-8")).hexdigest()
    return frames, hashes


def verify_files(root, frames):
    root = Path(root).resolve()
    count = 0
    for frame in frames.values():
        for row in frame.itertuples():
            path = (root / row.path).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Missing or unsafe image path: {row.path}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != row.sha256:
                raise ValueError(f"Image content differs from manifest: {row.path}")
            count += 1
    print(f"Verified {count} file hashes.", flush=True)


def class_weights(labels):
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=2)
    if len(counts) != 2 or (counts == 0).any():
        raise ValueError("Training data must contain both binary classes.")
    return torch.tensor(counts.sum() / (2.0 * counts), dtype=torch.float32)


def run_epoch(model, loader, device, optimizer=None, scaler=None, weights=None):
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss(weight=weights, reduction="sum")
    total_loss, total_weight = 0.0, 0.0
    labels, scores = [], []
    start = time.monotonic()
    amp = scaler is not None and scaler.is_enabled()
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
                loss_sum = loss_fn(logits, targets)
                denominator = weights[targets].sum() if weights is not None else targets.numel()
                loss = loss_sum / denominator
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss; stop and inspect data/learning rate.")
            if training:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += float(loss_sum.detach())
            total_weight += float(denominator)
            labels.extend(targets.detach().cpu().tolist())
            scores.extend(logits.detach().float().softmax(1)[:, 1].cpu().tolist())
    result = calculate_metrics(labels, scores)
    result["loss"] = total_loss / total_weight
    result["seconds"] = time.monotonic() - start
    return result, np.asarray(labels), np.asarray(scores)
