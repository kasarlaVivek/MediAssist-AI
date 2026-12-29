"""Lazy image loading and EfficientNet-B0 preprocessing (no model weights)."""
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from ml.data.prepare import DEFAULT_CONFIG, audit_splits


def build_transform(training=False, config_path=DEFAULT_CONFIG):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    aug = config["augmentation"]
    steps = [T.Resize(config["resize_short_side"], interpolation=T.InterpolationMode.BICUBIC)]
    if training:
        steps += [T.RandomHorizontalFlip(aug["horizontal_flip"]),
                  T.RandomVerticalFlip(aug["vertical_flip"]),
                  T.RandomRotation(aug["rotation_degrees"], interpolation=T.InterpolationMode.BILINEAR, fill=(255, 255, 255))]
    steps += [T.CenterCrop(config["image_size"]), T.ToTensor(),
              T.Normalize(config["normalization_mean"], config["normalization_std"])]
    return T.Compose(steps)


class BreaKHisDataset(Dataset):
    def __init__(self, root, manifest, training=False, config_path=DEFAULT_CONFIG):
        self.root = Path(root).resolve()
        self.frame = pd.read_csv(manifest)
        self.transform = build_transform(training, config_path)
        if self.frame.empty or not set(self.frame.label).issubset({0, 1}):
            raise ValueError("Invalid or empty manifest.")
        if training and set(self.frame.split) != {"train"}:
            raise ValueError("Augmentation is permitted only on the training split.")

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = (self.root / row.path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Manifest path escapes data root.")
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(row.label)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def create_loaders(root, manifests, batch_size=16, num_workers=0, config_path=DEFAULT_CONFIG):
    manifests = Path(manifests)
    frames = [pd.read_csv(manifests / f"{split}.csv") for split in ("train", "val", "test")]
    for split, frame in zip(("train", "val", "test"), frames):
        if set(frame.split) != {split}:
            raise ValueError(f"Wrong split in {split}.csv")
    audit_splits(pd.concat(frames, ignore_index=True))
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    torch.manual_seed(config["seed"])
    return {split: DataLoader(BreaKHisDataset(root, manifests / f"{split}.csv", split == "train", config_path),
                              batch_size=batch_size, shuffle=split == "train", num_workers=num_workers,
                              generator=torch.Generator().manual_seed(config["seed"]),
                              worker_init_fn=seed_worker, pin_memory=False)
            for split in ("train", "val", "test")}
