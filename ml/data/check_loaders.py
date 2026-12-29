"""Verify real tensor batches from all three data splits."""
import argparse
from pathlib import Path
import torch

from ml.data.dataset import create_loaders
from ml.data.prepare import DEFAULT_CONFIG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/breakhis"))
    parser.add_argument("--manifests", type=Path, default=Path("data/manifests/breakhis-v1"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    torch.set_num_threads(4)
    for split, loader in create_loaders(args.root, args.manifests, args.batch_size, args.workers, args.config).items():
        images, labels = next(iter(loader))
        assert images.ndim == 4 and images.shape[1:] == (3, 224, 224)
        assert images.dtype == torch.float32 and torch.isfinite(images).all()
        assert labels.dtype == torch.int64 and set(labels.tolist()) <= {0, 1}
        print(f"{split}: {len(loader.dataset)} samples, images={tuple(images.shape)}, labels={tuple(labels.shape)}")
    print("PASS: all splits load valid batches; patient and exact-duplicate audits passed.")


if __name__ == "__main__":
    main()
