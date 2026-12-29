"""Standalone CPU inference on a known research histopathology patch."""
import argparse
import json
from pathlib import Path
import tempfile

from PIL import Image
import torch

from ml.classification.model import load_checkpoint
from ml.data.dataset import build_transform


def predict(image_path, checkpoint_path, device="cpu"):
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    # Use exactly the preprocessing stored in the checkpoint, not a mutable local config.
    with tempfile.TemporaryDirectory() as directory:
        config_path = Path(directory) / "preprocessing.json"
        config_path.write_text(json.dumps(checkpoint["preprocessing"]), encoding="utf-8")
        transform = build_transform(training=False, config_path=config_path)
    with Image.open(image_path) as image:
        if image.format not in ("PNG", "JPEG"):
            raise ValueError("Only PNG/JPEG research histopathology patches are supported.")
        image.verify()
    with Image.open(image_path) as image:
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        scores = model(tensor).float().softmax(1).squeeze(0).cpu()
    if not torch.isfinite(scores).all():
        raise RuntimeError("Model returned non-finite scores.")
    index = int(scores.argmax().item())
    return {"experimental_prediction": ["benign", "malignant"][index],
            "model_scores": {"benign": float(scores[0]), "malignant": float(scores[1])},
            "checkpoint_epoch": checkpoint["epoch"], "input_scope": "known breast histopathology patch",
            "warning": "Uncalibrated research model scores, not diagnostic probabilities. "
                       "The model cannot establish that the input is histopathology. Not a clinical diagnosis."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(predict(args.image, args.checkpoint), indent=2))


if __name__ == "__main__":
    main()
