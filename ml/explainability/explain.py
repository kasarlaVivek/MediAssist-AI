"""Generate an explanation for one known breast histopathology image."""
import argparse
import json
from pathlib import Path
import torch

from ml.explainability.service import ExplanationService, POLICY
from ml.explainability.inputs import InputRejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--modality", required=True, help="Explicitly declare breast_histopathology; other modalities are rejected.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", choices=["predicted","benign","malignant"], default="predicted")
    parser.add_argument("--policy", type=Path, default=POLICY)
    args = parser.parse_args()
    torch.set_num_threads(4)
    try:
        result = ExplanationService(args.checkpoint, args.policy).explain(args.image, args.output, args.modality, args.target)
    except InputRejected as exc:
        parser.exit(2, f"Input rejected: {exc}\n")
    print(json.dumps(result, indent=2))
    print(f"Saved visualization: {args.output / 'comparison.png'}")


if __name__ == "__main__":
    main()
