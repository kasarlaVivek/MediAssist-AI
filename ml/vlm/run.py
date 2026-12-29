"""Standalone MedGemma CLI; keep the classifier and Grad-CAM independent."""
import argparse
import json
from pathlib import Path
from .adapter import MedGemma, read_config
from .service import analyze, QUESTIONS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True)
    p.add_argument("--modality", required=True)
    p.add_argument("--task", choices=["describe", "ask"], required=True)
    p.add_argument("--question", help="Allowed: " + " | ".join(QUESTIONS))
    p.add_argument("--quantization", choices=["nf4", "fp16", "bf16"], default="nf4")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = read_config()
    cfg["quantization"] = args.quantization
    result = analyze(MedGemma(cfg), args.image, args.modality, args.task, args.question, cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
