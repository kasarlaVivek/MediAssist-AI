"""Small PathVQA test subset; reference answers never enter the model prompt."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from .adapter import MedGemma, read_config

PROMPT = (
    "This is a research-only pathology image benchmark. Answer the dataset question "
    "from the image with exactly one word: yes, no, or unknown. If uncertain respond unknown. "
    "Do not provide advice or explanatory text. Question: "
)


def normalize_answer(value):
    value = str(value).strip().lower().rstrip(".!").strip()
    return value if value in {"yes", "no", "unknown"} else "invalid"


def compute_metrics(rows):
    n = len(rows)
    answered = sum(r["prediction"] in {"yes", "no"} for r in rows)
    correct = sum(r["prediction"] == r["reference"] for r in rows)
    return {"samples": n, "correct": correct, "answered": answered,
            "abstained": sum(r["prediction"] == "unknown" for r in rows),
            "invalid": sum(r["prediction"] == "invalid" for r in rows),
            "exact_match_all": correct/n if n else None,
            "coverage": answered/n if n else None,
            "accuracy_answered": correct/answered if answered else None,
            "reference_majority_accuracy": max(
                sum(r["reference"] == "yes" for r in rows),
                sum(r["reference"] == "no" for r in rows))/n if n else None}


def benchmark(adapter, output_dir, limit=30, config=None):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    if not 1 <= limit <= 100:
        raise ValueError("Choose 1–100 benchmark questions.")
    cfg = config or read_config()
    ds_id = cfg["benchmark_dataset"]
    revision = HfApi().dataset_info(ds_id, revision=cfg["benchmark_revision"]).sha
    if not revision:
        raise RuntimeError("Could not resolve dataset revision.")
    data = load_dataset(ds_id, revision=revision, split="test", streaming=True)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    fields = ["dataset_index", "image_sha256", "question", "reference", "prediction",
              "generation_seconds", "manual_factuality", "manual_notes"]
    rows, seen = [], set()
    with (out / "predictions.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, item in enumerate(data):
            reference = normalize_answer(item["answer"])
            question = str(item["question"]).strip()
            if reference not in {"yes", "no"} or not question or len(question) > 600:
                continue
            image = item["image"].convert("RGB")
            if image.width * image.height > cfg["max_pixels"] or min(image.size) < 32:
                continue
            digest = hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
            key = (digest, question.casefold())
            if key in seen:
                continue
            seen.add(key)
            raw, metadata = adapter.generate(image, PROMPT + question, max_new_tokens=int(cfg["benchmark_max_new_tokens"]))
            row = {"dataset_index": i, "image_sha256": digest, "question": question,
                   "reference": reference, "prediction": "invalid" if metadata.get("token_limit_reached") else normalize_answer(raw),
                   "generation_seconds": metadata["generation_seconds"],
                   "manual_factuality": "", "manual_notes": ""}
            rows.append(row)
            writer.writerow(row)
            f.flush()
            if len(rows) == limit:
                break
    if len(rows) != limit:
        raise RuntimeError("Insufficient eligible test records; partial CSV retained, no completed metrics.")
    report = {"dataset": ds_id, "revision": revision, "split": "test",
              "selection": "first eligible unique decoded image/question pairs in published test order; yes/no only",
              "model": {**adapter.metadata, "max_new_tokens": int(cfg["benchmark_max_new_tokens"])}, "metrics": compute_metrics(rows),
              "limitations": ["Small convenience subset; not a clinical or breast-only benchmark.",
                              "Potential pretraining overlap is not ruled out.",
                              "Exact-match agreement is not a factuality or hallucination assessment.",
                              "Manual factuality fields remain blank until human review."]}
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--limit", type=int, default=30)
    args = p.parse_args()
    print(json.dumps(benchmark(MedGemma(), args.output_dir, args.limit), indent=2))


if __name__ == "__main__":
    main()
