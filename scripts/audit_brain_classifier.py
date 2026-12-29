"""Reconcile held-out slice errors with the frozen evaluation, without exporting identities."""
import json
from pathlib import Path
from collections import Counter


def audit(folder):
    manifest, evaluation = (json.loads((folder / f"{name}.json").read_bytes()) for name in ("manifest","evaluation"))
    labels = manifest["classes"]
    cases = {row["slice_id"]: row for row in manifest["splits"]["test"]}
    predictions = evaluation["test_predictions"]
    if (manifest["manifest_sha256"] != evaluation["manifest_sha256"]
            or len(cases) != len(predictions) or set(cases) != {p["slice_id"] for p in predictions}):
        raise ValueError("Evaluation does not match the held-out manifest")
    matrix = [[0]*len(labels) for _ in labels]
    errors = Counter()
    examples = {}
    high = 0
    for row in predictions:
        key = row["slice_id"]
        truth = cases[key]["label"]
        scores = row["scores"]
        predicted = scores.index(max(scores))
        matrix[truth][predicted] += 1
        if predicted != truth:
            errors[cases[key]["patient_sha256"]] += 1
            high += max(scores) >= .90
        if key in (60,939,857,1841):
            examples[key] = [labels[truth], labels[predicted], round(max(scores),5)]
    if matrix != evaluation["test"]["slice"]["confusion_matrix"]:
        raise ValueError("Confusion matrix mismatch")
    return dict(classes=labels, slices=len(cases), errors=sum(errors.values()),
                people_with_errors=len(errors), errors_at_or_above_90_percent=high,
                confusion_matrix=matrix, examples=examples,
                normal_controls="No normal class in this evaluation. Screening specificity is unavailable.")


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).resolve().parents[1] / "artifacts/models/phase9_5/bundle"), indent=2))
