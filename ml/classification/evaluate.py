"""Evaluate the frozen best checkpoint once on the held-out split."""
import argparse
from pathlib import Path

import numpy as np
import torch

from ml.data.dataset import create_loaders
from ml.classification.common import (ROOT, DATA_CONFIG, read_json, get_device, manifest_fingerprints,
                                      verify_files, run_epoch)
from ml.classification.metrics import calculate_metrics, group_predictions
from ml.classification.model import load_checkpoint, write_json


def plot_test(labels, scores, metrics, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    cm = np.asarray(metrics["confusion_matrix"])
    axes[0].imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, str(cm[i, j]), ha="center", va="center",
                         color="white" if cm[i, j] > cm.max()/2 else "black")
    axes[0].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Benign", "Malignant"],
                yticklabels=["Benign", "Malignant"], xlabel="Predicted", ylabel="True", title="Held-out confusion matrix")
    fpr, tpr, _ = roc_curve(labels, scores)
    axes[1].plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.3f}")
    axes[1].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="Held-out ROC", ylim=(0, 1.02))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "test_plots.png", dpi=150)
    plt.close(fig)


def evaluate(args):
    run = Path(args.run)
    info = read_json(run / "run.json")
    if info["status"] != "completed":
        raise ValueError("Training not completed; do not evaluate a provisional checkpoint.")
    output = run / "evaluation"
    if output.exists():
        raise FileExistsError("Held-out evaluation already exists. Preserve it; do not tune on test results.")
    device = get_device(args.device)
    frames, fingerprints = manifest_fingerprints(args.manifests)
    model, checkpoint = load_checkpoint(run / "best.pt", device)
    if checkpoint["manifest_fingerprints"] != fingerprints:
        raise ValueError("Manifest fingerprints changed since training.")
    if checkpoint["preprocessing"] != read_json(args.data_config):
        raise ValueError("Preprocessing config changed since training.")
    if checkpoint["epoch"] != info["best_epoch"]:
        raise ValueError("Saved checkpoint does not match completed training run.")
    verify_files(args.root, {"test": frames["test"]})
    loaders = create_loaders(args.root, args.manifests, args.batch_size, args.num_workers, args.data_config)
    result, labels, scores = run_epoch(model, loaders["test"], device)
    predictions = frames["test"][["path", "patient_group", "label"]].copy()
    if not np.array_equal(predictions.label.to_numpy(), labels):
        raise ValueError("Test ordering changed.")
    predictions["malignant_score"] = scores
    predictions["predicted_label"] = (scores > 0.5).astype(int)
    groups = group_predictions(predictions)
    majority = int(frames["train"].label.value_counts().idxmax())
    baseline = calculate_metrics(labels, np.full(len(labels), float(majority)))
    group_baseline = calculate_metrics(groups.label, np.full(len(groups), float(majority)))
    report = {"model": "EfficientNet-B0", "checkpoint_epoch": checkpoint["epoch"],
              "threshold": 0.5, "manifest_fingerprints": fingerprints,
              "image_level": result, "patient_group_level": calculate_metrics(groups.label, groups.malignant_score),
              "baseline": {"method": "training-set majority class", "predicted_label": majority,
                           "image_level": baseline, "patient_group_level": group_baseline},
              "limitations": ["Research only, not a clinical diagnosis.", "Scores are uncalibrated.",
                              "Groups inferred from specimen identifiers; small held-out group cohort.",
                              "No external dataset validation or near-duplicate audit."]}
    # Create only after inference succeeds. Results include predictions for reproducibility.
    output.mkdir()
    predictions.to_csv(output / "test_predictions.csv", index=False)
    groups.to_csv(output / "group_predictions.csv", index=False)
    plot_test(labels, scores, result, output)
    write_json(report, output / "metrics.json")
    print(f"Image metrics: {result}\nGroup metrics: {report['patient_group_level']}\nSaved to {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "data/raw/breakhis")
    p.add_argument("--manifests", type=Path, default=ROOT / "data/manifests/breakhis-v1")
    p.add_argument("--data-config", type=Path, default=DATA_CONFIG)
    p.add_argument("--run", type=Path, default=ROOT / "artifacts/models/phase2/run-01")
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
