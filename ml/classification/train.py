"""Phase 2: transfer learning, train-only weighting and validation-only selection."""
import argparse
from pathlib import Path

import torch
import torchvision

from ml.data.dataset import create_loaders
from ml.classification.common import (ROOT, DATA_CONFIG, TRAIN_CONFIG, read_json, seed_everything,
                                      get_device, manifest_fingerprints, verify_files, class_weights, run_epoch)
from ml.classification.model import build_model, atomic_save, write_json


def plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = [row["epoch"] for row in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    for split in ("train", "val"):
        left.plot(epochs, [r[split]["loss"] for r in history], marker="o", label=split)
        right.plot(epochs, [r[split]["macro_f1"] for r in history], marker="o", label=split)
    left.set(title="Cross-entropy (train weighted, validation unweighted)", xlabel="Epoch", ylabel="Loss")
    right.set(title="Macro F1", xlabel="Epoch", ylabel="Score", ylim=(0, 1))
    left.legend()
    right.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train(args):
    config = read_json(args.config)
    for key in ("epochs", "batch_size", "num_workers", "patience"):
        value = getattr(args, key, None)
        if value is not None:
            config[key] = value
    if min(config["epochs"], config["batch_size"], config["patience"]) < 1 or config["num_workers"] < 0:
        raise ValueError("Invalid training configuration.")
    if config["architecture"] != "efficientnet_b0" or config["pretrained_weights"] != "IMAGENET1K_V1" or config["selection_metric"] != "validation_macro_f1":
        raise ValueError("Unsupported training config.")
    device = get_device(args.device)
    seed_everything(config["seed"])
    data_config = read_json(args.data_config)
    if data_config["class_to_index"] != {"benign": 0, "malignant": 1}:
        raise ValueError("Unexpected data class mapping.")
    frames, fingerprints = manifest_fingerprints(args.manifests)
    verify_files(args.root, frames)
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(f"Run directory exists: {out}. Use a new name; do not overwrite results.")
    out.mkdir(parents=True)
    write_json({"status": "running", "training": config, "preprocessing": data_config,
                "manifest_fingerprints": fingerprints, "torch": str(torch.__version__),
                "torchvision": str(torchvision.__version__), "device": str(device)}, out / "run.json")
    loaders = create_loaders(args.root, args.manifests, config["batch_size"], config["num_workers"], args.data_config)
    # Test data is never iterated here. It is only included in the split/hash audit.
    weights = class_weights(frames["train"].label).to(device)
    model = build_model(pretrained=True).to(device)
    optimizer = torch.optim.AdamW([{"params": model.features.parameters(), "lr": config["backbone_lr"]},
                                   {"params": model.classifier.parameters(), "lr": config["classifier_lr"]}],
                                  weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and config["use_amp"])
    history, best_score, best_epoch, stale = [], -1.0, 0, 0
    print(f"Device: {device}; train class weights: {weights.tolist()}", flush=True)
    for epoch in range(1, config["epochs"] + 1):
        seed_everything(config["seed"] + epoch)
        loaders["train"].generator.manual_seed(config["seed"] + epoch)
        train_result, _, _ = run_epoch(model, loaders["train"], device, optimizer, scaler, weights)
        val_result, _, _ = run_epoch(model, loaders["val"], device)
        score = val_result["macro_f1"]
        history.append({"epoch": epoch, "train": train_result, "val": val_result,
                        "learning_rates": [g["lr"] for g in optimizer.param_groups]})
        scheduler.step(score)
        if score > best_score + config["min_delta"]:
            best_score, best_epoch, stale = score, epoch, 0
            atomic_save({"schema_version": 1, "architecture": "efficientnet_b0",
                         "class_to_index": data_config["class_to_index"], "preprocessing": data_config,
                         "training_config": config, "manifest_fingerprints": fingerprints,
                         "epoch": epoch, "validation_macro_f1": score,
                         "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, out / "best.pt")
        else:
            stale += 1
        write_json(history, out / "history.json")
        print(f"Epoch {epoch:02d}/{config['epochs']} | train loss={train_result['loss']:.4f} | "
              f"val loss={val_result['loss']:.4f} | val macro-F1={score:.4f} | best epoch={best_epoch}", flush=True)
        if stale >= config["patience"]:
            print("Early stopping.", flush=True)
            break
    plot_history(history, out / "training_curves.png")
    run_info = read_json(out / "run.json")
    run_info.update(status="completed", best_epoch=best_epoch, best_validation_macro_f1=best_score,
                    epochs_completed=len(history), train_class_weights=weights.cpu().tolist())
    write_json(run_info, out / "run.json")
    print(f"Training complete: {out / 'best.pt'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "data/raw/breakhis")
    p.add_argument("--manifests", type=Path, default=ROOT / "data/manifests/breakhis-v1")
    p.add_argument("--data-config", type=Path, default=DATA_CONFIG)
    p.add_argument("--config", type=Path, default=TRAIN_CONFIG)
    p.add_argument("--output", type=Path, default=ROOT / "artifacts/models/phase2/run-01")
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cuda")
    for key in ("epochs", "batch-size", "num-workers", "patience"):
        p.add_argument("--" + key, type=int)
    train(p.parse_args())


if __name__ == "__main__":
    main()
