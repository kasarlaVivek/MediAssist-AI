"""End-to-end CPU test using synthetic fixture images only. No research results."""
from argparse import Namespace
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch

from ml.data.prepare import prepare
from ml.classification.common import DATA_CONFIG, TRAIN_CONFIG, read_json
from ml.classification.train import train
from ml.classification.evaluate import evaluate
from ml.classification.infer import predict


def main():
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        root = temp / "fixture"
        root.mkdir()
        for label, code, subtype in ((0, "B", "A"), (1, "M", "DC")):
            for i in range(6):
                arr = np.random.default_rng(123 + label*100 + i).integers(0, 256, (80, 96, 3), dtype=np.uint8)
                Image.fromarray(arr).save(root / f"SOB_{code}_{subtype}-14-{100+label*100+i}-40-001.png")
        manifests = temp / "manifests"
        prepare(root, manifests, dataset_kind="synthetic_test_fixture")
        run = temp / "smoke-run"
        train(Namespace(config=TRAIN_CONFIG, data_config=DATA_CONFIG, root=root, manifests=manifests,
                        output=run, device="cpu", epochs=1, batch_size=4, num_workers=0, patience=1))
        assert read_json(run / "run.json")["status"] == "completed"
        evaluate(Namespace(run=run, root=root, manifests=manifests, data_config=DATA_CONFIG,
                           device="cpu", batch_size=4, num_workers=0))
        report = read_json(run / "evaluation/metrics.json")
        assert report["image_level"]["samples"] == 2
        result = predict(next(root.glob("*.png")), run / "best.pt")
        assert abs(sum(result["model_scores"].values()) - 1.0) < 1e-5
        assert (run / "training_curves.png").exists()
        assert (run / "evaluation/test_plots.png").exists()
        try:
            evaluate(Namespace(run=run, root=root, manifests=manifests, data_config=DATA_CONFIG,
                               device="cpu", batch_size=4, num_workers=0))
        except FileExistsError:
            pass
        else:
            raise AssertionError("Repeated evaluation unexpectedly allowed")
    print("PASS: synthetic fixture training, checkpoint, evaluation, plots and inference. No medical metrics.")


if __name__ == "__main__":
    main()
