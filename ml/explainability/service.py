"""Reusable local explanation service; later backend integration uses this contract."""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from ml.classification.common import ROOT
from ml.classification.model import load_checkpoint, write_json
from ml.explainability.gradcam import compute_gradcam
from ml.explainability.inputs import load_valid_image, prepare_input
from ml.explainability.visualize import save_visualizations

POLICY = ROOT / "config/gradcam.json"
LABELS = ["benign", "malignant"]


def uncertainty(scores, minimum):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (2,) or not np.isfinite(scores).all() or (scores < 0).any() or not np.isclose(scores.sum(), 1):
        raise ValueError("Expected finite binary softmax scores.")
    entropy = float(-np.sum(scores * np.log2(np.clip(scores, 1e-12, 1))))
    top_score = float(scores.max())
    return {"status": "uncertain_abstain" if top_score < minimum else "score_above_review_threshold",
            "top_score": top_score, "review_threshold": minimum, "normalized_entropy": entropy,
            "calibrated": False, "note": "Heuristic only; a high model score does not establish reliability or modality."}


class ExplanationService:
    def __init__(self, checkpoint, policy_path=POLICY):
        self.policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        if self.policy["target_layer"] != "features[-1]":
            raise ValueError("Only EfficientNet-B0 features[-1] is supported.")
        if not 0.5 <= self.policy["minimum_model_score"] <= 1 or not 0 <= self.policy["overlay_alpha"] <= 1:
            raise ValueError("Invalid policy threshold or opacity.")
        self.model, self.checkpoint = load_checkpoint(checkpoint, "cpu")
        self.checkpoint_sha256 = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        if self.checkpoint["preprocessing"]["dataset"] != "BreaKHis v1":
            raise ValueError("Unsupported dataset checkpoint.")

    def explain(self, image_path, output, modality, target="predicted", ground_truth=None):
        if target not in ("predicted", *LABELS):
            raise ValueError("Unknown Grad-CAM target.")
        if ground_truth is not None and ground_truth not in LABELS:
            raise ValueError("Unknown source ground truth.")
        output = Path(output)
        if output.exists():
            raise FileExistsError(f"Output directory already exists: {output}")
        image = load_valid_image(image_path, self.policy, modality)
        tensor, crop, geometry = prepare_input(image, self.checkpoint["preprocessing"])
        cam = compute_gradcam(self.model, tensor, None if target=="predicted" else LABELS.index(target))
        predicted = LABELS[cam.predicted_index]
        review = uncertainty(cam.scores, self.policy["minimum_model_score"])
        metadata = {
            "experimental_prediction": predicted, "model_scores": dict(zip(LABELS, map(float, cam.scores))),
            "review_output": None if review["status"]=="uncertain_abstain" else predicted,
            "uncertainty": review, "modality_declared": modality,
            "checkpoint_epoch": self.checkpoint["epoch"], "checkpoint_sha256": self.checkpoint_sha256,
            "target_class": LABELS[cam.target_index], "target_layer": self.policy["target_layer"],
            "native_heatmap_shape": list(cam.native_shape), "heatmap_status": cam.status,
            "crop_geometry": geometry.to_dict(), "image_name": Path(image_path).name,
            "warning": "Research only. Uncalibrated scores; input modality is declared, not automatically verified. "
                       "Grad-CAM is coarse positive class evidence, not a tumor segmentation, diagnosis or explanation of pathology."
        }
        if ground_truth is not None:
            metadata.update(ground_truth=ground_truth, correct_prediction=predicted==ground_truth)
        output.parent.mkdir(parents=True, exist_ok=True)
        # Don't leave partially published explanation directories if plotting fails.
        with tempfile.TemporaryDirectory(prefix=".gradcam-", dir=output.parent) as temp:
            stage = Path(temp)/"result"
            stage.mkdir()
            save_visualizations(image, crop, geometry, cam, stage, metadata, self.policy["overlay_alpha"])
            write_json(metadata, stage/"result.json")
            stage.rename(output)
        return metadata
