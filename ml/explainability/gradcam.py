"""Class-specific Grad-CAM for the Phase 2 EfficientNet-B0 checkpoint."""
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F


@dataclass
class CAMResult:
    scores: np.ndarray
    predicted_index: int
    target_index: int
    heatmap: np.ndarray
    native_shape: tuple
    status: str


def compute_gradcam(model, tensor, target_index=None):
    """Return normalized positive class evidence on the model-input grid.

    One image per call. No parameter gradients or permanent hooks.
    Do not call from torch.inference_mode().
    """
    if tensor.ndim != 4 or tensor.shape[0] != 1 or tensor.shape[1] != 3:
        raise ValueError("Expected one batched RGB tensor of shape (1,3,H,W).")
    if target_index not in (None, 0, 1):
        raise ValueError("Target index must be 0, 1, or None (predicted class).")
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Grad-CAM requires autograd, not torch.inference_mode().")
    model.eval()
    activations = []

    def capture(_module, _inputs, output):
        activations.append(output)

    handle = model.features[-1].register_forward_hook(capture)
    try:
        with torch.enable_grad():
            tensor = tensor.detach().requires_grad_(True)
            logits = model(tensor)
            if logits.shape != (1, 2) or not torch.isfinite(logits).all():
                raise RuntimeError("Invalid classifier output.")
            scores = logits.detach().float().softmax(1)[0]
            predicted = int(scores.argmax().item())
            target = predicted if target_index is None else target_index
            if len(activations) != 1 or activations[0].ndim != 4:
                raise RuntimeError("Expected one spatial activation tensor from target layer.")
            features = activations[0]
            gradients, = torch.autograd.grad(logits[0, target], features)
            if not torch.isfinite(features).all() or not torch.isfinite(gradients).all():
                raise RuntimeError("Non-finite activation/gradient.")
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            native = (weights * features).sum(dim=1, keepdim=True).relu().detach().float()
            native_shape = tuple(native.shape[-2:])
            heat = F.interpolate(native, size=tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            low, high = float(heat.min()), float(heat.max())
            if high - low <= 1e-12:
                normalized = torch.zeros_like(heat)
                status = "no_positive_or_spatially_varying_signal"
            else:
                normalized = (heat - low) / (high - low)
                status = "available"
            return CAMResult(scores.cpu().numpy(), predicted, target,
                             normalized.cpu().numpy(), native_shape, status)
    finally:
        handle.remove()
