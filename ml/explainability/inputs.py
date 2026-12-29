"""Conservative file/quality checks and exact Phase 2 crop geometry."""
from dataclasses import dataclass, asdict
from pathlib import Path
from io import BytesIO
import warnings

import numpy as np
from PIL import Image, UnidentifiedImageError
from torchvision.transforms import functional as TF, InterpolationMode


class InputRejected(ValueError):
    pass


@dataclass(frozen=True)
class CropGeometry:
    original_width: int
    original_height: int
    resized_width: int
    resized_height: int
    left: int
    top: int
    width: int
    height: int

    def original_crop(self):
        return [self.left * self.original_width / self.resized_width,
                self.top * self.original_height / self.resized_height,
                (self.left+self.width) * self.original_width / self.resized_width,
                (self.top+self.height) * self.original_height / self.resized_height]

    def to_dict(self):
        return {**asdict(self), "original_crop_xyxy": self.original_crop()}


def load_valid_image(path, policy, modality):
    if modality != policy["supported_modality"]:
        raise InputRejected("Unsupported modality. Only declared breast histopathology patches are supported.")
    path = Path(path)
    if not path.is_file():
        raise InputRejected("Image file not found.")
    try:
        with path.open("rb") as f:
            data = f.read(policy["max_file_bytes"] + 1)
        if not data or len(data) > policy["max_file_bytes"]:
            raise InputRejected("Empty image or file exceeds configured byte limit.")
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as probe:
                if probe.format not in ("PNG", "JPEG"):
                    raise InputRejected("Only PNG/JPEG image files are supported.")
                w, h = probe.size
                if w*h > policy["max_pixels"] or min(w,h) < policy["min_side"]:
                    raise InputRejected("Image dimensions outside supported limits.")
                if probe.mode != "RGB" or getattr(probe, "n_frames", 1) != 1:
                    raise InputRejected("Expected a single RGB image; grayscale, alpha and multi-frame files are not supported.")
                probe.verify()
            with Image.open(BytesIO(data)) as decoded:
                decoded.load()
                image = decoded.copy()
        pixels = np.asarray(image, dtype=np.float32)
        if float(pixels.std(axis=(0, 1)).max()) < policy["min_spatial_std"]:
            raise InputRejected("Image is nearly uniform; no usable patch detail.")
        return image
    except InputRejected:
        raise
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning, ValueError, SyntaxError) as exc:
        raise InputRejected("Image is corrupted, unreadable or unsafe to decode.") from exc


def prepare_input(image, config):
    """Replicate Phase 2 validation transform and retain resize/crop coordinates."""
    size, short = int(config["image_size"]), int(config["resize_short_side"])
    if size <= 0 or short < size:
        raise ValueError("Unsupported crop configuration.")
    resized = TF.resize(image, short, interpolation=InterpolationMode.BICUBIC)
    w, h = resized.size
    left, top = int(round((w-size)/2.0)), int(round((h-size)/2.0))
    cropped = TF.center_crop(resized, [size, size])
    tensor = TF.normalize(TF.to_tensor(cropped), config["normalization_mean"], config["normalization_std"])
    geometry = CropGeometry(image.width, image.height, w, h, left, top, size, size)
    return tensor.unsqueeze(0), cropped, geometry
