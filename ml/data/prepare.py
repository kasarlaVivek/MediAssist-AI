"""Inventory BreaKHis and generate auditable patient-grouped split manifests."""
import argparse
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "breakhis.json"
PATTERN = re.compile(r"^SOB_([BM])_(A|F|PT|TA|DC|LC|MC|PC)-(\d{2})-(\d+)([A-Z]*)-(40|100|200|400)-(\d+)\.png$", re.I)
TYPES = {"B": {"A", "F", "PT", "TA"}, "M": {"DC", "LC", "MC", "PC"}}
FIELDS = ["path", "class_name", "label", "subtype", "specimen_id", "patient_group",
          "magnification", "sequence", "width", "height", "sha256", "pixel_sha256", "split"]


def parse_filename(name):
    match = PATTERN.fullmatch(name)
    if not match:
        raise ValueError("not a BreaKHis filename")
    code, subtype, year, number, suffix, mag, seq = match.groups()
    code, subtype, suffix = code.upper(), subtype.upper(), suffix.upper()
    if subtype not in TYPES[code]:
        raise ValueError("class/subtype mismatch")
    return {"class_name": "benign" if code == "B" else "malignant",
            "label": int(code == "M"), "subtype": subtype,
            "specimen_id": f"{year}-{number}{suffix}", "patient_group": f"{year}-{int(number)}",
            "magnification": int(mag), "sequence": int(seq)}


def inspect_image(path):
    data = path.read_bytes()
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError("not PNG")
        image.verify()
    with Image.open(path) as image:
        image.load()
        rgb = np.array(image.convert("RGB"))
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape != rgb.shape or not np.array_equal(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), rgb):
        raise ValueError("Pillow/OpenCV decoding mismatch")
    height, width = rgb.shape[:2]
    pixel_hash = hashlib.sha256(f"{width}:{height}:RGB:".encode() + rgb.tobytes()).hexdigest()
    return {"width": width, "height": height, "sha256": hashlib.sha256(data).hexdigest(),
            "pixel_sha256": pixel_hash}


def inventory(root):
    rows, rejected = [], []
    candidates = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".png"
                        and "__MACOSX" not in p.parts and not p.name.startswith("._"))
    for i, path in enumerate(candidates, 1):
        relative = path.relative_to(root).as_posix()
        try:
            row = parse_filename(path.name)
            folders = {part.lower() for part in path.relative_to(root).parts[:-1]}
            if ({"benign", "malignant"} & folders) - {row["class_name"]}:
                raise ValueError("folder/filename class mismatch")
            row.update(inspect_image(path), path=relative)
            rows.append(row)
        except (OSError, ValueError, cv2.error, Image.DecompressionBombError) as exc:
            rejected.append({"path": relative, "reason": str(exc)})
        if i % 500 == 0:
            print(f"Inspected {i}/{len(candidates)} PNG files", flush=True)
    if not candidates:
        raise ValueError(f"No PNG images under {root}; extract the original archive.")
    if not rows:
        raise ValueError("No valid BreaKHis images.")
    return pd.DataFrame(rows), rejected, len(candidates)


def remove_duplicates(frame):
    """Keep one equal-pixel image in a group; quarantine all cross-group or cross-label duplicates."""
    keep, rejected = [], []
    for _, group in frame.groupby("pixel_sha256", sort=False):
        group = group.sort_values("path")
        if group.patient_group.nunique() > 1 or group.label.nunique() > 1:
            rejected.extend({"path": p, "reason": "exact pixel duplicate across groups/classes"}
                            for p in group.path)
        else:
            keep.append(group.index[0])
            rejected.extend({"path": p, "reason": "exact pixel duplicate within group"}
                            for p in group.path.iloc[1:])
    return frame.loc[keep].sort_values("path").reset_index(drop=True), rejected


def assign_splits(frame, seed=42, fractions=(0.70, 0.15, 0.15)):
    if len(fractions) != 3 or any(x <= 0 for x in fractions) or not np.isclose(sum(fractions), 1):
        raise ValueError("Three positive split fractions must sum to 1.")
    ids = frame.groupby("patient_group").label.agg(["first", "nunique"]).sort_index()
    if (ids["nunique"] != 1).any():
        raise ValueError("A conservative patient group has conflicting class labels; investigate before splitting.")
    # Stratification is by patient group, not by image. Patient image counts can differ.
    train, rest = train_test_split(ids.index.to_numpy(), test_size=fractions[1] + fractions[2],
                                   random_state=seed, stratify=ids["first"])
    val, test = train_test_split(rest, test_size=fractions[2] / (fractions[1] + fractions[2]),
                                 random_state=seed, stratify=ids.loc[rest, "first"])
    mapping = {patient: split for split, group in (("train", train), ("val", val), ("test", test))
               for patient in group}
    result = frame.assign(split=frame.patient_group.map(mapping))
    audit_splits(result)
    return result


def audit_splits(frame):
    if set(frame.split) != {"train", "val", "test"}:
        raise ValueError("Missing/unknown split")
    for key in ("patient_group", "specimen_id", "sha256", "pixel_sha256"):
        if (frame.groupby(key).split.nunique() > 1).any():
            raise ValueError(f"Leakage detected: {key}")
    if frame.path.duplicated().any():
        raise ValueError("Duplicate paths in manifests")
    if frame.pixel_sha256.duplicated().any():
        raise ValueError("Duplicate decoded image content in manifests")
    for split, data in frame.groupby("split"):
        if set(data.label) != {0, 1}:
            raise ValueError(f"{split} lacks one class")
    return True


def write_plots(frame, root, output, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    sns.countplot(data=frame, x="class_name", order=["benign", "malignant"], ax=axes[0])
    axes[0].set_title("Images by class")
    sns.countplot(data=frame, x="magnification", hue="class_name", ax=axes[1])
    axes[1].set_title("Magnification and class")
    patients = frame.drop_duplicates("patient_group")
    sns.countplot(data=patients, x="split", order=["train", "val", "test"], hue="class_name", ax=axes[2])
    axes[2].set_title("Patient groups per split")
    fig.tight_layout()
    fig.savefig(output / "distribution.png", dpi=150)
    plt.close(fig)

    examples = frame[frame.split == "train"].groupby(["class_name", "magnification"], group_keys=False).sample(n=1, random_state=seed)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for _, row in examples.iterrows():
        ax = axes[["benign", "malignant"].index(row.class_name), [40, 100, 200, 400].index(row.magnification)]
        with Image.open(root / row.path) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(f"{row.class_name} | {row.magnification}x")
    fig.tight_layout()
    fig.savefig(output / "training_examples.png", dpi=150)
    plt.close(fig)


def prepare(root, output, config_path=DEFAULT_CONFIG, dataset_kind="official"):
    root, output = Path(root).resolve(), Path(output).resolve()
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Use a new run directory.")
    frame, rejected, scanned = inventory(root)
    before = frame.copy()
    frame, duplicates = remove_duplicates(frame)
    rejected.extend(duplicates)
    frame = assign_splits(frame, config["seed"], tuple(config["split_fractions"][k] for k in ("train", "val", "test")))
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".prepare-", dir=output.parent))
    try:
        frame[FIELDS].to_csv(stage / "all.csv", index=False)
        for split in ("train", "val", "test"):
            frame[frame.split == split][FIELDS].to_csv(stage / f"{split}.csv", index=False)
        pd.DataFrame(rejected, columns=["path", "reason"]).to_csv(stage / "rejected.csv", index=False)
        stats = {"dataset_kind": dataset_kind, "config": config, "png_candidates": scanned,
                 "valid_before_deduplication": len(before), "exact_specimen_ids_before_deduplication": before.specimen_id.nunique(),
                 "patient_groups_before_deduplication": before.patient_group.nunique(),
                 "class_counts_before_deduplication": {k: int(v) for k, v in before.class_name.value_counts().items()},
                 "retained_images": len(frame), "excluded_images": len(rejected),
                 "rejection_reasons": dict(Counter(r["reason"] for r in rejected)),
                 "patient_groups": frame.patient_group.nunique(), "specimens": frame.specimen_id.nunique(),
                 "class_counts": {k: int(v) for k, v in frame.class_name.value_counts().items()},
                 "magnification_counts": {str(k): int(v) for k, v in frame.magnification.value_counts().items()},
                 "splits": {split: {"images": len(group), "patient_groups": group.patient_group.nunique(),
                     "images_by_class": {k: int(v) for k, v in group.class_name.value_counts().items()},
                     "groups_by_class": {k: int(v) for k, v in group.drop_duplicates("patient_group").class_name.value_counts().items()}}
                    for split, group in frame.groupby("split")},
                 "audit": {"patient_group_overlap": 0, "specimen_overlap": 0, "exact_file_overlap": 0, "exact_pixel_overlap": 0}}
        (stage / "statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        write_plots(frame, root, stage, config["seed"])
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(json.dumps(stats, indent=2))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "data/raw/breakhis")
    parser.add_argument("--output", type=Path, default=ROOT / "data/manifests/breakhis-v1")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    prepare(args.root, args.output, args.config)


if __name__ == "__main__":
    main()
