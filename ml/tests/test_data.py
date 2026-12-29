import tempfile
import io
import tarfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

from ml.data.prepare import parse_filename, inventory, remove_duplicates, assign_splits, audit_splits, prepare
from ml.data.dataset import create_loaders, BreaKHisDataset
from ml.data.extract import extract_archive


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "fixture"
        self.root.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def make_image(self, name, seed):
        # Synthetic images are test fixtures only, never research data or results.
        array = np.random.default_rng(seed).integers(0, 256, (64, 80, 3), dtype=np.uint8)
        Image.fromarray(array).save(self.root / name)

    def populate(self):
        for code, subtype, start in (("B", "A", 100), ("M", "DC", 200)):
            for i in range(12):
                for mag in (40, 100):
                    self.make_image(f"SOB_{code}_{subtype}-14-{start+i}AB-{mag}-001.png", start+i+mag*100)
        # Add an equal-pixel duplicate in the same patient group.
        self.make_image("SOB_B_A-14-100AB-40-002.png", 4100)
        (self.root / "SOB_B_A-14-100AB-200-001.png").write_bytes(b"corrupt")

    def test_parse(self):
        row = parse_filename("SOB_B_TA-14-4659AB-40-001.png")
        self.assertEqual((row["label"], row["specimen_id"], row["patient_group"]), (0, "14-4659AB", "14-4659"))
        with self.assertRaises(ValueError):
            parse_filename("SOB_M_TA-14-4659-40-001.png")

    def test_audit_and_load(self):
        self.populate()
        output = Path(self.temp.name) / "run"
        stats = prepare(self.root, output, dataset_kind="synthetic_test_fixture")
        self.assertEqual(stats["retained_images"], 48)
        self.assertEqual(stats["excluded_images"], 2)
        frames = pd.read_csv(output / "all.csv")
        self.assertTrue(audit_splits(frames))
        self.assertTrue((output / "distribution.png").exists())
        self.assertTrue((output / "training_examples.png").exists())
        result = assign_splits(frames.drop(columns="split"))
        self.assertEqual(frames.set_index("path").split.to_dict(), result.set_index("path").split.to_dict())
        loaders = create_loaders(self.root, output, batch_size=4)
        for split, loader in loaders.items():
            images, labels = next(iter(loader))
            self.assertEqual(images.shape, (4, 3, 224, 224))
            self.assertTrue(torch.isfinite(images).all())
            self.assertEqual(labels.dtype, torch.long)
        val = loaders["val"].dataset
        self.assertTrue(torch.equal(val[0][0], val[0][0]))
        with self.assertRaises(ValueError):
            BreaKHisDataset(self.root, output / "val.csv", training=True)
        with self.assertRaises(FileExistsError):
            prepare(self.root, output)

    def test_safe_extraction(self):
        archive = Path(self.temp.name) / "test.tar.gz"
        destination = Path(self.temp.name) / "extracted"
        with tarfile.open(archive, "w:gz") as tar:
            member = tarfile.TarInfo("nested/example.txt")
            member.size = 3
            tar.addfile(member, io.BytesIO(b"abc"))
        extract_archive(archive, destination)
        self.assertEqual((destination / "nested/example.txt").read_bytes(), b"abc")
        with self.assertRaises(FileExistsError):
            extract_archive(archive, destination)
        malicious = Path(self.temp.name) / "malicious.tar.gz"
        with tarfile.open(malicious, "w:gz") as tar:
            member = tarfile.TarInfo("../escape.txt")
            member.size = 3
            tar.addfile(member, io.BytesIO(b"abc"))
        with self.assertRaises((tarfile.TarError, ValueError)):
            extract_archive(malicious, Path(self.temp.name) / "rejected")
        self.assertFalse((Path(self.temp.name) / "escape.txt").exists())

    def test_cross_group_duplicate_quarantine(self):
        self.make_image("SOB_B_A-14-100-40-001.png", 7)
        self.make_image("SOB_B_A-14-101-40-001.png", 7)
        self.make_image("SOB_M_DC-14-200-40-001.png", 8)
        frame, _, _ = inventory(self.root)
        retained, rejected = remove_duplicates(frame)
        self.assertEqual(len(retained), 1)
        self.assertEqual(len(rejected), 2)

    def test_leakage_assertion(self):
        self.populate()
        frame, _, _ = inventory(self.root)
        frame, _ = remove_duplicates(frame)
        split = assign_splits(frame)
        row = split.iloc[0].copy()
        row["path"] = "duplicate.png"
        row["split"] = "test" if row["split"] != "test" else "train"
        leaked = pd.concat([split, pd.DataFrame([row])], ignore_index=True)
        with self.assertRaises(ValueError):
            audit_splits(leaked)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
