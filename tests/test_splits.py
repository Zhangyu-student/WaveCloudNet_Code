"""Run with python -m unittest discover -s tests from the repository root."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from dataset import Sen2_MTC_New_Multi
from inference.predict import iter_samples
from setup_utils import create_dataloaders, old_multi_splits
from training_utils import save_model


class SplitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = dict(data_root=self.root, device="cpu", batch_size=1,
                           num_workers=0, save_dir=self.root, dataset_type="s2asiawest")

    def make_patch(self, split, index):
        folder = self.root / split / "roi" / "S2" / f"patch_{index}"
        folder.mkdir(parents=True)
        for key in ("GT", "IN1", "IN2", "IN3"):
            (folder / f"{key}__sample.tif").touch()

    @patch("setup_utils.MultipleDataset", return_value=range(3130))
    def test_old_uses_middle_subset_for_validation(self, _):
        self.config["dataset_type"] = "old_multi"
        train, val = create_dataloaders(self.config)
        _, expected_val, test = old_multi_splits(self.root)
        self.assertEqual([len(train.dataset), len(val.dataset), len(test)], [2504, 313, 313])
        self.assertEqual(val.dataset.indices, expected_val.indices)
        self.assertFalse(set(val.dataset.indices) & set(test.indices))
        self.assertEqual(len(list(iter_samples("old_multi", self.root))), 313)

    def test_new_validation_uses_bundled_tiles(self):
        self.config["dataset_type"] = "new_multi"
        split_dir = Sen2_MTC_New_Multi.DEFAULT_SPLIT_DIR
        # A different set of lists at the dataset root must not override the paper split.
        for split in ("train", "val", "test"):
            (self.root / f"{split}.txt").write_text("OTHER\n")
        for split in ("train", "val"):
            for tile in Sen2_MTC_New_Multi.read_tiles(split_dir, split):
                folder = self.root / "Sen2_MTC" / tile / "cloudless"
                folder.mkdir(parents=True)
                (folder / f"{tile}_0.tif").touch()
        train, val = create_dataloaders(self.config)
        self.assertEqual((train.dataset.mode, val.dataset.mode), ("train", "val"))
        self.assertEqual((len(train.dataset), len(val.dataset)), (34, 5))
        test = Sen2_MTC_New_Multi.read_tiles(split_dir, "test")
        self.assertTrue(set(test).isdisjoint(val.dataset.tile_list))
        self.assertEqual(len(list(iter_samples("new_multi", self.root))), 687)

    def test_new_rejects_custom_split_overlap(self):
        self.config.update(dataset_type="new_multi", split_dir=self.root)
        for split, tile in (("train", "A"), ("val", "B"), ("test", "B")):
            (self.root / f"{split}.txt").write_text(tile)
            (self.root / "Sen2_MTC" / tile / "cloudless").mkdir(parents=True, exist_ok=True)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            create_dataloaders(self.config)

    def test_asia_without_validation_never_selects_on_test(self):
        self.make_patch("train", 1)
        self.make_patch("test", 2)
        train, val = create_dataloaders(self.config)
        self.assertEqual(len(train.dataset), 1)
        self.assertIsNone(val)
        model = torch.nn.Linear(1, 1)
        result = save_model(model, 1, self.config, {"train_loss": 0.1}, float("inf"))
        self.assertTrue((self.root / "model_epoch_1.pth").exists())
        self.assertFalse((self.root / "best.pth").exists())
        self.assertEqual(result, float("inf"))

    def test_asia_with_separate_validation(self):
        for index, split in enumerate(("train", "val", "test")):
            self.make_patch(split, index)
        train, val = create_dataloaders(self.config)
        self.assertTrue(train.dataset.augment)
        self.assertFalse(val.dataset.augment)
        self.assertEqual(val.dataset.mode, "val")
        self.assertEqual(val.dataset.samples[0]["id"], "roi/S2/patch_1")
        model = torch.nn.Linear(1, 1)
        best = save_model(model, 1, self.config, {"val_mse": 0.2}, float("inf"))
        self.assertEqual(best, 0.2)
        self.assertTrue((self.root / "best.pth").exists())
        self.assertEqual(save_model(model, 2, self.config, {"val_mse": 0.4}, best), best)

    def test_asia_rejects_duplicate_patch_ids(self):
        self.make_patch("train", 1)
        self.make_patch("val", 2)
        self.make_patch("test", 2)
        with self.assertRaisesRegex(ValueError, "also appears in test"):
            create_dataloaders(self.config)
        self.make_patch("val", 1)
        with self.assertRaisesRegex(ValueError, "train/val patch overlap"):
            create_dataloaders(self.config)
