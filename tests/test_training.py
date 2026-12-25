"""Regression tests for training data, monitoring metrics and loss conventions."""
import math
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
import torch
from PIL import Image

from dataset import MultipleDataset, S2PatchDataset, S2PatchRGBDataset
from loss import MultiLoss
from metrics import calculate_sam_rgb, process_rgb
from train import validate_model


class TrainingDataTests(unittest.TestCase):
    def test_unscaled_asia_flips_keep_all_four_images_aligned(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "patch_1"
            folder.mkdir()
            pixels = np.arange(24 * 32, dtype=np.uint16).reshape(24, 32)
            for name in ("GT", "IN1", "IN2", "IN3"):
                tifffile.imwrite(folder / f"{name}__test.tif", pixels)
            dataset = S2PatchDataset(tmp, scale=1.0, band_indices=None)
            for flip, rotation in ((1, 0), (2, 0), (1, 3)):
                with self.subTest(flip=flip, rotation=rotation):
                    dataset.flip_k[0], dataset.rot_k[0] = flip, rotation
                    expected = np.rot90(np.flip(pixels, 2 - flip), rotation)
                    sample = dataset[0]
                    self.assertTrue(sample["gt_image"].is_contiguous())
                    np.testing.assert_array_equal(sample["gt_image"][0], expected)
                    torch.testing.assert_close(sample["cond_image"],
                                               sample["gt_image"].expand(3, -1, -1, -1))
                    torch.testing.assert_close(dataset[0]["cond_image"], sample["cond_image"])

    def test_old_only_changes_file_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "jpg_data"
            (root / "clear").mkdir(parents=True)
            (root / "cloudy").mkdir()
            image = Image.new("RGB", (8, 8))
            image.save(root / "clear" / "jpg_scene.jpg")
            for t in range(3):
                image.save(root / "cloudy" / f"jpg_scene_{t}.jpg")
            sample = MultipleDataset(str(root), band=3)[0]
            self.assertEqual(Path(sample["path"]), root / "clear" / "jpg_scene.png")

    @patch.dict("sys.modules", {"cv2": None})
    def test_experimental_png_loader_without_opencv(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "patch_1"
            folder.mkdir()
            for name in ("GT", "IN1", "IN2", "IN3"):
                (folder / f"{name}__test.tif").touch()
                Image.new("RGB", (8, 8), (255, 0, 0)).save(folder / f"{name}__test.png")
            sample = S2PatchRGBDataset(tmp, augment=False)[0]
            torch.testing.assert_close(sample["gt_image"][:, 0, 0], torch.tensor([1., 0., 0.]))


class MonitoringTests(unittest.TestCase):
    def test_asia_rgb_uses_selected_bands_in_unit_range(self):
        image = torch.zeros(10, 1, 2)
        image[:4, 0, 0] = torch.tensor([0.25, 0.5, 0.75, 1.0])
        image[:3, 0, 1] = torch.tensor([-1.0, float("nan"), 1.5])
        rgb = process_rgb(image, "s2asiawest")
        self.assertEqual(rgb.dtype, np.uint8)
        np.testing.assert_array_equal(rgb, [[[191, 127, 63], [255, 0, 0]]])

    def test_sam_without_valid_pixels(self):
        black = np.zeros((8, 8, 3), dtype=np.uint8)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            self.assertTrue(math.isnan(calculate_sam_rgb(black, black)))

    @staticmethod
    def validate(target):
        class RedPrediction(torch.nn.Module):
            def forward(self, inputs):
                return inputs[:, 0], [], []

        red = torch.full_like(target, -1)
        red[:, 0] = 1
        batch = {"gt_image": target, "cond_image": red.unsqueeze(1).expand(-1, 3, -1, -1, -1)}
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            return validate_model(RedPrediction(), [batch], MultiLoss("cpu"),
                                  {"device": "cpu", "dataset_type": "old_multi"})

    def test_black_images_do_not_discard_other_validation_scores(self):
        target = torch.full((2, 3, 8, 8), -1.0)
        target[1, 1] = 1.0  # Green vs red has a 90-degree angle. Black has no angle.
        mixed = self.validate(target)
        self.assertAlmostEqual(mixed["val_sam"], 90.0)
        self.assertAlmostEqual(mixed["val_psnr"], 5 * math.log10(3 * 1.5))
        black = self.validate(target[:1])
        self.assertTrue(math.isnan(black["val_sam"]))
        self.assertTrue(math.isfinite(black["val_ssim"]))

    @patch("train.image_metrics", return_value=(np.nan, np.nan, np.nan))
    def test_all_undefined_metrics_leave_validation_loss_intact(self, _):
        scores = self.validate(torch.zeros(1, 3, 8, 8))
        for name in ("val_psnr", "val_ssim", "val_sam"):
            self.assertTrue(math.isnan(scores[name]))
        self.assertTrue(math.isfinite(scores["val_mse"]))


class LossTests(unittest.TestCase):
    def test_spectral_loss_keeps_signed_rgb_and_zero_convention(self):
        loss = MultiLoss("cpu", signed_rgb=True)
        signed = torch.tensor([1., -1., 0.]).view(1, 3, 1, 1)
        self.assertGreater(loss.spectral_loss(signed, -signed).item(), 3.13)
        zeros = torch.zeros_like(signed)
        self.assertAlmostEqual(loss.spectral_loss(zeros, zeros).item(), math.pi / 2)

    def test_gradient_boundaries(self):
        pixels = torch.tensor([[[[0., 2.], [3., 7.]]]])
        dx, dy = MultiLoss("cpu")._image_gradients(pixels)
        torch.testing.assert_close(dx, torch.tensor([[[[2., 0.], [4., 0.]]]]))
        torch.testing.assert_close(dy, torch.tensor([[[[0., 0.], [3., 5.]]]]))
