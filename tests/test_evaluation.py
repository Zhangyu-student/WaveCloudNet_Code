"""RGB folder regressions. These tests do not download metric networks."""
import csv
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from evaluation import cloud
from evaluation import eval as rgb
from evaluation import eval_by_different_cloud_new as new
from evaluation import eval_by_different_cloud_old as old
from evaluation import eval_multi_folders as multiple


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.gt = self.root / "fid_real"
        self.pred = self.root / "fid_generated"
        self.gt.mkdir()
        self.pred.mkdir()
        self.target = np.random.default_rng(7).integers(0, 256, (32, 40, 3), dtype=np.uint8)
        self.output = np.roll(self.target, 1, axis=0)
        self.offline = dict(skip_lpips=True, skip_fid=True, use_cpu=True)

    def pair(self, name):
        Image.fromarray(self.target).save(self.gt / f"{name}.png")
        Image.fromarray(self.output).save(self.pred / f"{name}.png")

    def test_exact_stems_and_duplicate_rejection(self):
        self.pair("tile_10")
        Image.fromarray(self.output).save(self.pred / "tile_1.jpg")
        for tool in (rgb, old, new):
            with self.assertWarnsRegex(UserWarning, "Unmatched predictions: 1"):
                data = tool.ImagePairDataset(self.gt, self.pred)
            self.assertEqual(data.filenames, ["tile_10"])
        Image.fromarray(self.target).save(self.gt / "tile_10.jpg")
        with self.assertRaisesRegex(ValueError, "Duplicate image stem"):
            rgb.ImagePairDataset(self.gt, self.pred)

    def test_old_and_new_metrics_match_inference_conventions(self):
        self.pair("01WFN_60009000")
        expected_psnr = peak_signal_noise_ratio(self.target, self.output, data_range=255)
        expected_ssim = structural_similarity(self.target, self.output, data_range=255, channel_axis=-1)
        for evaluate in (old.evaluate, new.evaluate_one, rgb.evaluate):
            with self.subTest(tool=evaluate.__module__):
                folder = self.root / evaluate.__module__
                scores = evaluate(self.gt, self.pred, folder, workers=0, **self.offline)
                self.assertEqual(scores["psnr"], expected_psnr)
                self.assertEqual(scores["ssim"], expected_ssim)
                self.assertTrue(np.isfinite(scores["sam"]))
                with (folder / "detailed_metrics.csv").open(encoding="utf-8") as file:
                    row = next(csv.DictReader(file))
                self.assertEqual(float(row["ssim"]), expected_ssim)

    def test_no_black_pixel_sam_warning(self):
        black = np.zeros_like(self.target)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            scores = rgb.score_pair(black, black, None, "cpu")
            self.assertTrue(np.isnan(scores["sam"]))
            self.assertTrue(np.isnan(rgb.mean_scores([scores])["sam"]))
            self.assertEqual(scores["ssim"], 1)
            self.assertEqual(scores["psnr"], float("inf"))

    def test_mismatched_or_unreadable_images_fail(self):
        self.pair("sample")
        path = self.pred / "sample.png"
        Image.fromarray(self.output[:-1]).save(path)
        with self.assertRaisesRegex(ValueError, "Shape mismatch"):
            rgb.ImagePairDataset(self.gt, self.pred)[0]
        path.write_bytes(b"invalid data")
        with self.assertRaises(OSError):
            rgb.ImagePairDataset(self.gt, self.pred)[0]

    def test_old_default_bins_and_boundaries(self):
        self.pair("01WFN_60009000")
        cover = self.root / "cover.txt"
        cover.write_text("region cloudiness\n01WFN_60009000 0.30\n", encoding="utf-8")
        args = old.parse_args(["--gt-dir", str(self.gt), "--pred-dir", str(self.pred),
                               "--output-dir", str(self.root), "--workers", "0", "--use-cpu",
                               "--cloud-txt", str(cover), "--skip-lpips", "--skip-fid"])
        old.evaluate(**vars(args))
        report = (self.root / "summary_metrics_by_cloud.txt").read_text(encoding="utf-8")
        self.assertIn("[0.3-0.6] n=1", report)
        labels = cloud.build_cloud_labels(cloud.OLD_BINS)
        self.assertEqual(cloud.assign_cloud_bin(1.0, cloud.OLD_BINS, labels), "0.6-1")
        with self.assertRaisesRegex(ValueError, "increasing"):
            cloud.build_cloud_labels([0, 0.5, 0.5, 1])

    def test_new_patch_then_tile_then_mean(self):
        mapping = {"T12TUR_R027_0": 12, "T12TUR_R027_1": 18}
        means = new.build_tile_mean_cloud(mapping)
        self.assertEqual(new.get_cloud_value_for_filename("T12TUR_R027_2", mapping, means), 15)
        mapping["T12TUR_R027"] = 25
        self.assertEqual(new.get_cloud_value_for_filename("T12TUR_R027_2", mapping, means), 25)
        self.assertEqual(new.get_cloud_value_for_filename("T12TUR_R027_1", mapping, means), 18)

    def test_multi_folder_reports_unmatched_predictions(self):
        self.pair("tile_10")
        Image.fromarray(self.output).save(self.pred / "tile_1.png")
        args = multiple.parse_args(["--gt-dir", str(self.gt), "--pred-dirs", str(self.pred),
                                    "--output-dir", str(self.root), "--use-cpu",
                                    "--skip-lpips", "--skip-fid"])
        summary, = multiple.evaluate_many(**vars(args))
        self.assertEqual((summary["matched_images"], summary["missing_or_failed_images"]), (1, 1))
        self.assertTrue((self.root / "all_summary_metrics.csv").is_file())

    def test_fid_staging_keeps_input_folder_intact(self):
        self.pair("one")
        self.pair("two")
        def inspect(directory, count, device):
            self.assertEqual(count, 2)
            for side in ("real", "pred"):
                self.assertEqual(len(list((Path(directory) / side).glob("*.png"))), count)
            return 0.25

        with patch("evaluation.eval.compute_fid", side_effect=inspect):
            result = rgb.evaluate(self.gt, self.pred, self.root, workers=0, use_cpu=True, skip_lpips=True)
        self.assertEqual(result["fid"], 0.25)
        self.assertEqual(len(list(self.gt.glob("*.png"))), 2)
