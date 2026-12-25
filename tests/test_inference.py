"""Exercise the released architecture and image exports on CPU without downloads."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from PIL import Image
import rasterio
import tifffile
import torch

from inference import predict
from inference.image_io import save_images_for_fid, write_multiband_tiff
from models.WaveCloudNet import WaveDH


class InferenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_rectangular_wavelet_forward(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        model = WaveDH().eval()
        self.assertIn("hi_layer1_att.res_conv.weight", model.state_dict())
        self.assertIn("non_local_pyramid.2.fuse.weight", model.state_dict())
        with patch.object(predict, "read_frame", return_value=torch.zeros(3, 64, 72)):
            result = predict.predict(model, range(3), "old_multi", "cpu")
        self.assertEqual(result.shape, (64, 72, 3))
        self.assertEqual(result.dtype, np.uint8)

    def test_invalid_dimensions(self):
        for h, w in ((56, 64), (64, 56), (65, 72), (72, 65)):
            with self.subTest(h=h, w=w), patch.object(predict, "read_frame", return_value=torch.zeros(3, h, w)):
                with self.assertRaisesRegex(ValueError, "divisible by 8"):
                    predict.predict(None, range(3), "old_multi", "cpu")
        observations = [torch.zeros(3, 64, w) for w in (64, 72, 64)]
        with patch.object(predict, "read_frame", side_effect=observations):
            with self.assertRaisesRegex(ValueError, "same size"):
                predict.predict(None, range(3), "old_multi", "cpu")

    def test_asiawest_band_order_and_tiff_round_trip(self):
        source = self.root / "input.tif"
        bands = np.broadcast_to(np.arange(13, dtype=np.uint16) * 500, (64, 72, 13))
        write_multiband_tiff(source, bands)
        frame = predict.read_frame(source, "s2asiawest")
        expected = bands[:, :, [1, 2, 3, 4, 5, 6, 7, 8, 11, 12]]
        dest = self.root / "prediction.tif"
        write_multiband_tiff(dest, predict.encode_prediction(frame, "s2asiawest"))
        np.testing.assert_array_equal(tifffile.imread(dest), expected)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
            with rasterio.open(dest) as image:
                np.testing.assert_array_equal(image.read(), expected.transpose(2, 0, 1))

    def test_fid_batch_preserves_each_image(self):
        images = [np.full((8, 8, 3), v, dtype=np.uint8) for v in (12, 90)]
        save_images_for_fid(images, "group", self.root)
        for i, expected in enumerate(images):
            with Image.open(self.root / f"group_{i}.png") as saved:
                np.testing.assert_array_equal(np.asarray(saved), expected)
        save_images_for_fid(images[:1], "single", self.root)
        self.assertTrue((self.root / "single.png").exists())

    def test_overwrite_is_explicit_and_protects_inputs(self):
        source = self.root / "input.png"
        dest = self.root / "prediction.png"
        Image.new("RGB", (64, 64), "black").save(source)
        Image.new("RGB", (64, 64), "white").save(dest)
        argv = ["predict", "--dataset", "old_multi", "--device", "cpu", "--checkpoint", "unused",
                "--output", str(self.root), "--inputs", *([str(source)] * 3)]
        with patch.object(sys, "argv", argv), patch.object(predict, "load_model", return_value=lambda x: (x[:, 0],)):
            with self.assertRaises(FileExistsError):
                predict.main()
            argv.append("--overwrite")
            predict.main()
            with Image.open(dest) as result:
                self.assertEqual(result.getpixel((0, 0)), (0, 0, 0))
            argv[-2] = str(dest)
            with self.assertRaisesRegex(ValueError, "overwrite an input"):
                predict.main()
