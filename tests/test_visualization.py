"""Checks for constant channels and the fused, fourth attention map."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
import numpy as np
from PIL import Image
import torch

matplotlib.use("Agg")
import visualize
import visualize2


class VisualizationTests(unittest.TestCase):
    def setUp(self):
        self.rgb = torch.linspace(0, 1, 64).reshape(1, 8, 8).repeat(3, 1, 1)
        self.inputs = self.rgb.repeat(3, 1, 1, 1)
        self.maps = [torch.ones(1, 4, 4)] * 4

    def test_constant_channels_are_finite(self):
        image = torch.tensor([-1., .25, 2.])[:, None, None].expand(3, 5, 5)
        with np.errstate(divide="raise", invalid="raise"):
            result = visualize.linear_stretch(image)
        np.testing.assert_array_equal(result, np.broadcast_to([0, .25, 1], (5, 5, 3)))

    def test_fourth_map_is_a_fused_mask(self):
        with tempfile.TemporaryDirectory() as dest, patch(
                "matplotlib.figure.Figure.savefig", autospec=True) as save:
            visualize.visualize_comparison(self.inputs, self.rgb, self.rgb, 1, dest,
                                           self.maps, self.maps)
            titles = [ax.get_title() for ax in save.call_args.args[0].axes]
        self.assertIn("Fused NonLocal L1 Att", titles)
        self.assertIn("Fused NonLocal L2 Att", titles)
        self.assertFalse(any("T4" in title for title in titles))

    def test_separate_exports_use_requested_stretch(self):
        with tempfile.TemporaryDirectory() as dest:
            visualize2.visualize_comparison(self.inputs, self.rgb, self.rgb, 1, dest,
                                            self.maps, self.maps, percent_stretch=0)
            expected = (self.rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            for filename in ("inputs/1_T1.png", "output/1_output.png", "gt/1_gt.png"):
                with Image.open(Path(dest) / filename) as image:
                    np.testing.assert_array_equal(np.asarray(image), expected)
            for level in (1, 2):
                self.assertTrue((Path(dest) / f"att_layer{level}_raw/1_fused_att.png").is_file())
