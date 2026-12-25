"""Export the individual RGB panels and attention maps without titles."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from visualize import attention_map, linear_stretch


def visualize_comparison(
    cloudy_input, output, target, epoch, save_dir,
    att_layer1=None, att_layer2=None,
    percent_stretch=2, cmap="viridis", save_inputs_T=3,
):
    """Save selected observations, output, reference and attention maps as PNGs."""
    root = Path(save_dir)

    def save_panel(array, folder, suffix):
        dest = root / folder
        dest.mkdir(parents=True, exist_ok=True)
        pixels = (np.clip(array, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(pixels).save(dest / f"{epoch}_{suffix}.png")

    frames = cloudy_input if save_inputs_T is None else cloudy_input[:save_inputs_T]
    for i, frame in enumerate(frames, start=1):
        save_panel(linear_stretch(frame, percent_stretch), "inputs", f"T{i}")
    save_panel(linear_stretch(output, percent_stretch), "output", "output")
    save_panel(linear_stretch(target, percent_stretch), "gt", "gt")

    colorize = plt.get_cmap(cmap)
    for level, maps in enumerate((att_layer1, att_layer2), start=1):
        if maps is None:
            continue
        for i, att in enumerate(maps):
            plane = attention_map(att, cloudy_input.shape[-2:])
            shifted = plane - plane.min()
            scale = shifted.max()
            normalized = shifted / scale if scale >= 1e-8 else np.zeros_like(plane)
            label = f"T{i + 1}" if i < 3 else "fused"
            save_panel(colorize(normalized)[..., :3], f"att_layer{level}_raw", f"{label}_att")
