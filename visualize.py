"""Visual comparison of three observations, a reconstruction and a reference."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch.nn.functional as F


def linear_stretch(img_chw, percent=2):
    """Stretch each channel independently and return a display-ready HWC array."""
    if not 0 <= percent < 50:
        raise ValueError("percent must be in [0, 50)")
    image = img_chw.detach().float().cpu().numpy().transpose(1, 2, 0)
    stretched = np.empty_like(image)
    for c in range(image.shape[-1]):
        channel = image[..., c]
        low, high = np.percentile(channel, [percent, 100 - percent])
        span = high - low
        values = channel if span < 1e-8 else (channel - low) / span
        stretched[..., c] = np.clip(values, 0, 1)
    return stretched


def attention_map(attention, size):
    """Resize the first attention channel of a single sample to the input grid."""
    att = attention.detach()
    if att.ndim not in (2, 3, 4):
        raise ValueError(f"Unsupported attention shape: {tuple(att.shape)}")
    plane = att.reshape(-1, *att.shape[-2:])[:1].unsqueeze(0)
    resized = F.interpolate(plane, size=size, mode="bilinear", align_corners=False)
    return resized[0, 0].cpu().numpy()


def visualize_comparison(cloudy_input, output, target, epoch, save_dir,
                         att_layer1=None, att_layer2=None):
    """Show three dates followed by the fused mask at each attention scale."""
    fig = plt.figure(figsize=(20, 12))
    try:
        images = [*cloudy_input[:3], output, target]
        titles = ["Input T1", "Input T2", "Input T3", "Model Output", "Ground Truth"]
        for col, (image, title) in enumerate(zip(images, titles), start=1):
            ax = fig.add_subplot(3, 5, col)
            ax.imshow(linear_stretch(image))
            ax.set_title(title)
            ax.axis("off")

        for level, maps in enumerate((att_layer1, att_layer2), start=1):
            if maps is None:
                continue
            for i, att in enumerate(maps):
                ax = fig.add_subplot(3, 5, level * 5 + i + 1)
                ax.imshow(attention_map(att, cloudy_input.shape[-2:]), cmap="viridis")
                title = f"T{i + 1} Layer{level} Att" if i < 3 else f"Fused NonLocal L{level} Att"
                ax.set_title(title)
                ax.axis("off")

        fig.tight_layout()
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(save_dir) / f"epoch_{epoch}.png", bbox_inches="tight", dpi=300)
    finally:
        plt.close(fig)
