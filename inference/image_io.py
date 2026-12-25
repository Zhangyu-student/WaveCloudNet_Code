"""Shared image exports for unpaired inference and paired evaluation."""
from pathlib import Path

from PIL import Image
import tifffile


def write_multiband_tiff(path, image):
    """Write one HWC image with interleaved samples, readable as CHW in rasterio."""
    tifffile.imwrite(path, image, ome=True, metadata={"axes": "YXS"},
                     photometric="minisblack", planarconfig="contig")


def save_images_for_fid(images, base_filename, fid_dir):
    """Keep the single-image stem and give each member of a batch a unique suffix."""
    directory = Path(fid_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images):
        suffix = f"_{index}" if len(images) > 1 else ""
        Image.fromarray(image).save(directory / f"{base_filename}{suffix}.png")
