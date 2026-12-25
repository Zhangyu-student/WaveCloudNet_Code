"""Apply a WaveCloudNet checkpoint to three aligned observations or a test set."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import tifffile
import torch

from inference.image_io import write_multiband_tiff
from models.WaveCloudNet import WaveDH


CHANNELS = {"old_multi": 3, "new_multi": 3, "s2asiawest": 10}
ASIA_BANDS = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12]


def load_model(dataset, checkpoint, device):
    channels = CHANNELS[dataset]
    model = WaveDH(input_nc=channels, output_nc=channels, ngf=32, n_lo_b=2, n_bottles=3)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def read_frame(path, dataset):
    if dataset == "old_multi":
        with Image.open(path) as image:
            data = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(data).permute(2, 0, 1).sub(0.5).div(0.5)

    data = tifffile.imread(path).astype(np.float32)
    bands = (3, 4) if dataset == "new_multi" else (13,)
    if data.ndim != 3:
        raise ValueError(f"Expected a multiband TIFF, got {data.shape} at {path}")
    if data.shape[-1] in bands:
        data = data.transpose(2, 0, 1)
    if data.shape[0] not in bands:
        raise ValueError(f"Expected {bands} source bands, got {data.shape} at {path}")
    if dataset == "new_multi":
        return torch.from_numpy(data[:3] / 10000.0).sub(0.5).div(0.5)
    return torch.from_numpy(data[ASIA_BANDS] / 10000.0)


def encode_prediction(prediction, dataset):
    """Match the benchmark export conventions, including uint8/uint16 truncation."""
    image = prediction.permute(1, 2, 0).cpu().numpy()
    if dataset == "s2asiawest":
        return np.clip(image * 10000, 0, 10000).astype(np.uint16)
    image = image * 0.5 + 0.5
    if dataset == "new_multi":
        image = np.clip(image * 10000, 0, 2000)
        image -= image.min()
        maximum = image.max()
        image = image / maximum if maximum > 0 else np.ones_like(image)
    return (255 * np.clip(image, 0, 1)).astype(np.uint8)


def iter_samples(dataset, root, ids=None):
    if dataset == "s2asiawest":
        test = root / "test"
        for first in sorted(test.rglob("IN1__*.tif")):
            folder = first.parent
            frames = []
            for i in (1, 2, 3):
                matches = list(folder.glob(f"IN{i}__*.tif"))
                if len(matches) != 1:
                    raise ValueError(f"Expected one IN{i} file in {folder}")
                frames.append(matches[0])
            yield folder.relative_to(test) / "prediction.tif", frames
        return

    if ids is None:
        split = "old" if dataset == "old_multi" else "new"
        ids = Path(__file__).resolve().parents[1] / "splits" / f"sen2_mtc_{split}_test_ids.txt"
    names = ids.read_text(encoding="utf-8-sig").split()

    if len(names) != len(set(names)):
        raise ValueError("Sample IDs must be unique")
    for name in names:
        if not name or not all(c.isalnum() or c in "_-" for c in name):
            raise ValueError(f"Invalid sample ID: {name}")
        if dataset == "old_multi":
            folder, ext = root / "cloudy", ".jpg"
        else:
            folder = root / "Sen2_MTC" / name.rsplit("_", 1)[0] / "cloud"
            ext = ".tif"
        yield Path(name + ".png"), [folder / f"{name}_{i}{ext}" for i in range(3)]


@torch.inference_mode()
def predict(model, frames, dataset, device):
    observations = [read_frame(path, dataset) for path in frames]
    sizes = [tuple(frame.shape[-2:]) for frame in observations]
    if len(sizes) != 3 or len(set(sizes)) != 1:
        raise ValueError(f"Expected three aligned observations of the same size, got {sizes}")
    h, w = sizes[0]
    if h < 64 or w < 64 or h % 8 or w % 8:
        raise ValueError(f"Expected height and width >= 64 and divisible by 8, got {(h, w)}")
    inputs = torch.stack(observations)
    if not torch.isfinite(inputs).all():
        raise ValueError("Input contains NaN or Inf")
    out = model(inputs.unsqueeze(0).to(device))[0][0]
    if out.shape != inputs.shape[1:] or not torch.isfinite(out).all():
        raise ValueError("Invalid model output")
    return encode_prediction(out, dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=CHANNELS)
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", type=Path, nargs=3, metavar=("T0", "T1", "T2"),
                        help="Aligned observations with height and width >= 64 and divisible by 8")
    source.add_argument("--data-root", type=Path)
    parser.add_argument("--ids", type=Path, help="RGB sample stems, one per line (default: bundled test IDs)")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing prediction files")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.ids and (args.inputs or args.dataset == "s2asiawest"):
        parser.error("--ids requires --data-root and an RGB dataset")
    asia = args.dataset == "s2asiawest"
    if args.inputs:
        samples = [(Path("prediction.tif" if asia else "prediction.png"), args.inputs)]
    else:
        samples = iter_samples(args.dataset, args.data_root, args.ids)
    model = load_model(args.dataset, args.checkpoint, args.device)
    count = 0
    for name, frames in samples:
        dest = args.output / name
        if dest.is_symlink():
            raise ValueError(f"Refusing to write through a symbolic link: {dest}")
        if dest.exists():
            if not args.overwrite:
                raise FileExistsError(f"{dest} exists. Choose a new output directory or pass --overwrite.")
            if any(dest.samefile(source_path) for source_path in frames):
                raise ValueError(f"Refusing to overwrite an input: {dest}")
        image = predict(model, frames, args.dataset, args.device)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if asia:
            write_multiband_tiff(dest, image)
        else:
            Image.fromarray(image).save(dest)
        count += 1
    if not count:
        parser.error("No samples found. Check the data directory and split.")
    print(f"Saved {count} predictions to {args.output}")


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    main()
