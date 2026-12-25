"""Shared RGB folder evaluation used by all four RGB command-line tools."""
import argparse
import csv
import json
import sys
import tempfile
import time
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

if not __package__:  # Support both python -m evaluation.eval and python evaluation/eval.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metrics import calculate_sam_rgb, psnr_skimage, ssim_skimage


SCORES = ("psnr", "ssim", "sam", "lpips")
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def image_index(directory, extensions=IMAGE_EXTS):
    """Index images by complete filename stem, rejecting ambiguous duplicate IDs."""
    images = {}
    for path in sorted(Path(directory).iterdir()):
        if path.is_file() and path.suffix.lower() in extensions:
            if path.stem in images:
                raise ValueError(f"Duplicate image stem: {images[path.stem]} and {path}")
            images[path.stem] = path
    return images


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


class ImagePairDataset(Dataset):
    """Match each prediction with its exact reference, regardless of extension."""

    def __init__(self, gt_dir, pred_dir):
        gt = image_index(gt_dir)
        pred = image_index(pred_dir)
        self.filenames = sorted(gt.keys() & pred.keys())
        self.gt_paths = [gt[name] for name in self.filenames]
        self.pred_paths = [pred[name] for name in self.filenames]
        if len(gt) != len(pred) or len(pred) != len(self.filenames):
            warnings.warn(
                f"Using {len(self.filenames)} exact pairs. Unmatched predictions: "
                f"{len(pred.keys() - gt.keys())}, unmatched references: {len(gt.keys() - pred.keys())}."
            )

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        name = self.filenames[idx]
        gt = read_rgb(self.gt_paths[idx])
        pred = read_rgb(self.pred_paths[idx])
        if gt.shape != pred.shape:
            raise ValueError(f"Shape mismatch for {name}: {gt.shape} vs {pred.shape}")
        return {"filename": name, "gt": gt, "pred": pred}


def evaluation_device(use_cpu):
    # Match the precision settings of inference.test_png and inference.test_png_old.
    device = torch.device("cpu" if use_cpu or not torch.cuda.is_available() else "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return device


def load_lpips(net, device):
    from lpips import LPIPS

    return LPIPS(net=net).to(device).eval()


def calculate_lpips(lpips_model, gt_img, pred_img, device):
    def tensor(image):
        value = torch.from_numpy(image.astype(np.float32)) / 127.5 - 1.0
        return value.permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        return lpips_model(tensor(gt_img), tensor(pred_img)).item()


def score_pair(gt, pred, lpips_model, device):
    return {
        "psnr": float(psnr_skimage(gt, pred)) if not np.array_equal(gt, pred) else float("inf"),
        "ssim": float(ssim_skimage(gt, pred)),
        "sam": float(calculate_sam_rgb(gt, pred)),
        "lpips": calculate_lpips(lpips_model, gt, pred, device) if lpips_model is not None else float("nan"),
    }


def nanmean(values):
    """Exclude undefined SAM values and handle a completely undefined group."""
    values = np.asarray(values, dtype=np.float64)
    valid = values[~np.isnan(values)]
    return float(valid.mean()) if valid.size else float("nan")


def mean_scores(rows):
    return {key: nanmean([row[key] for row in rows]) for key in SCORES}


def save_fid_pair(directory, name, gt, pred):
    for kind, image in (("real", gt), ("pred", pred)):
        folder = Path(directory) / kind
        folder.mkdir(exist_ok=True)
        Image.fromarray(image).save(folder / f"{name}.png")


def compute_fid(directory, count, device):
    if directory is None:
        return float("nan")
    if count < 2:
        warnings.warn("FID requires at least two matched image pairs. Skipping FID.")
        return float("nan")

    from cleanfid import fid

    return float(fid.compute_fid(str(Path(directory) / "real"), str(Path(directory) / "pred"),
                                 device=device, num_workers=0))


def evaluate(gt_dir, pred_dir, output_dir="evaluation_results", lpips_net="alex",
             workers=4, use_cpu=False, *, skip_lpips=False, skip_fid=False,
             cloud_value=None, cloud_bins=None, cloud_txt_path=None):
    """Score same-sized uint8 RGB pairs. Optionally aggregate by cloud cover."""
    dataset = ImagePairDataset(gt_dir, pred_dir)
    if not dataset:
        raise ValueError(f"No exact image pairs found between {gt_dir} and {pred_dir}")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=workers)
    device = evaluation_device(use_cpu)
    lpips_model = None if skip_lpips else load_lpips(lpips_net, device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "gt_dir": str(gt_dir), "pred_dir": str(pred_dir), "output_dir": str(output),
        "workers": workers, "use_cpu": use_cpu, "lpips_net": lpips_net,
        "skip_lpips": skip_lpips, "skip_fid": skip_fid,
        "cloud_stats": cloud_value is not None,
        "cloud_txt_path": str(cloud_txt_path) if cloud_txt_path else None,
        "cloud_bins": [v if np.isfinite(v) else str(v) for v in cloud_bins] if cloud_bins else None,
        "evaluation_time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Stage only matched pairs in a fresh directory. Never clear an existing input folder.
    rows = []
    with (nullcontext(None) if skip_fid else tempfile.TemporaryDirectory(dir=output)) as fid_dir:
        for batch in tqdm(loader, desc=f"Evaluating {Path(pred_dir).name}"):
            name = batch["filename"][0]
            gt = batch["gt"][0].numpy()
            pred = batch["pred"][0].numpy()
            scores = score_pair(gt, pred, lpips_model, device)
            rows.append({"filename": name, **scores})
            if fid_dir is not None:
                save_fid_pair(fid_dir, name, gt, pred)
        averages = mean_scores(rows)
        averages["fid"] = compute_fid(fid_dir, len(rows), device)

    with (output / "detailed_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", *SCORES])
        writer.writeheader()
        writer.writerows(rows)
    summary = [
        f"Evaluation time: {config['evaluation_time']}", f"References: {gt_dir}",
        f"Predictions: {pred_dir}", f"Total images: {len(rows)}",
    ]
    summary.extend(f"{key.upper()}: {value:.6f}" for key, value in averages.items())
    (output / "summary_metrics.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    if cloud_value is not None:
        from evaluation.cloud import write_cloud_summary

        write_cloud_summary(output / "summary_metrics_by_cloud.txt", rows, cloud_value, cloud_bins, mean_scores)
    return averages


def add_metric_args(parser):
    parser.add_argument("--gt-dir", required=True, help="Directory of reference images.")
    parser.add_argument("--lpips-net", default="alex", choices=["alex", "vgg", "squeeze"])
    parser.add_argument("--use-cpu", action="store_true", help="Run metric networks on the CPU.")
    parser.add_argument("--skip-lpips", action="store_true", help="Skip the LPIPS network.")
    parser.add_argument("--skip-fid", action="store_true", help="Skip Clean-FID and temporary images.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate RGB predictions against exact reference stems.")
    add_metric_args(parser)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--output-dir", default="evaluation_results")
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args(argv)


if __name__ == "__main__":
    evaluate(**vars(parse_args()))
