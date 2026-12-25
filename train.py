"""Train WaveCloudNet on a paired multi-temporal dataset."""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

from loss import MultiLoss
from metrics import calculate_sam_rgb, process_rgb, psnr_skimage, ssim_skimage
from setup_utils import create_dataloaders, create_model
from training_utils import (
    create_optimizer, create_scheduler, save_model, setup_tensorboard, visualize_results,
)


def parse_config():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("old_multi", "new_multi", "s2asiawest"), required=True)
    parser.add_argument("--data-root", type=Path, required=True, help="Dataset root directory")
    parser.add_argument("--split-dir", type=Path, help="New tile lists (default: bundled paper split)")
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pretrained", type=Path, help="Initialize from a compatible state_dict")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("epochs and batch size must be positive, num-workers must be nonnegative")
    if args.split_dir and args.dataset != "new_multi":
        parser.error("--split-dir applies only to new_multi")
    return {
        "dataset_type": args.dataset, "data_root": args.data_root, "split_dir": args.split_dir,
        "device": args.device, "num_epochs": args.epochs, "batch_size": args.batch_size,
        "num_workers": args.num_workers, "pretrained_path": args.pretrained,
        "save_dir": args.save_dir, "log_dir": args.save_dir / "runs",
        "vis_dir": args.save_dir / "visualizations", "log_file": args.save_dir / "train_logs.csv",
    }


def image_metrics(prediction, reference, dataset):
    """Compute per-image monitoring metrics. AsiaWest uses all ten bands."""
    if dataset != "s2asiawest":
        pred = process_rgb(prediction, dataset)
        if dataset == "old_multi":
            gt = ((reference * 0.5 + 0.5) * 255).round().clamp(0, 255)
            gt = gt.permute(1, 2, 0).byte().numpy()
        else:
            gt = process_rgb(reference, dataset)
        return psnr_skimage(gt, pred), ssim_skimage(gt, pred), calculate_sam_rgb(gt, pred)

    # Match the 16-bit TIFF export protocol before averaging per-band scores.
    pred = np.clip(prediction.numpy() * 10000, 0, 10000).astype(np.uint16).astype(np.float32) / 10000
    gt = reference.numpy()
    psnr = np.mean([peak_signal_noise_ratio(x, y, data_range=1) for x, y in zip(gt, pred)])
    ssim = structural_similarity(gt, pred, data_range=1, channel_axis=0)
    denom = np.linalg.norm(gt, axis=0) * np.linalg.norm(pred, axis=0)
    valid = denom > 1e-6
    cos = (gt * pred).sum(axis=0)[valid] / denom[valid]
    sam = np.degrees(np.arccos(np.clip(cos, -1, 1))).mean() if valid.any() else np.nan
    return psnr, ssim, sam


@torch.no_grad()
def validate_model(model, loader, loss_fn, config):
    model.eval()
    device = config["device"]
    totals = {}
    scores = []
    for batch in tqdm(loader, desc="Validation", leave=False):
        target = batch["gt_image"].to(device)
        output, _, _ = model(batch["cond_image"].to(device))
        loss, parts = loss_fn(output, target)
        if not torch.isfinite(loss) or not torch.isfinite(output).all():
            raise FloatingPointError("Non-finite output or loss during validation")
        parts.update(loss=loss.item(), mse=F.mse_loss(output, target).item(),
                     mae=F.l1_loss(output, target).item())
        for name, value in parts.items():
            totals[name] = totals.get(name, 0.0) + value * len(target)
        for pred, ref in zip(output.cpu(), target.cpu()):
            scores.append(image_metrics(pred, ref, config["dataset_type"]))

    if not scores:
        raise ValueError("Validation requires at least one sample.")
    results = {f"val_{key}": value / len(scores) for key, value in totals.items()}
    # A black image can have undefined SAM but still contribute PSNR and SSIM.
    for name, column in zip(("val_psnr", "val_ssim", "val_sam"), np.asarray(scores).T):
        results[name] = np.nan if np.isnan(column).all() else np.nanmean(column)
    return results


def train_epoch(model, loader, loss_fn, optimizer, device, writer, epoch):
    model.train()
    totals = {}
    progress = tqdm(loader, desc=f"Epoch {epoch}", leave=False)
    for step, batch in enumerate(progress):
        inputs = batch["cond_image"].to(device)
        target = batch["gt_image"].to(device)
        optimizer.zero_grad()
        output, _, _ = model(inputs)
        loss, parts = loss_fn(output, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {step}")
        loss.backward()
        optimizer.step()

        parts["train_loss"] = loss.item()
        for name, value in parts.items():
            totals[name] = totals.get(name, 0.0) + value * len(target)
            if step % 10 == 0:
                writer.add_scalar(f"Batch/{name}", value, (epoch - 1) * len(loader) + step)
        progress.set_postfix(loss=f"{loss.item():.4f}")
    return {key: value / len(loader.dataset) for key, value in totals.items()}


def main():
    config = parse_config()
    seed = 2025
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    train, valid = create_dataloaders(config)
    if valid is None:
        print(f"Training on {len(train.dataset)} samples. No val/ directory. "
              "Skipping validation and best.pth selection. Saving each epoch.")
        if (config["save_dir"] / "best.pth").exists():
            print("An existing best.pth belongs to an earlier run and will be left unchanged.")
    else:
        print(f"Training on {len(train.dataset)} samples, validating on {len(valid.dataset)}.")
    model = create_model(config)
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)
    dataset = config["dataset_type"]
    loss_fn = MultiLoss(config["device"], alpha=5 if dataset == "new_multi" else 1,
                        gamma=1, delta=1, signed_rgb=dataset != "s2asiawest")

    config["save_dir"].mkdir(parents=True, exist_ok=True)
    best_mse = float("inf")
    with setup_tensorboard(config) as writer, config["log_file"].open("w", newline="") as log:
        for epoch in range(1, config["num_epochs"] + 1):
            writer.add_scalar("Learning Rate", scheduler.get_last_lr()[0], epoch)
            stats = train_epoch(model, train, loss_fn, optimizer, config["device"], writer, epoch)
            scheduler.step()
            if valid is not None:
                stats.update(validate_model(model, valid, loss_fn, config))
            best_mse = save_model(model, epoch, config, stats, best_mse)
            if epoch == 1:
                table = csv.DictWriter(log, fieldnames=["epoch", *stats])
                table.writeheader()
            table.writerow({"epoch": epoch, **stats})
            log.flush()
            for key, value in stats.items():
                writer.add_scalar(f"Epoch/{key}", value, epoch)
            message = f"Epoch {epoch}: train loss {stats['train_loss']:.4f}"
            if valid is not None:
                message += (f", validation PSNR {stats['val_psnr']:.2f} dB, "
                            f"SSIM {stats['val_ssim']:.4f}")
                visualize_results(model, valid, config, epoch, writer)
            print(message)


if __name__ == "__main__":
    main()
