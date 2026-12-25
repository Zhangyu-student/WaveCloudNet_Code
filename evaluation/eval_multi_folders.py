import argparse
import csv
import hashlib
import json
import math
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

from tqdm import tqdm

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.eval import (
    SCORES, add_metric_args, calculate_lpips, calculate_sam_rgb, compute_fid, evaluation_device,
    image_index, load_lpips, mean_scores, read_rgb, save_fid_pair, score_pair,
)


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(image_dir):
    return list(image_index(image_dir, IMAGE_EXTS).values())


def safe_name(path):
    resolved = str(Path(path).resolve())
    text = Path(path).name or "pred_dir"
    for ch in '<>:"/\\|?*':
        text = text.replace(ch, "_")
    digest = hashlib.md5(resolved.encode("utf-8")).hexdigest()[:8]
    return f"{text.strip('_')}_{digest}"


def build_gt_index(gt_dir):
    index = image_index(gt_dir, IMAGE_EXTS)
    return index, list(index.values())


def match_gt(pred_path, gt_index, gt_paths, match_mode):
    if pred_path.stem in gt_index:
        return gt_index[pred_path.stem]
    if match_mode == "contains":
        # Explicit opt-in for legacy suffixes. Never choose an arbitrary first hit.
        matches = [path for path in gt_paths if pred_path.stem in path.stem]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous reference for {pred_path.name}")
        if matches:
            return matches[0]
    return None


def evaluate_one_pred_dir(gt_dir, pred_dir, output_dir, gt_index, gt_paths, lpips_model,
                          device, match_mode, *, skip_fid=False):
    pred_dir = Path(pred_dir)
    result_dir = Path(output_dir) / safe_name(pred_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with (nullcontext(None) if skip_fid else tempfile.TemporaryDirectory(dir=result_dir)) as fid_dir:
        for pred_path in tqdm(list_images(pred_dir), desc=f"Evaluating {pred_dir.name}"):
            gt_path = match_gt(pred_path, gt_index, gt_paths, match_mode)
            row = {
                "filename": pred_path.stem,
                "gt_path": str(gt_path) if gt_path else "",
                "pred_path": str(pred_path),
                "status": "ok" if gt_path else "missing_gt",
                **dict.fromkeys(SCORES, float("nan")),
            }
            rows.append(row)
            if not gt_path:
                continue
            try:
                gt, pred = read_rgb(gt_path), read_rgb(pred_path)
            except OSError as exc:
                row["status"] = f"error: {exc}"
                continue
            if gt.shape != pred.shape:
                row["status"] = f"shape_mismatch_gt_{gt.shape}_pred_{pred.shape}"
                continue
            row.update(score_pair(gt, pred, lpips_model, device))
            if fid_dir is not None:
                save_fid_pair(fid_dir, pred_path.stem, gt, pred)

        ok_rows = [row for row in rows if row["status"] == "ok"]
        with (result_dir / "detailed_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            fields = ["filename", "gt_path", "pred_path", "status", *SCORES]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        if not ok_rows:
            raise ValueError(f"No valid image pairs for {pred_dir}. See {result_dir / 'detailed_metrics.csv'}.")
        fid = compute_fid(fid_dir, len(ok_rows), device)

    summary = {
        "gt_dir": str(Path(gt_dir).resolve()),
        "pred_dir": str(pred_dir.resolve()),
        "output_dir": str(result_dir.resolve()),
        "total_pred_images": len(rows),
        "matched_images": len(ok_rows),
        "missing_or_failed_images": len(rows) - len(ok_rows),
        **mean_scores(ok_rows),
        "fid": fid,
    }
    # JSON has no NaN or infinity literals.
    serializable = {k: None if isinstance(v, float) and not math.isfinite(v) else v
                    for k, v in summary.items()}
    with (result_dir / "summary_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(serializable, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return summary


def evaluate_many(gt_dir, pred_dirs, output_dir, lpips_net="alex", use_cpu=False,
                  match_mode="exact", *, skip_lpips=False, skip_fid=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_index, gt_paths = build_gt_index(gt_dir)
    if not gt_paths:
        raise ValueError(f"No GT images found in {gt_dir}")
    device = evaluation_device(use_cpu)
    lpips_model = None if skip_lpips else load_lpips(lpips_net, device)
    run_config = {
        "gt_dir": str(Path(gt_dir).resolve()),
        "pred_dirs": [str(Path(p).resolve()) for p in pred_dirs],
        "output_dir": str(output_dir.resolve()),
        "lpips_net": lpips_net,
        "use_cpu": use_cpu,
        "skip_lpips": skip_lpips,
        "skip_fid": skip_fid,
        "match_mode": match_mode,
        "evaluation_time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, ensure_ascii=False, indent=2)

    summaries = []
    for pred_dir in pred_dirs:
        item = evaluate_one_pred_dir(
            gt_dir, pred_dir, output_dir, gt_index, gt_paths, lpips_model, device, match_mode,
            skip_fid=skip_fid,
        )
        summaries.append(item)
        print(f"{pred_dir}: matched {item['matched_images']}/{item['total_pred_images']} | "
              f"PSNR: {item['psnr']:.4f} | SSIM: {item['ssim']:.4f} | "
              f"SAM: {item['sam']:.4f} | LPIPS: {item['lpips']:.4f} | FID: {item['fid']:.4f}")

    summary_csv = output_dir / "all_summary_metrics.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"All summaries saved to: {summary_csv}")
    return summaries


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate multiple RGB prediction folders.")
    add_metric_args(parser)
    parser.add_argument("--pred-dirs", nargs="+", required=True, help="One or more prediction directories.")
    parser.add_argument("--output-dir", default="evaluation_results_multi_folders", help="Output directory.")
    parser.add_argument("--match-mode", default="exact", choices=["exact", "contains"])
    return parser.parse_args(argv)


if __name__ == "__main__":
    evaluate_many(**vars(parse_args()))
