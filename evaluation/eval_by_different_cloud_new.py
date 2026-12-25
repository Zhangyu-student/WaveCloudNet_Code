"""Evaluate New RGB image pairs, optionally grouped by cloud percentage."""
import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.cloud import (
    NEW_BINS, add_cloud_args, assign_cloud_bin, build_cloud_labels, build_tile_mean_cloud,
    extract_tile_id, get_cloud_value_for_filename, load_cloud_map, parse_cloud_args,
)
from evaluation.eval import (
    ImagePairDataset, add_metric_args, calculate_lpips, calculate_sam_rgb, evaluate as evaluate_rgb,
)


def evaluate_one(gt_dir, pred_dir, output_dir, lpips_net="alex", workers=4, use_cpu=False,
                 cloud_stats=False, cloud_map=None, tile_mean_map=None, cloud_bins=None,
                 *, skip_lpips=False, skip_fid=False, cloud_txt_path=None):
    cloud_value = None
    if cloud_stats or cloud_txt_path is not None:
        if cloud_map is None:
            cloud_map = load_cloud_map(cloud_txt_path)
        if tile_mean_map is None:
            tile_mean_map = build_tile_mean_cloud(cloud_map)

        def cloud_value(name):
            return get_cloud_value_for_filename(name, cloud_map, tile_mean_map)

    return evaluate_rgb(
        gt_dir, pred_dir, output_dir, lpips_net, workers, use_cpu,
        skip_lpips=skip_lpips, skip_fid=skip_fid, cloud_value=cloud_value,
        cloud_bins=NEW_BINS if cloud_bins is None else cloud_bins, cloud_txt_path=cloud_txt_path,
    )


def collect_method_dirs(pred_root, methods=None):
    directories = sorted(path for path in Path(pred_root).iterdir() if path.is_dir())
    if methods is not None:
        missing = set(methods) - {path.name for path in directories}
        if missing:
            raise ValueError(f"Unknown method directories: {sorted(missing)}")
        directories = [path for path in directories if path.name in methods]
    return [str(path) for path in directories]


def evaluate_multi(gt_dir, pred_root=None, pred_dirs=None, output_root="evaluation_results_multi",
                   lpips_net="alex", workers=4, use_cpu=False, cloud_stats=False,
                   cloud_txt_path=None, cloud_bins=None, methods=None,
                   *, skip_lpips=False, skip_fid=False):
    if pred_dirs is None:
        if pred_root is None:
            raise ValueError("Provide pred_root or pred_dirs.")
        excluded = {Path(gt_dir).resolve(), Path(output_root).resolve()}
        pred_dirs = [path for path in collect_method_dirs(pred_root, methods)
                     if Path(path).resolve() not in excluded]
    if not pred_dirs:
        raise ValueError("No prediction folders found.")
    if len({Path(path).name for path in pred_dirs}) != len(pred_dirs):
        raise ValueError("Use distinct prediction folder names to avoid overwriting results.")

    cloud_map = tile_mean_map = None
    if cloud_stats or cloud_txt_path is not None:
        cloud_map = load_cloud_map(cloud_txt_path)
        tile_mean_map = build_tile_mean_cloud(cloud_map)

    output = Path(output_root)
    results = {}
    for directory in pred_dirs:
        method = Path(directory).resolve().name
        results[method] = evaluate_one(
            gt_dir, directory, output / method, lpips_net, workers, use_cpu,
            cloud_stats, cloud_map, tile_mean_map, cloud_bins,
            skip_lpips=skip_lpips, skip_fid=skip_fid, cloud_txt_path=cloud_txt_path,
        )

    with (output / "summary_all_methods.txt").open("w", encoding="utf-8") as handle:
        handle.write("method\tPSNR\tSSIM\tSAM\tLPIPS\tFID\n")
        for name, average in results.items():
            values = [f"{average[key]:.6f}" for key in ("psnr", "ssim", "sam", "lpips", "fid")]
            handle.write("\t".join([name, *values]) + "\n")
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_metric_args(parser)
    add_cloud_args(parser, NEW_BINS)
    folders = parser.add_mutually_exclusive_group(required=True)
    folders.add_argument("--pred-dir", help="Evaluate one folder.")
    folders.add_argument("--pred-root", help="Evaluate the method subfolders under this root.")
    folders.add_argument("--pred-dirs", nargs="+", help="Evaluate specific method folders.")
    parser.add_argument("--methods", nargs="+", help="Optional list of subfolders under --pred-root.")
    parser.add_argument("--output-dir", "--output-root", default="evaluation_results_multi")
    args = parse_cloud_args(parser, argv)
    if args.methods and not args.pred_root:
        parser.error("--methods requires --pred-root")
    return args


def main(argv=None):
    args = vars(parse_args(argv))
    pred_dir = args.pop("pred_dir")
    pred_root = args.pop("pred_root")
    pred_dirs = args.pop("pred_dirs")
    methods = args.pop("methods")
    output = args.pop("output_dir")
    if pred_dir:
        evaluate_one(pred_dir=pred_dir, output_dir=output, **args)
    else:
        evaluate_multi(pred_root=pred_root, pred_dirs=pred_dirs, output_root=output,
                       methods=methods, **args)


if __name__ == "__main__":
    main()
