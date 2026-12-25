"""Evaluate Old RGB image pairs, optionally grouped by cloud fraction."""
import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.cloud import (
    OLD_BINS, add_cloud_args, assign_cloud_bin, build_cloud_labels, extract_region_id,
    load_cloud_map, parse_cloud_args,
)
from evaluation.eval import (
    ImagePairDataset, add_metric_args, calculate_lpips, calculate_sam_rgb, evaluate as evaluate_rgb,
)


def evaluate(gt_dir, pred_dir, output_dir="evaluation_results", lpips_net="alex",
             workers=4, use_cpu=False, cloud_stats=False, cloud_txt_path=None, cloud_bins=None,
             *, skip_lpips=False, skip_fid=False):
    cloud_value = None
    if cloud_stats or cloud_txt_path is not None:
        cloud = load_cloud_map(cloud_txt_path)

        def cloud_value(name):
            return cloud.get(name.upper(), cloud.get(extract_region_id(name)))

    return evaluate_rgb(
        gt_dir, pred_dir, output_dir, lpips_net, workers, use_cpu,
        skip_lpips=skip_lpips, skip_fid=skip_fid, cloud_value=cloud_value,
        cloud_bins=OLD_BINS if cloud_bins is None else cloud_bins, cloud_txt_path=cloud_txt_path,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_metric_args(parser)
    add_cloud_args(parser, OLD_BINS)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--output-dir", default="evaluation_results")
    return parse_cloud_args(parser, argv)


if __name__ == "__main__":
    evaluate(**vars(parse_args()))
