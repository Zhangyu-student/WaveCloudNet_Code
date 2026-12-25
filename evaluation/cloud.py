"""Cloud-cover bins shared by the Old (fractions) and New (percentages) tools."""
import math
import re
from collections import defaultdict

OLD_BINS = [0.0, 0.3, 0.6, 1.0]
NEW_BINS = [0.0, 20.0, 40.0, 60.0, float("inf")]
OLD_REGION_RE = re.compile(r"(\d{2}[A-Z]{3}_\d+)", re.IGNORECASE)
NEW_TILE_RE = re.compile(r"^(T\d{2}[A-Z]{3}_R\d{3})_\d+$", re.IGNORECASE)


def extract_region_id(name):
    match = OLD_REGION_RE.search(name)
    return match.group(1).upper() if match else None


def extract_tile_id(name):
    match = NEW_TILE_RE.match(name.strip())
    return match.group(1).upper() if match else None


def load_cloud_map(txt_path):
    """Read whitespace-separated identifier and cloud cover, ignoring extra columns."""
    if not txt_path:
        raise ValueError("Cloud statistics require a cloud cover file.")
    cloud = {}
    with open(txt_path, encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, start=1):
            parts = line.partition("#")[0].split()
            if not parts:
                continue
            if len(parts) < 2:
                raise ValueError(f"{txt_path}:{number}: expected an ID and cloud cover")
            key = parts[0].upper()
            try:
                value = float(parts[1])
            except ValueError:
                # A header is allowed before the first observation.
                if not cloud and ("cloud" in parts[1].lower() or "area" in parts[1].lower()):
                    continue
                raise ValueError(f"{txt_path}:{number}: invalid cloud cover {parts[1]!r}") from None
            if not math.isfinite(value):
                raise ValueError(f"{txt_path}:{number}: non-finite cloud cover")
            if key in cloud and cloud[key] != value:
                raise ValueError(f"{txt_path}:{number}: conflicting cloud cover for {key}")
            cloud[key] = value
    if not cloud:
        raise ValueError(f"No cloud observations in {txt_path}")
    return cloud


def build_tile_mean_cloud(cloud_map):
    by_tile = defaultdict(list)
    direct = {}
    for key, value in cloud_map.items():
        tile = extract_tile_id(key)
        if tile:
            by_tile[tile].append(float(value))
        elif re.fullmatch(r"T\d{2}[A-Z]{3}_R\d{3}", key.upper()):
            direct[key.upper()] = float(value)
    means = {tile: sum(group) / len(group) for tile, group in by_tile.items()}
    return {**means, **direct}


def get_cloud_value_for_filename(filename_no_ext, cloud_map, tile_mean_map):
    """Prefer an exact patch, then its tile, then the mean of available patches."""
    key = filename_no_ext.strip().upper()
    if key in cloud_map:
        return cloud_map[key]
    tile = extract_tile_id(key)
    if tile:
        return cloud_map.get(tile, tile_mean_map.get(tile))
    return cloud_map.get(extract_region_id(key))


def build_cloud_labels(bins):
    if len(bins) < 2 or not all(a < b for a, b in zip(bins, bins[1:])):
        raise ValueError("Cloud bins must contain at least two strictly increasing edges.")
    return [f"{left:g}+" if math.isinf(right) else f"{left:g}-{right:g}"
            for left, right in zip(bins, bins[1:])]


def assign_cloud_bin(val, bins, labels):
    """Left-closed intervals, including the right edge in the final interval."""
    for i, label in enumerate(labels):
        if bins[i] <= val < bins[i + 1] or (i == len(labels) - 1 and val == bins[-1]):
            return label
    return None


def write_cloud_summary(path, rows, cloud_value, bins, mean_scores):
    labels = build_cloud_labels(bins)
    grouped = {label: [] for label in labels}
    missing = []
    for row in rows:
        value = cloud_value(row["filename"])
        label = assign_cloud_bin(value, bins, labels) if value is not None else None
        if label is None:
            missing.append(row["filename"])
        else:
            grouped[label].append(row)

    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"Cloud bins: {bins}\n\n")
        for label, group in grouped.items():
            handle.write(f"[{label}] n={len(group)}\n")
            if group:
                for metric, value in mean_scores(group).items():
                    handle.write(f"  {metric.upper()}: {value:.6f}\n")
        handle.write(f"Missing or outside the configured bins: {len(missing)}\n")
        for name in missing:
            handle.write(f"  {name}\n")
    if missing:
        print(f"Cloud cover missing or outside the configured bins for {len(missing)} pairs.")


def add_cloud_args(parser, bins):
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cloud-txt", "--cloud-txt-path", dest="cloud_txt_path",
                        help="Whitespace-separated ID and cloud cover. Enables the cloud report.")
    parser.add_argument("--cloud-stats", action="store_true", help="Require a cloud cover file.")
    parser.add_argument("--cloud-bins", type=float, nargs="+", metavar="EDGE",
                        help=f"Cloud cover edges. Defaults to {bins}.")


def parse_cloud_args(parser, argv):
    args = parser.parse_args(argv)
    if (args.cloud_stats or args.cloud_bins) and not args.cloud_txt_path:
        parser.error("--cloud-txt is required for cloud statistics")
    args.cloud_stats = args.cloud_txt_path is not None
    if args.cloud_bins:
        try:
            build_cloud_labels(args.cloud_bins)
        except ValueError as exc:
            parser.error(str(exc))
    return args
