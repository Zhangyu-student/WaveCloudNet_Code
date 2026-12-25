"""Dataset splits and model configuration shared by the WaveCloudNet entry points."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from dataset import Landsat, MultipleDataset, S2PatchDataset, Sen2_MTC_New_Multi
from models.WaveCloudNet import WaveDH


# Zero-based positions of B2, B3, B4, B5, B6, B7, B8, B8A, B11 and B12.
S2_ASIAWEST_BANDS = (1, 2, 3, 4, 5, 6, 7, 8, 11, 12)
CHANNELS = {"old_multi": 3, "new_multi": 3, "s2asiawest": len(S2_ASIAWEST_BANDS), "landsat": 7}


def old_multi_splits(data_root):
    """Return the fixed train, validation and test subsets, in that order."""
    root = Path(data_root)
    if (root / "multipleImage").is_dir():
        root = root / "multipleImage"
    dataset = MultipleDataset(data_root=str(root), band=3)
    if len(dataset) != 3130:
        raise ValueError(f"Expected 3130 Old image groups under {root}, found {len(dataset)}")
    return random_split(dataset, (2504, 313, 313), generator=torch.Generator().manual_seed(2022))


def _check_asia_splits(root, train, valid):
    """Compare patch identifiers without reading any test images."""
    root = Path(root)
    train_ids = {s["id"] for s in train.samples}
    val_ids = {s["id"] for s in valid.samples} if valid is not None else set()
    duplicate = train_ids & val_ids
    if duplicate:
        raise ValueError(f"AsiaWest train/val patch overlap: {min(duplicate)}")
    test = root / "test"
    if test.is_dir():
        # IDs include the region and ROI, not just the patch number.
        for key in train_ids | val_ids:
            if (test / key).is_dir():
                raise ValueError(f"AsiaWest patch also appears in test/: {key}")


def create_dataloaders(config):
    """Return the training loader and an optional independent validation loader."""
    name, root = config["dataset_type"], config["data_root"]
    if name == "old_multi":
        train, valid, _ = old_multi_splits(root)
    elif name == "new_multi":
        split_dir = config.get("split_dir") or Sen2_MTC_New_Multi.DEFAULT_SPLIT_DIR
        train = Sen2_MTC_New_Multi(root, mode="train", split_dir=split_dir)
        valid = Sen2_MTC_New_Multi(root, mode="val", split_dir=split_dir)
        test_tiles = Sen2_MTC_New_Multi.read_tiles(split_dir, "test")
        tiles = [*train.tile_list, *valid.tile_list, *test_tiles]
        if len(tiles) != len(set(tiles)):
            raise ValueError("Sen2_MTC_New train.txt, val.txt and test.txt must be disjoint")
    elif name == "s2asiawest":
        options = dict(data_root=root, use_split_subdir=True, scale=10000.0,
                       band_indices=S2_ASIAWEST_BANDS)
        train = S2PatchDataset(mode="train", augment=True, **options)
        valid = (S2PatchDataset(mode="val", augment=False, **options)
                 if (Path(root) / "val").is_dir() else None)
        _check_asia_splits(root, train, valid)
    elif name == "landsat":
        # Experimental Python API only. No Landsat checkpoint or CLI preset is provided.
        train = Landsat(root, mode="train")
        valid = Landsat(root, mode="val") if (Path(root) / "val").is_dir() else None
    else:
        raise ValueError(f"Unknown dataset: {name}")

    if not len(train) or (valid is not None and not len(valid)):
        raise ValueError("Training and any provided validation split must contain samples.")
    workers = config.get("num_workers", 0)
    options = dict(batch_size=config["batch_size"], num_workers=workers,
                   pin_memory=torch.device(config["device"]).type == "cuda")
    return (
        DataLoader(train, shuffle=True, persistent_workers=workers > 0, **options),
        DataLoader(valid, shuffle=False, **options) if valid is not None else None,
    )


def create_model(config):
    """Load a plain WaveDH state_dict if requested. A mismatch must stop the run."""
    channels = CHANNELS[config["dataset_type"]]
    params = config.get("model_params", {})
    model = WaveDH(
        input_nc=channels,
        output_nc=channels,
        ngf=params.get("ngf", 32),
        n_lo_b=params.get("n_lo_b", 2),
        n_bottles=params.get("n_bottles", 3),
    )
    pretrained = config.get("pretrained_path")
    if pretrained is not None:
        state = torch.load(pretrained, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    return model.to(config["device"])
