"""Seeded initialization, spatial training split and masked BCE–Dice loss."""
import csv
import numpy as np
import torch
from torch.nn import functional as F
from .fusion_unet import FusionUNet
from .optical_mask import optical_mask
from ..paths import DATA

SEED = 20261126
MODES = ("concat", "fixed", "gated")
LEVELS = (0.0, 0.2, 0.4, 0.6)
WIDTH, EPOCHS, BATCH = 16, 12, 8
def paired_models(device):
    torch.manual_seed(SEED)
    initial = FusionUNet("gated", WIDTH).state_dict()
    models = {}
    for mode in MODES:
        net = FusionUNet(mode, WIDTH)
        # Concat and gated also receive identical projection initialization.
        net.load_state_dict({k: initial[k] for k in net.state_dict()})
        models[mode] = net.to(device, memory_format=torch.channels_last)
    return models


def read_tiles(cache):
    with (DATA / "benchmark/spatial_split.csv").open(encoding="utf-8-sig") as stream:
        ids = sorted(int(r["id"]) for r in csv.DictReader(stream) if r["role"] == "train")
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Empty or nonunique training IDs")
    tiles = []
    for tile in ids:
        with np.load(cache / f"{tile}.npz", allow_pickle=False) as z:
            sample = {k: z[k] for k in ("sar", "rgb", "sar_valid", "optical_valid", "support", "label")}
        if not np.isin(sample["label"][sample["support"]], [0, 1]).all():
            raise ValueError(f"Invalid training target {tile}")
        tiles.append(sample)
    return ids, tiles


def loss_function(logit, target, support):
    bce = (F.binary_cross_entropy_with_logits(logit, target, reduction="none") * support).sum() / support.sum().clamp_min(1)
    prob = logit.sigmoid() * support
    target = target * support
    dice = 1 - (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)
    return bce + dice
