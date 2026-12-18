"""training/data.py and scripts/check_layout.py on the tiny store: a loader batch in the shapes the MAE takes, and the
store check that pulls batches through it."""

import copy
from pathlib import Path

import pytest
import torch
import yaml

from check_layout import check_zarr

pytest.importorskip("eegdash.corpus_store", reason="EEGDash's store reader is not importable")
from training.data import MaskedWindows, build_loader, open_store  # noqa: E402

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/reve-base.yaml").read_text())
WINDOW = 2000


def cfg_for(path=None, **data):
    cfg = copy.deepcopy(CONFIG)
    cfg["data"].update(path=str(path), num_workers=0, pin_memory=False, **data)
    return cfg


def test_loader_batch_has_the_shapes_the_mae_takes(store):
    """One channel count per batch, data.tokens // C windows, 11 patches of 200 samples with 20 overlapping: x (B, C,
    2000), pos (B, C, 3), int64 hidden (B, 11 * int(0.55 C)) and visible tokens, together every token of each window."""
    cfg = cfg_for(store, tokens=40)
    loader = build_loader(MaskedWindows(open_store(cfg), cfg), cfg, seed=1)
    batches = list(loader)
    assert len(batches) == len(loader) > 0
    for x, pos, masked, unmasked in batches:
        b, c, t = x.shape
        assert (b, t) == (40 // c, WINDOW) and pos.shape == (b, c, 3)
        assert masked.dtype == unmasked.dtype == torch.int64 and masked.shape == (b, 11 * int(0.55 * c))
        assert torch.equal(torch.cat([masked, unmasked], 1).sort(1).values, torch.arange(11 * c).expand(b, -1))


def test_check_layout_passes_the_store_and_pulls_batches(store):
    """20 windows of 8 channels and 20 of 10: 4 + 5 batches of 40 channel-windows; the first three pulled."""
    info = check_zarr(store, n_batches=3, tokens=40)
    assert info["channel_groups"] == {8: 20, 10: 20} and info["samples"] == 40 and info["batches"] == 9
    assert len(info["batch_shapes"]) == 3 and all(s[0] * s[1] == 40 and s[2] == WINDOW for s in info["batch_shapes"])
