"""Check a converted (or merged) Zarr store and pull training batches from it through training/'s loader.

The test that a store is what training/train.py reads: EEGDash's store checks (eegdash.corpus_merge.zarr_problems)
find nothing, then the store opens with configs/reve-base.yaml's data settings and gives finite, clipped batches of one
channel count each, with REVE's block masks. Exit code 0 = OK.

  python scripts/check_layout.py <dir>/eegdash-corpus-reve-v0.zarr [--n-batches 3]
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the training package
CONFIG = yaml.safe_load((ROOT / "configs" / "reve-base.yaml").read_text())


def check_zarr(store: Path, n_batches: int = 1, **data) -> dict:
    """The store's buckets pass EEGDash's merge checks and training/'s loader builds finite, clipped batches from it."""
    from eegdash.corpus_merge import zarr_problems

    from training.data import MaskedWindows, build_loader, open_store

    problems = zarr_problems(store)
    assert not problems, problems
    cfg = copy.deepcopy(CONFIG)
    cfg["data"].update(path=str(store), num_workers=0, pin_memory=False, **data)
    loader = build_loader(MaskedWindows(open_store(cfg), cfg), cfg, seed=1)
    window, clip, shapes = cfg["model"]["encoder"]["n_times"], cfg["data"]["clip"], []
    for k, (x, pos, masked, unmasked) in enumerate(loader):
        assert x.ndim == 3 and x.shape[2] == window and pos.shape[:2] == x.shape[:2] and pos.shape[2] == 3
        assert np.isfinite(x.numpy()).all() and x.abs().max() <= clip
        shapes.append(tuple(x.shape))
        if k + 1 >= n_batches:
            break
    assert shapes, "the store gives no full batch"
    counts = loader.dataset.dataset.n_chans
    return dict(channel_groups={c: int((counts == c).sum()) for c in np.unique(counts).tolist()}, samples=len(counts),
                batches=len(loader), batch_shapes=shapes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("store", help="a .zarr store")
    ap.add_argument("--n-batches", type=int, default=1)
    a = ap.parse_args()
    for k, v in check_zarr(Path(a.store), a.n_batches).items():
        print(f"{k:16s} {v}")
    print("ZARR OK")


if __name__ == "__main__":
    main()
