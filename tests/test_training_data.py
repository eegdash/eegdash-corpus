"""training/data.py against the patched reve_eeg loader (patches 8, 10, 11, 12): E1 the block masks, E2 the per-rank
batches, E3 the store's items and exclusions; and a loader batch in the shapes the MAE takes."""

import copy
import itertools
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
import yaml

from check_layout import WINDOW, zarr_dataset
from test_patches import _dropout_draws
from test_zarr_loader import BUCKETS, dl, sessions_of, write_zarr  # noqa: F401 (dl: fixture)

pytest.importorskip("eegdash.corpus_store", reason="EEGDash's store reader is not importable")
from training.data import MaskedWindows, build_loader, open_store  # noqa: E402

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/reve-base.yaml").read_text())
TEN_TWENTY = "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2".split()
EGI = [f"E{i}" for i in range(1, 129)] + ["Cz"]


def cfg_for(path=None, **data):
    cfg = copy.deepcopy(CONFIG)
    cfg["data"].update(path=str(path), num_workers=0, pin_memory=False, **data)
    return cfg


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """test_zarr_loader's store with the root attributes EEGDash's merge writes (buckets, licences, n_samples)."""
    import zarr

    path = write_zarr(tmp_path_factory.mktemp("store") / "eegdash-corpus-reve-v0.zarr", sessions_of(BUCKETS))
    root = zarr.open_group(path, mode="r+")
    rows = [dict(bucket=int(b), dataset=g.attrs["dataset"], n_samples=g["data"].shape[0], n_chans=g["data"].shape[2])
            for b, g in sorted(root.groups(), key=lambda kv: int(kv[0]))]
    root.attrs.update(buckets=rows, licences={"dsA": "CC0-1.0", "dsB": "CC-BY-4.0"},
                      n_samples=sum(r["n_samples"] for r in rows))
    return path


class Windows(list):
    """A reader of the given (x, pos) items."""
    n_chans = None


def keys_of(ds, store):
    """Patch 8's key of each of the reader's windows (bucket, session, row)."""
    import zarr

    root = zarr.open_group(store, mode="r")
    return [f"{b}_-_{s}_-_{r}" for b in ds.buckets for r, s in enumerate(root[b]["session"][:].tolist())]


@pytest.mark.parametrize("names", [TEN_TWENTY, EGI])
def test_e1_masks_equal_the_patched_create_block_masks(dl, reve_src, names):
    """E1: for the same NumPy seed, MaskedWindows draws the hidden and visible tokens of create_block_masks (patches 11
    and 12) and leaves NumPy's global generator where it leaves it: 3 seeds x 100 consecutive draws, 19 and 129 channels."""
    bank = json.loads((reve_src.parent / "hf/reve-positions/positions.json").read_text())
    pos = torch.tensor([bank[n] for n in names], dtype=torch.float32)
    seeds, draws = range(3), 100
    ref = _dropout_draws(Path(dl.__file__).read_text(), pos.numpy(), draws, seeds)
    ref_state = np.random.get_state()[1].copy()
    windows = MaskedWindows(Windows([(torch.zeros(len(names), WINDOW), pos)]), CONFIG)
    ours = []
    for s in seeds:
        np.random.seed(s)
        ours += [windows[0][2:] for _ in range(draws)]
    assert np.array_equal(np.random.get_state()[1], ref_state)
    for (m, u, _, _), (m2, u2) in zip(ref, ours, strict=True):
        assert np.array_equal(np.sort(m), np.sort(m2.numpy())) and np.array_equal(np.sort(u), np.sort(u2.numpy()))


def test_e2_per_rank_batches_equal_the_patched_sampler_behind_accelerate(dl):
    """E2: build_loader's batches for each rank are those the patched GroupedSampler gives it behind Accelerate's
    BatchSamplerShard (even_batches=False, as ddp_setup.py prepares it): 5,000 19-channel, 3,000 64-channel and
    50 4-channel windows in bucket order, seeds 0 and 42, epochs 0 and 1, world sizes 1, 3 and 16."""
    from accelerate.data_loader import BatchSamplerShard

    counts = [19] * 5000 + [64] * 3000 + [4] * 50
    groups = {c: [f"{c}_-_0_-_{i}" for i in range(counts.count(c))] for c in (19, 64, 4)}
    index = {k: i for i, k in enumerate(k for keys in groups.values() for k in keys)}
    fake = NS(n_chans=np.array(counts, dtype=np.int16))
    for seed, epoch, world in itertools.product((0, 42), (0, 1), (1, 3, 16)):
        ref = dl.GroupedSampler(NS(groups=groups, segments=list(index)), 300, True, world, seed=seed)
        ref.set_epoch(epoch)
        for rank in range(world):
            ours = build_loader(fake, cfg_for(), seed=seed, rank=rank, world=world).batch_sampler
            ours.set_epoch(epoch)
            shard = BatchSamplerShard(ref, num_processes=world, process_index=rank, even_batches=False)
            assert [[index[k] for k in b] for b in shard] == list(ours), (seed, epoch, world, rank)


def test_e3_store_items_and_exclusions_equal_patch_8(dl, store):
    """E3: every window open_store reads equals patch 8's unmasked item (torch.equal on signal and positions), grouped by
    channel count in the same order, with data.exclude leaving out what REVE_EXCLUDE_DATASETS leaves out (licences
    likewise) and refusing an id no bucket carries; MaskedWindows over it gives patch 8's masked items, window after
    window from one NumPy seed."""
    import zarr

    root, ref = zarr.open_group(store, mode="r"), zarr_dataset(store, dl, no_masking=True)
    for exclude in ([], ["dsA"], ["dsB"]):
        ds = open_store(cfg_for(store, exclude=exclude))
        keys = keys_of(ds, store)
        groups, _ = dl.zarr_group_segments(root, WINDOW, exclude)
        assert {c: [keys[i] for i in np.flatnonzero(ds.n_chans == c)] for c in np.unique(ds.n_chans).tolist()} == groups
        for i, k in enumerate(keys):
            (x, p), (x_ref, p_ref) = ds[i], ref[k]
            assert torch.equal(x, x_ref) and torch.equal(p, p_ref), k
    assert keys_of(open_store(cfg_for(store, licences=["CC0-1.0"])), store) == keys_of(open_store(cfg_for(store, exclude=["dsB"])), store)
    with pytest.raises(ValueError, match="no bucket of the store carries"):
        open_store(cfg_for(store, exclude=["dsZ"]))

    windows, masked_ref = MaskedWindows(open_store(cfg_for(store)), CONFIG), zarr_dataset(store, dl)
    keys = keys_of(windows.dataset, store)
    np.random.seed(7)
    want = [masked_ref[k] for k in keys]
    np.random.seed(7)
    for i, (x, p, m, u) in enumerate(want):
        x2, p2, m2, u2 = windows[i]
        assert torch.equal(x, x2) and torch.equal(p, p2), keys[i]
        assert torch.equal(m.sort().values, m2.sort().values) and torch.equal(u.sort().values, u2.sort().values), keys[i]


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


def test_worker_masks_follow_the_torch_seed_as_the_patched_loader_does(dl, store):
    """With 2 workers, the same batches and the same torch seed before iter(), MaskedWindows' masks are patch 8's: each
    worker's NumPy seed comes from one draw of the main process's torch generator (base_seed), as in the patched route."""
    from torch.utils.data import DataLoader

    cfg = cfg_for(store, tokens=40)
    ours = build_loader(MaskedWindows(open_store(cfg), cfg), cfg, seed=1)
    ours = DataLoader(ours.dataset, batch_sampler=ours.batch_sampler, num_workers=2, multiprocessing_context="fork")
    keys = keys_of(ours.dataset.dataset, store)
    ref = DataLoader(zarr_dataset(store, dl), batch_sampler=[[keys[i] for i in b] for b in ours.batch_sampler],
                     num_workers=2, multiprocessing_context="fork")
    hidden = lambda loader: [m.sort(1).values for _, _, m, _ in loader]  # noqa: E731
    torch.manual_seed(5)
    a = hidden(ours)
    torch.manual_seed(5)
    b = hidden(ref)
    assert len(a) == len(b) > 1 and all(torch.equal(m, m2) for m, m2 in zip(a, b))
    torch.manual_seed(6)
    assert not all(torch.equal(m, m2) for m, m2 in zip(hidden(ours), b))
