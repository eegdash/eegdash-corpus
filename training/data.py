"""The data side of REVE pretraining: EEGDash's Zarr store, REVE's block masks per window and channel-homogeneous
batches per process, as patches 8, 10, 11 and 12 of reve_eeg's loader (tag reve-eeg-route) give them. Derived from
elouayas/reve_eeg (MIT).

Differences from the patched reve_eeg route:
- a channel whose session SD is at most data.sd_floor reads 0 (reve_eeg: x / (SD + 1e-10) when an SD is 0, then clip).
- the hidden and visible token indices are the same sets from the same NumPy draws, in another order (the MAE gathers
  them, so only the order of float sums changes).
- the loader is per process (GroupedBatchSampler's rank and num_replicas, the batches Accelerate's BatchSamplerShard
  gave each rank): it is not passed to accelerator.prepare, which would shard it again; set_epoch is the loop's.
- patch 8's direct shard reads and threaded batch reads are gone: EEGDash's reader reads one window at a time through
  Zarr and has no __getitems__; on 16 V100 a step still takes 0.763 s (the patched route's: 0.78 s).
"""

import numpy as np
from braindecode.models.reve import reve_block_masks
from braindecode.samplers import GroupedBatchSampler
from eegdash.corpus_store import ZarrCorpusMetadata
from torch.utils.data import DataLoader, Dataset


def open_store(cfg):
    """The store's windows, normalised and clipped, without data.exclude's datasets (patch 8's REVE_EXCLUDE_DATASETS:
    an id no bucket carries is refused)."""
    d = cfg["data"]
    licences, datasets, exclude = (v.split(",") if isinstance(v, str) else v  # a bare id or the baseline's a,b
                                   for v in (d["licences"], d["datasets"], d["exclude"]))
    meta = ZarrCorpusMetadata(d["path"])
    held, exclude = {b["dataset"] for b in meta.buckets()}, set(exclude)
    if exclude - held:
        raise ValueError(f"data.exclude names {sorted(exclude - held)}, which no bucket of the store carries")
    keep = sorted(set(datasets or held) - exclude)
    return meta.dataset(licences=licences, datasets=keep, sd_floor=d["sd_floor"], clip=d["clip"])


class MaskedWindows(Dataset):
    """Item i: the window, its positions and REVE's block masks, drawn per item from NumPy's global generator as
    create_block_masks draws them (seeded by train.py in the main process, by PyTorch in each DataLoader worker)."""

    def __init__(self, dataset, cfg):
        m, enc = cfg["masking"], cfg["model"]["encoder"]
        self.dataset, self.n_chans = dataset, dataset.n_chans
        self.patch, self.step = enc["patch_size"], enc["patch_size"] - enc["patch_overlap"]
        self.masking = {k: m[k] for k in ("mask_ratio", "radius", "block_patches", "dropout_ratio", "dropout_radius")}

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        x, pos = self.dataset[i]
        n_patches = (x.shape[-1] - self.patch) // self.step + 1  # REVE's unfold: 11 patches of 2,000 samples
        masked, unmasked = reve_block_masks(pos, n_patches=n_patches, rng=np.random, **self.masking)
        np.random.shuffle(masked.numpy())  # create_block_masks' last two draws, so the next window's masks
        np.random.shuffle(unmasked.numpy())  # follow the patched route's stream
        return x, pos, masked, unmasked


def build_loader(dataset, cfg, *, seed, rank=0, world=1):
    """This process's batches: data.tokens // C windows of one channel count C >= data.min_chans, shuffled by
    f"{seed}-{epoch}" (loader.batch_sampler.set_epoch) identically on every rank, every world-th batch from rank on."""
    d = cfg["data"]
    sizes = {c: max(1, d["tokens"] // c) for c in np.unique(dataset.n_chans).tolist() if c >= d["min_chans"]}
    sampler = GroupedBatchSampler(dataset.n_chans.tolist(), sizes, seed=seed, num_replicas=world, rank=rank)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=d["num_workers"], pin_memory=d["pin_memory"],
                      prefetch_factor=d["prefetch_factor"] if d["num_workers"] else None)
