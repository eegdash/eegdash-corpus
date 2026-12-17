# Hand edits to reve_eeg (commit 06a7059)

What each of our edits to REVE's training code does and why. `bash patches/apply_patches.sh <reve_eeg checkout>` applies 1 and 3 to 12; it is idempotent and fails loudly if the anchor lines are not found. A patch changed after the clusters' checkouts carry it gets an upgrade step whose old text is the patch's previous lines (6, 9, 10), so the script runs alike on a pristine and on an already-patched checkout. Patch 2 is documented only and **not applied** for the from-scratch run. None touches the model, the loss or the optimiser; patch 11 corrects the token order of the block masks, patch 12 how their channels are cut and the channel dropout.

## Contents

- [1. Single-session guard — `src/utils/data_loading.py::compute_group_segments`](#1-single-session-guard--srcutilsdata_loadingpycompute_group_segments)
- [3. Per-epoch loss CSV — `src/train.py`](#3-per-epoch-loss-csv--srctrainpy)
- [4. Multi-GPU — `src/train.py`](#4-multi-gpu--srctrainpy)
- [5. Weights & Biases online — `src/utils/ddp_setup.py`](#5-weights--biases-online--srcutilsddp_setuppy)
- [6. W&B every 100 iterations — `src/train.py`](#6-wb-every-100-iterations--srctrainpy)
- [7. Encoder snapshots every N epochs — `src/train.py`](#7-encoder-snapshots-every-n-epochs--srctrainpy)
- [8. Train from the published Zarr corpus — `src/utils/data_loading.py`](#8-train-from-the-published-zarr-corpus--srcutilsdata_loadingpy)
- [9. Resume at the next epoch — `src/train.py`](#9-resume-at-the-next-epoch--srctrainpy)
- [10. Seeding: reproducible weights, one pass per epoch across ranks (2026-10-28)](#10-seeding-reproducible-weights-one-pass-per-epoch-across-ranks-2026-10-28)
- [11. Block masks in the model's token order (2026-11-30)](#11-block-masks-in-the-models-token-order-2026-11-30)
- [12. Block masks cut at random, channel dropout over the whole window (2026-12-01)](#12-block-masks-cut-at-random-channel-dropout-over-the-whole-window-2026-12-01)
- [2. Optional, NOT applied: continue pretraining from `brain-bzh/reve-base`](#2-optional-not-applied-continue-pretraining-from-brain-bzhreve-base)
- [Not patched, worked around at launch](#not-patched-worked-around-at-launch)

## 1. Single-session guard — `src/utils/data_loading.py::compute_group_segments`

`if index_data[-1]["flag_reduce"] != index_data[-2]["flag_reduce"]` crashes when a big recording holds one session. Guarded with `len(index_data) > 1`. Lets the converter keep channel sets that occur once in a dataset (e.g. ds003004 has 27 unique montages) instead of discarding them.

## 3. Per-epoch loss CSV — `src/train.py`

After `save_state(...)` at the end of each epoch, the main process appends `epoch, loss_ema, iterations, seconds` to `loss.csv` in the run directory (Hydra `chdir`s there, next to `encoder.pth`). A curve that can be plotted at any point, independent of Weights & Biases (`scripts/plot_loss.py`).

## 4. Multi-GPU — `src/train.py`

`mae = ensure_type(accelerator.prepare(mae), MAE)` raises `TypeError` on more than one GPU, because Accelerate returns a `DistributedDataParallel` wrapper (Expanse job 54353570, 4 V100). The check is dropped; the rest of the loop already goes through `accelerator.unwrap_model(mae)`. Without this, `train.py` at 06a7059 only runs on a single GPU.

## 5. Weights & Biases online — `src/utils/ddp_setup.py`

Two lines. (a) `if "lustre" in args.data.path or args.wandb.offline` forced offline mode for any Lustre path — their cluster's compute nodes had no network; Expanse's do — now only `wandb.offline` decides. (b) the tracker was initialised with `entity="online"` (a literal) when not offline; now always `args.wandb.entity`. Result: the loss curve streams live to wandb.ai during training; `wandb sync` is only needed if a run is launched with `WANDB_OFFLINE=1`.

## 6. W&B every 100 iterations — `src/train.py`

REVE logs `loss`, `loss_ema`, `epoch`, `it` to Weights & Biases on **every** iteration (rank 0's batch) — ~106k noisy points over a 20-epoch run. Now every 100th iteration (~53 points per epoch on the full corpus), with `epoch` as a fraction (`epoch + it / iterations_per_epoch`, so the x-axis reads in epochs) and the current learning rate. Vocabulary: an iteration is one optimizer step = one batch per GPU (`accumulate_grad_batches: 1`); the log's `it. N/M` counts per GPU, `Train batches` is the total over GPUs. Per-epoch values stay in `loss.csv` (patch 3).

## 7. Encoder snapshots every N epochs — `src/train.py`

After the `loss.csv` row (main process only), every `REVE_ENCODER_EVERY` epochs (default 5; `train.sh` exports it) the encoder's state dict is saved as `encoder_epoch_<k>.pth` in the run directory (`checkpoints/<RUN>/run/`), skipping the final epoch which REVE already writes as `encoder.pth`. ~280 MB each for Base. Purpose: export an intermediate snapshot (`evaluation/export_encoder.py`) and probe or benchmark it while training continues — pretraining has no validation loss (`train_no_val`), so a downstream probe is the only "is it learning something useful" signal. Not written into the epoch state dirs because REVE's rotation (`max_states: 5`) deletes those.

## 8. Train from the published Zarr corpus — `src/utils/data_loading.py`

A `data.path` ending in `.zarr` (e.g. `/data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr`) is read from the Zarr store written by EEGDash's converter (`python -m eegdash.corpus convert`, then `merge`); any other path takes REVE's own memmap code, unchanged (that layout is retired; the first runs used it).

**The edit.** (a) One line at the top of `get_train_val_loaders` dispatches on the path; (b) the contents of `patches/zarr_loader.py` are appended to the module (re-running with a newer `zarr_loader.py` replaces the block, never duplicates it). `ZarrEEGDataset` subclasses `EEGDataset` and overrides only the file handling: stats and positions are held in memory, and a bucket's memmap is replaced by an object whose `[i : i + 2000]` returns sample row `i`. Keys keep REVE's `bucket_-_session_-_offset` form, with the offset being the sample's row, so normalisation, clipping, masking and `GroupedSampler` run unchanged. `data.subset=all` only; there is no validation split. Tests (`tests/test_zarr_loader.py`): the same sessions written both ways give the same groups and bit-identical items, `get_train_val_loaders` yields the same number of samples and batches.

**Reading.** Zarr's own per-sample read (re-open the shard file, re-read its index, read the chunk: three round trips) starved the GPUs on Lustre (measured 2026-09-25 on the full `reve-public-nc` store): 3.61 s per step with 8 workers per GPU, 1.29 s with 36 (GPU utilisation ≈ 50 %), because 72 % of the samples come in 240-sample I-CARE batches. The block therefore reads shards directly: `_ShardReader` keeps each worker's shard files open and their indexes in memory, so a sample is one `pread` (missing shards and empty chunks read as zeros, the fill value, as in Zarr; an unfamiliar array layout falls back to Zarr), and `ZarrEEGDataset.__getitems__` reads a whole batch's samples in parallel threads before REVE's own `__getitem__` normalises and masks each one, so batches are identical. Measured on the real store (login node): one I-CARE batch 50 s through Zarr, 25–37 s direct, 5–9 s direct with 16 threads, samples identical. Knobs: `REVE_ZARR_DIRECT=0` returns to Zarr's reads; `REVE_ZARR_READ_THREADS` (default 8) threads per DataLoader worker.

**Open files and robustness.** The reader keeps one descriptor budget per process shared by every bucket, `REVE_ZARR_MAX_OPEN` (default 1,024), and at most `REVE_ZARR_MAX_INDEX` shard indexes (default 16,384); the process-wide table is reset under a lock, once per process; `os.pread` may return fewer bytes than asked, so the reader reads until a chunk (or index) is whole and retries a failed chunk once from a fresh descriptor and index before raising with the file and row. Each rule answers a fault of `base-run3`: the kernel file table filled by per-bucket caps (2026-09-27, job 54458868, runbook EXP 14c), a descriptor closed by another thread of a freshly forked worker (2026-09-30, job 54491935, EXP 14e), a truncated read in epoch 9 (2026-10-02, job 54576735).

**Leaving datasets out (2026-10-28).** `REVE_EXCLUDE_DATASETS=nm000289,ds004395` drops those datasets' buckets (by each bucket's `dataset` attribute) from the sample list before the sampler sees it; an id that no bucket carries raises, and rank 0 prints how many samples were left out. `train.sh` sets it from `EXCLUDE_DATASETS`. Written for composition ablations on `eegdash-corpus-v1` (not run); used by `reve-base-v0-run2` to read v0 from the v1 store.

## 9. Resume at the next epoch — `src/train.py`

`train.py` reloads the saved state (`checkpointing.load_last_state`) and then loops `range(trainer.epochs)` from 0
again, so a resumed run trains `epochs` more epochs and reuses the epoch numbers of the first part: its snapshots
`encoder_epoch_4/8.pth`, its `states/epoch_<k>` folders and its `loss.csv` rows would be overwritten (seen 2026-10-02
in a resume test on DeltaAI, job 3292081, before any real resume had run). The loop now starts one past the highest
`states/epoch_<k>`: 7 for `base-run3` (epoch_6 saved), 11 for `base-run4` (epoch_10). `REVE_START_EPOCH` overrides it,
for a copied state that holds only `last`. The learning rate is a cycle per epoch (`CyclicTrapezoidLR`: warm-up,
plateau, cool-down within each epoch), so the epoch number changes only how many epochs run and how they are named,
not the schedule.

**Upgrade (2026-12-01)**, two faults found in an audit of REVE's code. (a) `save_state` writes `states/epoch_<k>` before
`last` (`src/utils/ddp_setup.py:83-88`), so a job cut while `epoch_<k>` was being saved left that folder with `last` at
k − 1, and the resume started at k + 1: epoch k was skipped. The next epoch now follows the last row of `loss.csv`
(patch 3), which is written right after `save_state` returns, i.e. once `last` is complete; no `loss.csv` means epoch 0,
and `REVE_START_EPOCH` still overrides. A cut between `last` and the row repeats epoch k; nothing is skipped. Every run
since patch 3 has its `loss.csv`, so runs started before the upgrade resume correctly. (b) `load_state` restores the
whole scheduler state, its cycle length (`steps_per_cycle`, the steps per GPU per epoch) and peak included, so a resume
with another GPU count, corpus or LR kept the first launch's schedule silently; the resume now stops with a
`ValueError` naming both. Tests (`test_patches.py`, no GPU): a cut during `epoch_7`'s save resumes at 7 (8 before), no
`loss.csv` starts at 0 or at `REVE_START_EPOCH`; REVE's `CyclicTrapezoidLR` saved at 7,174 steps per epoch is refused by a
launch of 14,348 steps or a peak of 1e-3.

## 10. Seeding: reproducible weights, one pass per epoch across ranks (2026-10-28)

REVE's `train.py` never applied its config's `seed: 42`: the weights, the masks and the batch order came from unseeded generators, so no run could be repeated, and `base-run4` and `small-run1` are each one unrepeatable draw. The batch order had a second problem. `GroupedSampler` shuffles with Python's global `random`, which Accelerate does not synchronise across processes (its `rng_types` covers torch generators only), so on 16 GPUs each rank shuffled its own permutation and `BatchSamplerShard` kept every 16th batch of it: an "epoch" covered about 64 % of the batches (1 − (15/16)^16) with repeats, and the corpus was sampled evenly only in expectation over the 17 epochs. Confirmed on 2026-10-28 by running the sampler in two processes (different orders) and reading `accelerate.data_loader` (`rng_types` defaults to `["generator"]`). Every run before this patch trained that way, REVE's own release presumably too.

The patch, six anchors:

| anchor | what |
|---|---|
| (a–c) | `GroupedSampler(seed=None)` owns a `random.Random(f"{seed}-{epoch}")` (`seed + epoch` until the upgrade below), shuffles copies of the group lists (so epoch *k* depends on the seed and *k* alone, not on earlier in-place shuffles) and gains `set_epoch`; unseeded it behaves as before |
| (d) | `_build_loader` passes `args.seed` for training (the Zarr loader in `zarr_loader.py` does the same) |
| (e) | `train.py` seeds Python, NumPy and torch with `seed * 1000 + rank` (`seed + rank` until the upgrade below) right after the accelerator exists: masking and dropout differ per rank, and DDP broadcasts rank 0's initialisation, so the weights follow `seed` alone |
| (f) | the loop calls `set_epoch(epoch)` before each epoch, through Accelerate's shard wrapper on more than one GPU, so a resumed run (patch 9) shuffles exactly as the uninterrupted one would |

`train.sh` requires `SEED` (Hydra `seed=`), and `pretrain.sh` defaults it to 1. Tests (`test_zarr_loader.py`, `test_patches.py`): two seeded samplers agree and change with the epoch, the groups are not mutated, Accelerate's shards on two ranks are disjoint and cover every batch, both loaders pass the seed, rank *r* seeds torch with `seed * 1000 + r`. **For the paper:** the camera-ready's runs on v0 (`reve-base-v0-run2`, `-run3`) are the first where an epoch is one pass over the corpus; the submitted `base-run4` was not, and the text says so.

**Upgrade (2026-12-01).** `seed + epoch` and `seed + rank` made `SEED=s + 1` replay `SEED=s`'s batch order one epoch later, and
its rank *r* draw the random streams of `SEED=s`'s rank *r* + 1: the loss curves of `reve-base-v0-run2` (seed 2) and `-run3` (seed 3) correlate 0.994
at a one-epoch shift, so the camera-ready's two seeds share 16 of their 17 epochs' batch orders. The sampler now seeds
with the string `f"{seed}-{epoch}"` (`random` turns a string seed into an integer through SHA-512, the same in every
process, unlike `hash()`) and train.py with `seed * 1000 + rank`; train.py prints `seed <n> (torch: seed * 1000 + rank)`. Tests: four (seed, rank)
pairs give four random streams, and the same (seed, rank) repeats exactly.

## 11. Block masks in the model's token order (2026-11-30)

REVE hides 55 % of the channel × patch tokens in blocks: the electrodes within 3 cm of a drawn one (`spatial_masking`), hidden over 3 consecutive patches, so a hidden token cannot be rebuilt from a visible neighbour in space or time. `create_block_masks` numbered the token of patch `t`, channel `c` as `t · C + c`; the MAE lays tokens out as `b (c h) e` (`src/models/mae.py:63`, positions `src/models/encoder.py:209-216`) and reads index `k` as channel `k // h`, patch `k % h`. So the blocks were hidden scrambled across channels and time (19 channels: the builder's patch 0, indices 0 to 18, landed on Fp1 patches 0 to 10 and Fp2 patches 0 to 7). The model stayed self-consistent and the ratio right (110 of 209 tokens), so nothing failed. Every run before this patch trained that way, and so does any run of the public code; the five runs of the comparison are retrained with it (decided 2026-11-30).

**The edit**, two lines of the builder: `c · h + t` (`num_patches * mask + flat_indices`). The fix sits where the indices are made, because every consumer already reads them through the one `(c h)` layout: in `MAE.forward` the same `b_m`, `b_u` pick the encoder's visible tokens, the decoder positions of the visible and hidden tokens, the reconstruction targets, and the targets and positions of the 0.1-weighted pooled loss (`token_avg`, whose attention pools every encoder output and so depends on no order). The other masks, the model's own (`b_m=None`) and the dataset's non-block case, are random permutations of all `C · h` tokens and depend on no order. The draws are untouched: the same spatial masks, the same channel dropout (10 %, radius 4 cm, one draw added to every block; REVE left it out of the 2 trailing single patches, which patch 12 corrects), the same shuffles, each index renumbered.

**Test** (`tests/test_patches.py`): REVE's settings on the 19 standard 10-20 electrodes, NumPy seeds 0 to 4: patched, patches 3b to 3b + 2 hide the same 10 channels for each of the 3 blocks (every hidden run in patches 0 to 8 is 3 long), 110 of 209 tokens hidden, the rest visible, and the indices equal the unpatched ones renumbered (compared without patch 12, which changes the draws); unpatched, no seed gives those blocks.

## 12. Block masks cut at random, channel dropout over the whole window (2026-12-01)

Two faults in how `create_block_masks` picks the hidden channels, found in an audit of REVE's code (2026-11-30). Both
change what is learnt and neither fails; every run before this patch trained with them.

- **The quota was cut by channel index.** `spatial_masking` hides whole 3 cm neighbourhoods until the quota is reached,
  so it overshoots, and returns the channels sorted; the builder kept the first `int(0.55 · C)` of them, and the dropout
  draw the first `int(0.1 · C)` of its 4 cm neighbourhood. The highest-numbered channels were the ones left out of the
  overshoot, so they were rarely hidden: on 129-channel EGI (E1–E128 and Cz at REVE's positions) Cz, the last, was
  hidden in 0.19 of its tokens against 0.63 with a random cut; 80.6 % of v0's samples have 125–129 channels. A dropout
  channel could be cut from a block the same way.
- **Channel dropout skipped the trailing patches.** The 2 single patches after the 3 blocks (patches 9 and 10 of 11)
  were drawn without the dropout channels, so a dropped channel was visible in patch 9 or 10 in 67–71 % of draws; the
  paper (§2.1) drops the channel's whole series.

**The edit**, in `create_block_masks`: a local `_cut(masked, keep)` keeps the dropout channels and fills the quota from
the other drawn channels in random order; the dropout draw takes a random `int(0.1 · C)` of its neighbourhood; the
trailing patches are drawn with the dropout channels, as the blocks are. The ratio (`int(0.55 · C)` channels per patch),
the radii, the 3-patch blocks, the shuffles and patch 11's numbering are unchanged; the draws differ.

**Test** (`test_patches.py`): EGI 129 at REVE's positions, NumPy seeds 0 to 4, 200 draws each: patched, every draw
hides its 12 dropout channels in all 11 patches and 770 of 1,419 tokens, and Cz is hidden in 0.55–0.7 of its tokens
(0.63); without patch 12, no draw hides all its dropout channels throughout, and Cz is under 0.25 (0.19). On the 19
standard electrodes patch 11's blocks (3 patches, 10 channels) and its 110 hidden tokens hold with patch 12 too.

## 2. Optional, NOT applied: continue pretraining from `brain-bzh/reve-base`

In `src/train.py`, after `mae = MAE(args)` and before `accelerator.prepare(...)`:
```python
    pretrained_id = getattr(args.init, "pretrained_id", None)
    if pretrained_id:
        from models.encoder import REVE as LocalREVE
        enc, _ = LocalREVE.from_pretrained(pretrained_id)
        missing, unexpected = mae.encoder.load_state_dict(enc.state_dict(), strict=False)
        accelerator.print(f"init from {pretrained_id}: missing={len(missing)} unexpected={len(unexpected)}")
```
plus `pretrained_id: null` in `src/configs/init/mae.yaml`; launch with `init.pretrained_id=brain-bzh/reve-base optimizer.lr=1e-4`. Needs HF access on the node that builds the model (or a populated `HF_HOME`).

## Not patched, worked around at launch

- `trainer.n_gpus: ${gpu_count:}` is 0 on a machine without CUDA and is used as a divisor → pass `trainer.n_gpus=1` for CPU/MPS smoke tests.
- `hydra.job.chdir: true` → pass `hydra.run.dir=<run dir>` so `encoder.pth`, `loss.csv` and `.hydra/` land in a known place.
- `flash_attn` is optional (`use_flash=FLASH_AVAILABLE`); without it attention uses PyTorch SDPA. Fine on V100 (no flash kernels there anyway).
- **Left as found by the audit of 2026-11-30** (06a7059 with patches 1–10; what it fixed: patches 9, 10 (upgrades) and 12): temporal blocks on a fixed grid (patches 0–2, 3–5, 6–8, then 9 and 10 alone); no spatial block from the 3 cm radius on 10-20 or most of biosemi64 (by design); cosmetic: per-rank random streams on resume, `set_epoch` on one GPU, `loss_ema`, an export SHA that varies per export, the last full window dropped. Nothing in the model, loss, optimiser, schedule, normalisation or export changes what is learnt. Betas: the code's (0.92, 0.999) for the paper's v0 runs; 0.9 and 0.95 (`BETAS`, `train.sh`'s default) for the reve-v0 baseline; the paper's Table 5 (0.9, 0.95) for the retrains (`BETAS=0.9,0.95` in `train.sh`, decided 2026-12-01).
