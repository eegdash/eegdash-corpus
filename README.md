# EEGDash Corpus

**eegdash-corpus-reve-v0** is 78 public EEG datasets from OpenNeuro and NEMAR, converted with the preprocessing
recipe of the REVE EEG foundation model into one Zarr store of 758 buckets, 13,853.6 hours and 6.16 billion tokens per
epoch (3.75 TB to download). It is served through [EEGDash](https://github.com/eegdash/EEGDash): the
[corpus page](https://data.eegdash.org/catalog/corpora/eegdash-corpus-reve-v0), its
[record](https://data.eegdash.org/api/eegdash/corpora/eegdash-corpus-reve-v0), and the files in EEGDash's public
bucket, `s3://eegdash-public/corpora/`. This repository holds the scripts that download it and pretrain REVE on it.
The corpus is described in *EEGDash Corpus: A Training-Ready Public Corpus for EEG Foundation Models* (MLESP 2026,
with IEEE BIBM 2026; preprint [arXiv:2611.06356](https://arxiv.org/abs/2611.06356); see [Citation](#10-citation)).

| | eegdash-corpus-reve-v0 | from |
|---|---:|---|
| datasets | 78 (56 OpenNeuro, 22 NEMAR) | `corpus/eegdash-corpus-reve-v0.csv` |
| subjects | 7,268 | `corpus/eegdash-corpus-reve-v0.csv` |
| sessions | 39,096 | `eegdash-corpus-reve-v0-manifest.csv` (beside the store) |
| hours of 200 Hz EEG | 13,853.6 | `eegdash-corpus-reve-v0-manifest.csv` |
| conversion parts (shards) | 551 | `eegdash-corpus-reve-v0-buckets.csv` (beside the store) |
| buckets | 758 | `eegdash-corpus-reve-v0-buckets.csv` |
| training samples (10 s, 2,000 time steps) | 4,966,388 | `eegdash-corpus-reve-v0-buckets.csv` |
| tokens per epoch (samples × channels × 11 patches) | 6,161,661,253 | `eegdash-corpus-reve-v0-buckets.csv` |
| files to download (the store and its three tables) | 45,261: 3,751,703,615,989 bytes (3.75 TB) | the file list EEGDash serves |

A bucket is every session of one dataset (within one shard) that shares one exact channel set; a bucket never spans
two datasets.

**How it differs from eegdash-corpus-v0, the paper's corpus: very little.** The same 77 datasets were converted again
with EEGDash's own converter, with these changes:

| change | effect |
|---|---|
| five datasets that v0 holds twice (Lee2019-MI `nm000338`, Lee2019ERP `nm000323`, Dreyer2023 `nm000250`, Sosulski2019 `nm000266`, Liu2024 `nm000158`) appear once | 2,062 second-copy sessions gone, 1.6 % of v0's samples |
| Zhou2016 (`nm000115`, motor imagery, recorded at 250 Hz) added | 24 sessions |
| one recording of `ds003775` that v0 lacks added | 1 session |
| 30 sessions of `ds003690` | two cerebellar electrodes' positions moved by 4 and 8 mm |
| net | samples 5,045,111 → 4,966,388, hours 14,074.7 → 13,853.6, subjects 7,272 → 7,268 |

v0 is the corpus the paper released (Hugging Face `EEGDash/eegdash-corpus-v0`, tag `v1.0`); superseded by this corpus,
its store was removed from Hugging Face on 2026-12-15, where only its card and citation remain. Its code and records
are at this repository's tag [`paper-v2`](https://github.com/eegdash/eegdash-corpus/tree/paper-v2).

## 1. Quick start: pretrain REVE on the corpus

Three steps, the same on a workstation or a cluster.

```bash
# 1. Download the corpus (3.75 TB) with EEGDash, in an environment of its own
git clone https://github.com/eegdash/eegdash-corpus.git && cd eegdash-corpus
python3.11 -m venv ../eegdash-env && source ../eegdash-env/bin/activate
pip install "eegdash @ git+https://github.com/eegdash/EEGDash.git@3f8e689e"
bash download.sh /data                       # prints the datasets' licence terms and stops
ACCEPT_LICENCES=1 bash download.sh /data     # accepts them and downloads
deactivate

# 2. Install the training environment and REVE's code with the patches, beside this repository
python3.11 -m venv ../reve-env && source ../reve-env/bin/activate
pip install -r requirements-pretraining.txt --extra-index-url https://download.pytorch.org/whl/cu126
git clone https://github.com/elouayas/reve_eeg.git ../reve_eeg && git -C ../reve_eeg checkout 06a7059
bash patches/apply_patches.sh ../reve_eeg

# 3. Pretrain REVE-Base with the baseline's settings (17 epochs), on one machine
DATA=/data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr CKPT=/ckpt/reve-base-reve-v0 bash pretrain.sh
```

**Download.** The download needs EEGDash's development version (not yet on PyPI; Python 3.11 or newer), which brings
its own dependencies, braindecode and MNE among them; an environment of its own keeps them apart from the training
environment's pins. Everything lands side by side in the folder you start in: this repository, `eegdash-env`,
`reve-env` and `reve_eeg`. Where there is no `python3.11` command, any Python 3.11 does in its place in the two `venv`
lines, a conda environment's `python` for instance.

The corpus has no licence of its own; each dataset keeps its own: CC0-1.0 52, CC-BY-4.0 12, CC-BY-SA-4.0 12, GPL-3.0 1
(Shin2017A), CC-BY-NC-4.0 1 (SparrKULee). Using the whole store means non-commercial use, share-alike for the CC-BY-SA
datasets, the GPL's terms for Shin2017A, and crediting every dataset. `download.sh` prints these terms and downloads
nothing until `ACCEPT_LICENCES=1` accepts them.

The download runs for hours, so start it where it survives a logout (`tmux`, `screen` or a job); run again after an
interruption, it goes on where it stopped. `VERIFY=hash` checks each file's SHA-256 against the file list as well as
its size; `JOBS=16` fetches 16 files at a time.

**Pretrain on one machine.** Step 3 above: one line, and `pretrain.sh` uses every GPU the machine has.

**Pretrain on several machines.** The baseline below used 16 GPUs: 4 machines with 4 GPUs each. The command is run
once on every machine, four times for four machines, each time with three more variables in front. By hand, that is a
login to each machine; a job scheduler can start the four for you.

```bash
D=/data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr
NNODES=4 NODE_RANK=0 MAIN_HOST=node01 DATA=$D CKPT=/ckpt/reve-base-reve-v0 bash pretrain.sh   # on node01, the first machine
NNODES=4 NODE_RANK=1 MAIN_HOST=node01 DATA=$D CKPT=/ckpt/reve-base-reve-v0 bash pretrain.sh   # on node02
NNODES=4 NODE_RANK=2 MAIN_HOST=node01 DATA=$D CKPT=/ckpt/reve-base-reve-v0 bash pretrain.sh   # on node03
NNODES=4 NODE_RANK=3 MAIN_HOST=node01 DATA=$D CKPT=/ckpt/reve-base-reve-v0 bash pretrain.sh   # on node04
```

- `NNODES`: the number of machines, 4 here.
- `NODE_RANK`: the index of the machine the line runs on, 0 on the first, then 1, 2 and 3.
- `MAIN_HOST`: the name of the first machine, the one with `NODE_RANK=0`; the others connect to it.

Each machine uses every GPU it has, so 4 machines with 4 GPUs give 16 training processes. Every machine needs the
same number of GPUs and must see the same `DATA` and `CKPT` folders; training starts once the command runs on all
of them. A run writes the encoder, `$CKPT/run/encoder.pth`, and the loss of every epoch, `$CKPT/run/loss.csv`.

**Results.** The baseline is REVE-Base pretrained once on eegdash-corpus-reve-v0: seed 1, 17 epochs, 16 V100 GPUs
(4 machines × 4), 28 h 42 min, patches 1 and 3–12, torch 2.10, optimiser betas 0.9 and 0.95. The same settings were
then trained once with `training/` (braindecode and EEGDash, no reve_eeg; 26 h 15 min). Scored on seven public
OpenEEGBench tasks, against the released REVE-Base (chance-adjusted balanced accuracy, 0 = chance; mean of 3 scoring
seeds):

| Linear probe | PhysioNet-MI | BCIC-IV-2a | BCIC-2020-3 | FACED | Mumtaz | Zyma | CHB-MIT | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| released REVE-Base | 0.377 | 0.191 | 0.088 | 0.167 | 0.681 | 0.295 | 0.529 | **0.333** |
| pretrained on eegdash-corpus-reve-v0 | 0.391 | 0.247 | 0.081 | 0.178 | 0.692 | 0.269 | 0.363 | **0.317** |
| the same, trained with `training/` | 0.423 | 0.231 | 0.095 | 0.173 | 0.717 | 0.234 | 0.606 | **0.354** |

| Full fine-tuning | PhysioNet-MI | BCIC-IV-2a | BCIC-2020-3 | FACED | Mumtaz | Zyma | CHB-MIT | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| released REVE-Base | 0.436 | 0.352 | 0.041 | 0.183 | 0.675 | 0.323 | 0.264 | **0.325** |
| pretrained on eegdash-corpus-reve-v0 | 0.374 | 0.322 | 0.046 | 0.166 | 0.705 | 0.127 | 0.222 | **0.280** |
| the same, trained with `training/` | 0.401 | 0.313 | 0.057 | 0.170 | 0.621 | 0.218 | 0.144 | **0.275** |

The released model's scores are the OpenEEGBench leaderboard's; CHB-MIT, which the leaderboard does not score, is
the released weights run through the same scoring. The paper's two runs on eegdash-corpus-v0 averaged 0.331 (probe)
and 0.273 (fine-tune). The two routes score alike: without CHB-MIT, whose probe varies most between scoring seeds,
0.312 and 0.297 for `training/` against 0.310 and 0.290, and on those six tasks the largest difference is 0.035 (probe)
and 0.090 (fine-tune), against 0.042 and 0.100 between the paper's two runs.

### Pretraining with braindecode and EEGDash

`training/` pretrains REVE with braindecode and EEGDash alone, without reve_eeg, its patches or Hydra:

| module | content |
|---|---|
| `training/data.py` | the store through EEGDash's reader, REVE's block masks per window, batches of one channel count per process (braindecode's `GroupedBatchSampler`) |
| `training/mae.py` | REVE's masked-autoencoder objective on braindecode's `REVE` encoder |
| `training/optim.py` | StableAdamW (torch-optimi) and reve_eeg's trapezoid learning-rate schedule |
| `training/train.py` | the loop under Accelerate: mixed precision, clipping, a state per epoch, resume, the encoder exported |
| `configs/reve-base.yaml` | the settings of `train.sh`'s runs; any key is overridden on the command line as `key=value` |

```bash
pip install -r requirements-training.txt --extra-index-url https://download.pytorch.org/whl/cu126
accelerate launch -m training.train --config configs/reve-base.yaml data.path=<store>.zarr run=<name> out=<dir> seed=1
```

The same command continues a run after its last saved epoch. `<out>/<run>/` holds `loss.csv` (epoch, step, loss and
learning rate, one row per step; `scripts/plot_loss.py` reads it), `states/epoch_<k>` (the last 5 epochs' states),
`encoder/` (loads with braindecode's `REVE.from_pretrained`) and `encoder.pth` (reve_eeg's layout). The checks
against the patched reve_eeg route pass on CPU: masks, batches and the store's items (E1–E3,
`tests/test_training_data.py`), the loss and gradients (E4, `tests/test_training_mae.py`), the optimiser and schedule
(E5, `tests/test_training_optim.py`), the export both ways (E7, `tests/test_training_loop.py`). A full run on 16 V100
scores as the baseline does (Results, above). `train.sh`, `pretrain.sh` and `patches/` remain the route of the paper
(tag `paper-v2`) and of the baseline.

Weights & Biases is off by default. To log reve_eeg's keys (epoch, it, loss, loss_ema, lr every `trainer.log_every`
steps), `pip install wandb==0.30.0`, `wandb login`, and add `wandb.enabled=true wandb.project=<project>` (also
`wandb.entity`, `wandb.name`, `wandb.id` to resume the same W&B run, `wandb.mode=offline`, `wandb.dir`).

## 2. Settings of the scripts

Every setting is an environment variable written before the command, as `DATA` and `CKPT` are above; `download.sh`
also takes one argument, the target directory.

### `download.sh`

```bash
ACCEPT_LICENCES=1 bash download.sh <directory>
```

| setting | default | meaning |
|---|---|---|
| `<directory>` | required | The one argument: a directory with 4 TB free. The store lands in `<directory>/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr`, its three tables beside it. |
| `ACCEPT_LICENCES` | unset | `1` accepts the datasets' licences and downloads; otherwise the script prints the terms and the line to run, downloads nothing and exits with an error. |
| `VERIFY` | `size` | How a file already there, and each download, is checked against the file list: `size`, or `hash` (size and SHA-256). |
| `JOBS` | `8` | The number of files downloaded at a time. |

### `pretrain.sh`

```bash
DATA=<store> CKPT=<directory> bash pretrain.sh
```

| setting | default | meaning |
|---|---|---|
| `DATA` | required | The store, `…/eegdash-corpus-reve-v0.zarr`; `download.sh` prints the path. |
| `CKPT` | required | The directory the run writes to. Run again with the same one and the same `SEED`, the run continues after its last saved epoch. |
| `SEED` | `1` | Seeds the weights and the batch order. The baseline used 1, the paper's two runs on v0 2 and 3. |
| `RUN` | `reve-base-reve-v0-seed$SEED` | The run's name: it names the saved states under `$CKPT/states/`. |
| `REVE_EEG` | `../reve_eeg` | The patched checkout of REVE's code, by default beside this repository. |
| `GPUS` | all of the machine's | The number of GPUs to use on each machine. Fewer than the machine has also needs `CUDA_VISIBLE_DEVICES` (reve_eeg sizes its sampler and schedule from the GPUs it sees). |
| `NNODES` | `1` | The number of machines. |
| `NODE_RANK` | required when `NNODES` > 1 | The index of the machine the line runs on, 0 on the first. |
| `MAIN_HOST` | required when `NNODES` > 1 | The name of the first machine; the others connect to it. |

### `train.sh`

```bash
DATA=<store> RUN=<name> CKPT=<directory> REVE_EEG=<checkout> SEED=<n> bash train.sh
```

`pretrain.sh` calls `train.sh`, the script that launches REVE's trainer, and passes these settings on; they can be
set on the `pretrain.sh` line too. Called by itself, `train.sh` needs `DATA`, `RUN`, `CKPT`, `REVE_EEG` and `SEED`,
and takes `NNODES` (default 1) and `NPROC`, the number of processes over all machines (default 1); fewer GPUs than a
machine has also need `CUDA_VISIBLE_DEVICES`, as for `GPUS`.

| setting | default | meaning |
|---|---|---|
| `EPOCHS` | `17` | The number of epochs; 17 is the paper's. |
| `ENCODER` | `base` | The model size, one of the encoder configurations of REVE's code: `base` (the paper's), `tiny`, `small` or `large`. |
| `LR` | `2.4e-4` | The peak learning rate. |
| `BETAS` | `0.9,0.95` | StableAdamW's two betas, the baseline's; `0.92,0.999` is reve_eeg's own default, which the paper's v0 runs used. |
| `BS` | `300` | REVE's batch-size setting: a batch holds 16 × `BS` ÷ channels samples on each GPU. |
| `WORKERS` | `8` | Data-loading workers per GPU; the baseline's 28 h 42 min used 36. |
| `MIXED_PRECISION` | `fp16` | `fp16` runs on every recent NVIDIA GPU; `bf16` on those that support it (A100, H100). |
| `EXCLUDE_DATASETS` | none | Dataset ids left out of training, separated by commas (`EXCLUDE_DATASETS=ds004395,nm000338`). |
| `REVE_ENCODER_EVERY` | `5` | Saves a snapshot of the encoder, `encoder_epoch_<k>.pth`, every so many epochs; `0` turns it off. |
| `RESUME` | `False` | `True` continues from the last saved state in `$CKPT`. `pretrain.sh` sets it when that state exists. |
| `ACCELERATE_ARGS` | none | Extra flags for `accelerate launch`. `pretrain.sh` sets them on several machines. |

A run writes under `$CKPT`: `run/encoder.pth` (the pretrained encoder, at the end), `run/encoder_epoch_<k>.pth` (the
snapshots), `run/loss.csv` (one row per epoch) and `states/$RUN/` (the states to continue from: at most the five newest epochs, plus `last`).

## 3. What is here

| path | content |
|---|---|
| `corpus/` | `eegdash-corpus-reve-v0.csv`: the 78 datasets (ids, paradigm, archive, subjects, sessions, hours, channels, native rate, licence); `LICENSES.csv`: one row per dataset with its licence, licence URL, authors, source DOI, hours, subjects and buckets; `excluded-datasets.csv`: the 12 datasets their rights keep out of eegdash-corpus-v0 and -reve-v0; `reve-corpus.csv`: every dataset of REVE's own pretraining corpus and release card, with whether it is in eegdash-corpus-v0 and in -reve-v0 |
| `scripts/check_layout.py` | runs EEGDash's store checks, then loads the store with reve_eeg's own data-loading code and pulls training batches: the test that a store is what `train.py` reads |
| `evaluation/export_encoder.py` | converts an `encoder.pth` (or an `encoder_epoch_<k>.pth` snapshot), reve_eeg's or `training/`'s, into braindecode's REVE state dict; needs braindecode, which the full `requirements.txt` environment has and `requirements-pretraining.txt` leaves out |
| `evaluation/run_openeegbench.py` | scores one set of weights on OpenEEGBench (`run`), tabulates the results (`summarize`, `compare`, strategies named probe and fine-tune), checks and stages the task datasets (`cache`, `stage`) and merges a label scored on two machines (`merge`; `--same-encoder` for two exports of one encoder) |
| `scripts/plot_loss.py`, `scripts/estimate_epochs.py` | read the trainer's log: the loss per epoch and per iteration (from `training/`'s per-step `loss.csv` alone); how many epochs fit in a time budget |
| `patches/` | the changes to reve_eeg's trainer: `PATCHES.md` (what each edit does and why), `apply_patches.sh` (applies them), `zarr_loader.py` (the Zarr reader, patch 8) |
| `download.sh` | downloads the store and its tables through EEGDash once the datasets' licences are accepted; run it in EEGDash's environment (Quick start, step 1) |
| `pretrain.sh` | pretrains REVE-Base on the store, on one machine or several: checks the patched reve_eeg checkout, counts the GPUs, resumes a run that saved a state, then calls `train.sh` |
| `train.sh` | launches reve_eeg's `src/train.py` on the store with the baseline's settings; its header lists every setting |
| `training/`, `configs/reve-base.yaml` | pretraining with braindecode and EEGDash alone ([Quick start](#1-quick-start-pretrain-reve-on-the-corpus)) |
| `tests/` | pytest suite for the scripts, the patches, the loader and `training/` |
| `CITATION.bib` | the corpus, REVE, and each of the 78 datasets keyed by its dataset id |
| `requirements-pretraining.txt` | the short list `pretrain.sh` needs, at the versions `requirements.txt` pins |
| `requirements-training.txt` | the short list `training/` needs: those pins, torch-optimi, and braindecode and EEGDash at development commits |
| `requirements.txt` | the Python environment of the baseline's training and scoring, with mne-bids 0.21.0 and EEGDash `3f8e689e` updated since |
| `NOTICE` | the licence of the reve_eeg lines quoted in `patches/` and `tests/test_patches.py` |

## 4. Reading the store

The store is Zarr v3, one group per bucket, named `0` … `757`. The names below are the ones EEGDash's converter and
merge write (`eegdash/corpus_convert.py`, `eegdash/corpus_merge.py`).

| array | shape | dtype | content |
|---|---|---|---|
| `<b>/data` | (N, 2000, C) | float32 | the 10-s training samples, µV, not normalised; one chunk per sample, 128 samples per shard file, Blosc-zstd level 5 |
| `<b>/session` | (N,) | int32 | the session (row of `stats`, entry of the `sessions` attribute) each sample comes from |
| `<b>/stats` | (S, 2, C) | float32 | per-session mean and standard deviation per channel, µV |
| `<b>/positions` | (C, 3) | float32 | electrode positions, metres |

| attributes of | keys |
|---|---|
| the root | `format` (`"reve-samples"`), `version`, `sfreq` (200), `window` (2000), `units` (`"uV"`), `band_pass_hz` ([0.5, 99.5]), `recipe` (the conversion recipe, `reve` version 1), `datasets`, `n_buckets`, `n_samples`, `buckets` (the bucket index), `local_datasets`, `licences` (dataset → licence) |
| a bucket | `dataset`, `channels` (names, sorted), `sessions` (per session: source `file`, `duration` in samples at 200 Hz, `n_samples`, `first_sample`), `bucket`, `source_shard`, `position_bank_sha256`, `licence` |

```python
import numpy as np
import zarr  # zarr >= 3

root = zarr.open("eegdash-corpus-reve-v0.zarr", mode="r")
b = root["0"]
print(b.attrs["dataset"], b.attrs["licence"], b.attrs["channels"][:4])
x = b["data"][0]                              # (2000, C) float32, µV: one 10-s sample
mean, sd = b["stats"][int(b["session"][0])]   # its session's per-channel mean and SD
z = np.clip((x - mean) / sd, -15, 15)         # REVE's normalisation, applied at load time
pos = b["positions"][:]                       # (C, 3), metres
```

## 5. Patches to reve_eeg

`patches/apply_patches.sh <checkout>` edits a reve_eeg checkout at commit 06a7059 in place. It is idempotent (a second
run changes nothing), upgrades a checkout patched by an earlier version of the script, and stops if an anchor line is
missing. It applies patches 1 and 3–12; patch 2 is documented only. Patch 8 appends `patches/zarr_loader.py` to
`src/utils/data_loading.py` (a newer copy replaces the block, never duplicates it).

| patch | file | change |
|---|---|---|
| 1 | `src/utils/data_loading.py` | single-session guard in `compute_group_segments`: a bucket holding one session no longer crashes |
| 2 | `src/train.py` | not applied: continue pretraining from `brain-bzh/reve-base` |
| 3 | `src/train.py` | per-epoch loss written to `loss.csv` in the run directory |
| 4 | `src/train.py` | multi-GPU: the type check that rejected Accelerate's `DistributedDataParallel` wrapper is dropped |
| 5 | `src/utils/ddp_setup.py` | Weights & Biases online unless `wandb.offline`, with the configured entity |
| 6 | `src/train.py` | Weights & Biases logging every 100 iterations, with a fractional epoch and the learning rate |
| 7 | `src/train.py` | encoder snapshot `encoder_epoch_<k>.pth` every `REVE_ENCODER_EVERY` epochs (default 5) |
| 8 | `src/utils/data_loading.py` | a `data.path` ending in `.zarr` is read from the store (`ZarrEEGDataset`); `REVE_EXCLUDE_DATASETS` leaves datasets out by id |
| 9 | `src/train.py` | a resumed run continues after the last epoch of `loss.csv`, and refuses a learning-rate schedule other than the saved one |
| 10 | `src/train.py`, `src/utils/data_loading.py` | seeding: the config's `seed` sets the weights and the batch order, and each epoch covers every batch once across ranks |
| 11 | `src/utils/data_loading.py` | block masks numbered in the model's token order, so each hidden block covers its electrodes over 3 consecutive patches |
| 12 | `src/utils/data_loading.py` | block masks fill their channel quota at random, not by channel index, and dropped channels stay hidden over the whole window |

## 6. Fetch the raw corpus by name

`EEGDashCorpus`, in EEGDash's development version (Quick start, step 1), fetches the raw recordings the store was
converted from, out of the archives. EEGDash ships a copy of the corpus table, `corpus/eegdash-corpus-reve-v0.csv`,
so the corpus's name is enough.

```python
from eegdash import EEGDashCorpus

corpus = EEGDashCorpus("eegdash-corpus-reve-v0", cache_dir="eegdash-cache")
corpus.download()
corpus.verify(level="hash")
```

This fetches the archives' raw recordings, not the converted store: for the store, see the
[Quick start](#1-quick-start-pretrain-reve-on-the-corpus) and [Reading the store](#4-reading-the-store). The
[EEGDash corpus documentation](https://eegdash.org/corpus/reve_v0.html) gives the full dataset and paradigm breakdown.

## 7. How the store was built

The store was converted from the raw datasets in EEGDash's cache with EEGDash's converter, `python -m eegdash.corpus
shards`, `convert` and `merge` ([EEGDash corpus documentation](https://eegdash.org/corpus/index.html)), and checked
with `scripts/check_layout.py`; these steps are not needed to read it. v0's own conversion code and records are at
this repository's tag [`paper-v2`](https://github.com/eegdash/eegdash-corpus/tree/paper-v2).

```bash
C=corpus/eegdash-corpus-reve-v0.csv
python -m eegdash.corpus download $C --cache-dir $EEGDASH_CACHE
python -m eegdash.corpus shards $C --cache-dir $EEGDASH_CACHE --out $CONVROOT/plan
python -m eegdash.corpus convert $C --cache-dir $EEGDASH_CACHE --out $CONVROOT    # --shard k --n-shards n: one of n processes
python -m eegdash.corpus merge $C --cache-dir $EEGDASH_CACHE --out $CONVROOT --name eegdash-corpus-reve-v0 --dest $CONVROOT/zarr
REVE_EEG=$REVE_EEG python scripts/check_layout.py $CONVROOT/zarr/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr
```

**Train and score.** The commands below use the shell variables `$DATA` (the store), `$CKPTROOT` (checkpoints),
`$OUTROOT` (results) and `$REVE_EEG` (the patched reve_eeg checkout); set them to your own paths. Clone reve_eeg at the
commit the patches target, patch it, and launch `train.sh` (its header lists every setting). `pretrain.sh` is the
short form of the same launch: it fills in the run name, the GPU count and the resume flag and calls `train.sh` (the
[Quick start](#1-quick-start-pretrain-reve-on-the-corpus)).

```bash
git clone https://github.com/elouayas/reve_eeg.git $REVE_EEG && git -C $REVE_EEG checkout 06a7059
bash patches/apply_patches.sh $REVE_EEG
DATA=$DATA RUN=reve-base-reve-v0-run1 CKPT=$CKPTROOT/reve-base-reve-v0-run1 SEED=1 NPROC=4 REVE_EEG=$REVE_EEG bash train.sh
```

Then export the encoder to braindecode's format and score it on the seven OpenEEGBench tasks reported above, the
standard check (the eighth public task, ISRUC sleep staging, is left out: the corpus holds no sleep recordings). TUAB and
TUEV are restricted (Temple University Hospital data) and are not covered by this repository's scoring.

```bash
python evaluation/export_encoder.py --encoder $CKPTROOT/reve-base-reve-v0-run1/run/encoder.pth \
    --out $CKPTROOT/reve-base-reve-v0-run1/export/reve_braindecode_epfinal.pth
python evaluation/run_openeegbench.py run --label reve-base-reve-v0-run1-epfinal \
    --checkpoint $CKPTROOT/reve-base-reve-v0-run1/export/reve_braindecode_epfinal.pth \
    --datasets bcic2a physionet bcic2020_3 faced mdd_mumtaz2016 arithmetic_zyma2019 chbmit \
    --out $OUTROOT/evals/openeegbench
python evaluation/run_openeegbench.py summarize $OUTROOT/evals/openeegbench
```

## 8. Environment

Three environments. The download runs in EEGDash's own (Quick start, step 1). `requirements-pretraining.txt` is the
short list that pretraining on the store needs (14 packages, the versions of `requirements.txt`). `requirements.txt`
is the environment of the baseline's training and scoring, with mne-bids 0.21.0 and EEGDash `3f8e689e` updated since (its header gives the commands): Python 3.11, torch 2.10.0
and torchaudio 2.10.0 built for CUDA 12.6 (from the PyTorch index), zarr 3.1.6, mne 1.13.2, accelerate 1.15.0,
hydra-core 1.3.7, open-eeg-bench 0.6.0; braindecode and eegdash are editable installs of the commits named in the
header (braindecode `00cba6cc`, eegdash `3f8e689e`). reve_eeg is run from its checkout and never pip-installed: its
`pyproject.toml` would replace torch. The paper's runs used torch 2.5.1 and the full list at tag `paper-v2`.

```bash
pytest -q tests
```

The tests need numpy, scipy, pandas, zarr, numcodecs, mne, matplotlib, torch, braindecode and eegdash (its store
checks; the download tests use a stand-in); huggingface_hub is optional. Tests that load reve_eeg's code (the patches,
the Zarr loader, the encoder export, the Hydra overrides) need a checkout of reve_eeg at 06a7059, patched or not, with
its training dependencies (accelerate, hydra-core, omegaconf, einops, transformers); they look for it at `$REVE_EEG`,
then `~/GitHub/reve_eeg` and `~/Documents/GitHub/reve_eeg`, and skip when none is found.

## 9. Licences

The code is under the BSD 3-Clause License (`LICENSE`). The lines of reve_eeg quoted in `patches/` and
`tests/test_patches.py` remain under reve_eeg's MIT licence (`NOTICE`). The EEG data is not in this repository. The
corpus has no licence of its own: each dataset keeps its own, listed in `corpus/LICENSES.csv` (52 CC0-1.0, 12
CC-BY-4.0, 12 CC-BY-SA-4.0, 1 GPL-3.0, 1 CC-BY-NC-4.0), and EEGDash's download asks users to accept them first.

## 10. Citation

Cite the corpus and every dataset whose buckets you use (`CITATION.bib`, keyed by dataset id).

```bibtex
@inproceedings{eegdash_corpus_v0,
  title     = {{EEGDash Corpus}: A Training-Ready Public Corpus for {EEG} Foundation Models},
  author    = {Shahi, Kuber and Aristimunha, Bruno and Delorme, Arnaud},
  booktitle = {7th International Workshop on Machine Learning for EEG Signal Processing (MLESP 2026), with IEEE BIBM 2026},
  year      = {2026},
  note      = {arXiv:2611.06356. Dataset: eegdash-corpus-reve-v0, served through EEGDash (\url{https://eegdash.org/corpus/reve_v0.html})}
}
```
