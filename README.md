# EEGDash Corpus

**eegdash-corpus-reve-v0** is 78 public EEG datasets from OpenNeuro and NEMAR, converted with the preprocessing
recipe of the REVE EEG foundation model into one Zarr store of 758 buckets, 13,853.6 hours and 6.16 billion tokens per
epoch (3.75 TB to download). It is served through [EEGDash](https://github.com/eegdash/EEGDash): the
[corpus page](https://data.eegdash.org/catalog/corpora/eegdash-corpus-reve-v0), its
[record](https://data.eegdash.org/api/eegdash/corpora/eegdash-corpus-reve-v0), and the files in EEGDash's public
bucket, `s3://eegdash-public/corpora/`. This repository holds the scripts that download it and pretrain REVE on it.
The corpus is described in *EEGDash Corpus: A Training-Ready Public Corpus for EEG Foundation Models* (MLESP 2026,
with IEEE BIBM 2026; preprint [arXiv:2611.06356](https://arxiv.org/abs/2611.06356); see [Citation](#9-citation)).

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
# 1. Install: this repository and one environment (torch, braindecode, EEGDash) beside it
git clone https://github.com/eegdash/eegdash-corpus.git && cd eegdash-corpus
python3.11 -m venv ../reve-env && source ../reve-env/bin/activate
pip install -r requirements-training.txt --extra-index-url https://download.pytorch.org/whl/cu126

# 2. Download the corpus (3.75 TB) through EEGDash
bash download.sh /data                       # prints the datasets' licence terms and stops
ACCEPT_LICENCES=1 bash download.sh /data     # accepts them and downloads

# 3. Pretrain REVE-Base with the baseline's settings (17 epochs), on one machine
DATA=/data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr CKPT=/ckpt/reve-base-reve-v0 bash pretrain.sh
```

**Install.** One environment downloads and trains: `requirements-training.txt` pins torch 2.10 (built for CUDA 12.6)
and the development versions of braindecode and EEGDash that `training/` and `download.sh` need (not yet on PyPI).
The repository and `reve-env` land side by side in the folder you start in. Where there is no `python3.11` command,
any Python 3.11 does in its place in the `venv` line, a conda environment's `python` for instance.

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
of them. A run writes the encoder, `$CKPT/run/encoder.pth`, and the loss of every step, `$CKPT/run/loss.csv`.

**On a Slurm cluster.** `pretrain.sbatch` starts the four lines above as one job: one task per machine, each running
`pretrain.sh` with its index. Set its `#SBATCH` lines for your site (an account, a partition, the GPU option), then,
from this folder:

```bash
DATA=/data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr CKPT=/ckpt/reve-base-reve-v0 sbatch pretrain.sbatch
```

Settings go after the script name (`sbatch pretrain.sbatch data.num_workers=16`). `download.sh` needs no GPU and runs
for hours: a CPU job suits it (`sbatch --wrap 'ACCEPT_LICENCES=1 bash download.sh /data'`), as does the install where
login nodes allow no heavy work.

**Fewer GPUs.** Each process takes batches of `data.tokens` channel-windows, and every optimiser step averages the
gradients of 16 batches, as on the baseline's 16 GPUs: with fewer GPUs, each accumulates 16 / GPUs batches before a
step (`trainer.reference_gpus`, 16). Every step then reads the same 16 batches as on 16 GPUs, at the same learning rate
and with the same steps per epoch, only slower: an epoch took about 1.5 h on 16 V100 (26 h 15 min for 17 epochs), so
about four times that on 4 (an estimate, not measured). The number of GPUs must divide 16.

**Saving and resuming.** A state is saved at the end of every epoch only: a run stopped before its first epoch ends
saves nothing, so give a job a time limit longer than one epoch. To try the setup in minutes, train on one small
dataset with smaller batches: `bash pretrain.sh data.datasets=nm000138 data.tokens=160 trainer.epochs=1` (AlexMI,
1.1 h; at the default batch size it would make less than one step). Run the same command again after
an interruption, with the same `CKPT`, `SEED`, settings and number of GPUs: it continues after its last saved epoch.
Another number of GPUs is refused, since it would change which process reads which windows.

**Results.** The baseline is REVE-Base pretrained once on eegdash-corpus-reve-v0 with `training/` (braindecode and
EEGDash): seed 1, 17 epochs, 16 V100 GPUs (4 machines × 4), 26 h 15 min, torch 2.10, optimiser betas 0.9 and 0.95, 36
data-loading workers per GPU. The same settings had been trained once before with REVE's own trainer, reve_eeg, and
patches 1 and 3–12 to it (28 h 42 min; their code is at this repository's tag
[`reve-eeg-route`](https://github.com/eegdash/eegdash-corpus/tree/reve-eeg-route)). Scored on seven public OpenEEGBench
tasks, against the released REVE-Base (chance-adjusted balanced accuracy, 0 = chance; our runs the mean of 3 scoring
seeds):

| Linear probe | PhysioNet-MI | BCIC-IV-2a | BCIC-2020-3 | FACED | Mumtaz | Zyma | CHB-MIT | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| released REVE-Base | 0.377 | 0.191 | 0.088 | 0.167 | 0.681 | 0.295 | 0.529 | **0.333** |
| pretrained with reve_eeg | 0.391 | 0.247 | 0.081 | 0.178 | 0.692 | 0.269 | 0.363 | **0.317** |
| pretrained with `training/` (the baseline) | 0.423 | 0.231 | 0.095 | 0.173 | 0.717 | 0.234 | 0.606 | **0.354** |

| Full fine-tuning | PhysioNet-MI | BCIC-IV-2a | BCIC-2020-3 | FACED | Mumtaz | Zyma | CHB-MIT | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| released REVE-Base | 0.436 | 0.352 | 0.041 | 0.183 | 0.675 | 0.323 | 0.264 | **0.325** |
| pretrained with reve_eeg | 0.374 | 0.322 | 0.046 | 0.166 | 0.705 | 0.127 | 0.222 | **0.280** |
| pretrained with `training/` (the baseline) | 0.401 | 0.313 | 0.057 | 0.170 | 0.621 | 0.218 | 0.144 | **0.275** |

The released model's scores are the OpenEEGBench leaderboard's; CHB-MIT, which the leaderboard does not score, is
the released weights run through the same scoring. The paper's two runs on eegdash-corpus-v0 averaged 0.331 (probe)
and 0.273 (fine-tune). The two routes score alike: without CHB-MIT, whose probe varies most between scoring seeds,
0.312 and 0.297 for `training/` against 0.310 and 0.290, and on those six tasks the largest difference is 0.035 (probe)
and 0.090 (fine-tune), against 0.042 and 0.100 between the paper's two runs.

### Pretraining with braindecode and EEGDash

`training/` pretrains REVE with braindecode and EEGDash alone, without reve_eeg or Hydra; `pretrain.sh` launches it:

| module | content |
|---|---|
| `training/data.py` | the store through EEGDash's reader, REVE's block masks per window, batches of one channel count per process (braindecode's `GroupedBatchSampler`) |
| `training/mae.py` | REVE's masked-autoencoder objective on braindecode's `REVE` encoder |
| `training/optim.py` | StableAdamW (torch-optimi) and reve_eeg's trapezoid learning-rate schedule |
| `training/train.py` | the loop under Accelerate: mixed precision, clipping, a state per epoch, resume, the encoder exported |
| `configs/reve-base.yaml` | the baseline's settings; any key is overridden on the command line as `key=value` |

```bash
pip install -r requirements-training.txt --extra-index-url https://download.pytorch.org/whl/cu126
accelerate launch -m training.train --config configs/reve-base.yaml data.path=<store>.zarr run=<name> out=<dir> seed=1
```

The same command, on the same number of GPUs, continues a run after its last saved epoch. `<out>/<run>/` holds
`loss.csv` (epoch, step, loss and learning rate, one row per optimiser step; `scripts/plot_loss.py` reads it), `states/epoch_<k>` (the last 5 epochs' states),
`encoder/` (loads with braindecode's `REVE.from_pretrained`) and `encoder.pth` (reve_eeg's layout). A full run on
16 V100 scores as the baseline does (Results, above).

Of the baseline's patches to reve_eeg (tag [`reve-eeg-route`](https://github.com/eegdash/eegdash-corpus/tree/reve-eeg-route); `paper-v2` has patches
1–10 only, with reve_eeg's betas), `training/` keeps those that change what is learnt: the seeding of weights, masks
and batch order per rank and epoch (patch 10), and REVE's block masks as patches 11 and 12 draw them (braindecode's
`reve_block_masks`).

Weights & Biases is off by default. To log reve_eeg's keys (epoch, it, loss, loss_ema, lr every `trainer.log_every`
steps), `pip install wandb==0.30.0`, `wandb login`, and add `wandb.enabled=true wandb.project=<project>` (also
`wandb.entity`, `wandb.name`, `wandb.id` to resume the same W&B run, `wandb.mode=offline`, `wandb.dir`).

## 2. Settings of the scripts

Every setting is an environment variable written before the command, as `DATA` and `CKPT` are above; `download.sh`
also takes one argument, the target directory, and `pretrain.sh` any setting of `configs/reve-base.yaml` after it.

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
| `CKPT` | required | The directory the run writes to. Run again with the same one, the same `SEED`, the same settings and the same number of GPUs, the run continues after its last saved epoch. |
| `SEED` | `1` | Seeds the weights and the batch order. The baseline used 1, the paper's two runs on v0 2 and 3. |
| `GPUS` | all of the machine's | The number of GPUs to use on each machine. Fewer than the machine has: the first ones, or those `CUDA_VISIBLE_DEVICES` names. |
| `NNODES` | `1` | The number of machines. |
| `NODE_RANK` | required when `NNODES` > 1 | The index of the machine the line runs on, 0 on the first. |
| `MAIN_HOST` | required when `NNODES` > 1 | The name of the first machine; the others connect to it. |

Any other setting is a key of `configs/reve-base.yaml` written after the command as `key=value`, for instance
`bash pretrain.sh trainer.mixed_precision=bf16 data.num_workers=16` (bf16 on A100 or H100; `trainer.epochs`,
`optimizer.lr`, `optimizer.betas`, `data.exclude`, `trainer.encoder_every` likewise). A run writes under `$CKPT/run/`:
`encoder.pth` and `encoder/` (the pretrained encoder, at the end), `encoder_epoch_<k>.pth` and `encoder_epoch_<k>/`
(snapshots every 5 epochs), `loss.csv` (one row per step) and `states/epoch_<k>` (the states to continue from: the five
newest epochs).

## 3. What is here

| path | content |
|---|---|
| `corpus/` | `eegdash-corpus-reve-v0.csv`: the 78 datasets (ids, paradigm, archive, subjects, sessions, hours, channels, native rate, licence); `LICENSES.csv`: one row per dataset with its licence, licence URL, authors, source DOI, hours, subjects and buckets; `excluded-datasets.csv`: the 12 datasets their rights keep out of eegdash-corpus-v0 and -reve-v0; `reve-corpus.csv`: every dataset of REVE's own pretraining corpus and release card, with whether it is in eegdash-corpus-v0 and in -reve-v0 |
| `scripts/check_layout.py` | runs EEGDash's store checks, then pulls training batches from the store through `training/`'s loader: the test that a store is what `training/train.py` reads |
| `evaluation/export_encoder.py` | converts an `encoder.pth` (or an `encoder_epoch_<k>.pth` snapshot), reve_eeg's or `training/`'s, into braindecode's REVE state dict |
| `evaluation/run_openeegbench.py` | scores one set of weights on OpenEEGBench (`run`), tabulates the results (`summarize`, `compare`, strategies named probe and fine-tune), checks and stages the task datasets (`cache`, `stage`) and merges a label scored on two machines (`merge`; `--same-encoder` for two exports of one encoder) |
| `scripts/plot_loss.py` | the loss per epoch, a table and a figure, from `training/`'s per-step `loss.csv` |
| `download.sh` | downloads the store and its tables through EEGDash once the datasets' licences are accepted; run it in the environment of Quick start, step 1 |
| `pretrain.sh` | pretrains REVE-Base on the store with `training/`, on one machine or several: counts the GPUs and launches it under Accelerate; the same line resumes a run |
| `training/`, `configs/reve-base.yaml` | pretraining with braindecode and EEGDash alone ([Quick start](#1-quick-start-pretrain-reve-on-the-corpus)) |
| `tests/` | pytest suite for the scripts and `training/` |
| `CITATION.bib` | the corpus, REVE, and each of the 78 datasets keyed by its dataset id |
| `requirements-training.txt` | the short list `training/` and `pretrain.sh` need: the versions `requirements.txt` pins, and braindecode and EEGDash at development commits |
| `requirements.txt` | the Python environment of the scoring and the tests, which `training/` runs in too |
| `NOTICE` | the licence of the reve_eeg code `training/` is derived from |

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

## 5. Fetch the raw corpus by name

`EEGDashCorpus`, in EEGDash's development version (installed by Quick start, step 1), fetches the raw recordings the
store was converted from, out of the archives. EEGDash ships a copy of the corpus table, `corpus/eegdash-corpus-reve-v0.csv`,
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

## 6. How the store was built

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
python scripts/check_layout.py $CONVROOT/zarr/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr
```

**Train and score.** The commands below use the shell variables `$DATA` (the store), `$CKPTROOT` (checkpoints) and
`$OUTROOT` (results); set them to your own paths. Pretrain as in the
[Quick start](#1-quick-start-pretrain-reve-on-the-corpus):

```bash
DATA=$DATA CKPT=$CKPTROOT/reve-base-reve-v0-run1 SEED=1 bash pretrain.sh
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

## 7. Environment

Two environments. `requirements-training.txt` is the short list that downloading and pretraining need (10 packages,
the versions `requirements.txt` pins; Quick start, step 1).
`requirements.txt` is the environment of the scoring and the tests (its header gives the commands): Python 3.11, torch
2.10.0 and torchaudio 2.10.0 built for CUDA 12.6 (from the PyTorch index), zarr 3.1.6, mne 1.13.2, accelerate 1.15.0,
torch-optimi 0.3.4, open-eeg-bench 0.6.0; braindecode and eegdash are editable installs of the commits named in the
header (braindecode `ad5b7a82`, eegdash `892f75ff`). The paper's runs used torch 2.5.1 and the full list at tag
`paper-v2`.

```bash
pytest -q tests
```

The tests need the packages of `requirements-training.txt`, pandas, matplotlib and pytest (the download tests use a
stand-in for EEGDash); huggingface_hub is optional.

## 8. Licences

The code is under the BSD 3-Clause License (`LICENSE`). What `training/` takes from reve_eeg remains under reve_eeg's
MIT licence (`NOTICE`). The EEG data is not in this repository. The
corpus has no licence of its own: each dataset keeps its own, listed in `corpus/LICENSES.csv` (52 CC0-1.0, 12
CC-BY-4.0, 12 CC-BY-SA-4.0, 1 GPL-3.0, 1 CC-BY-NC-4.0), and EEGDash's download asks users to accept them first.

## 9. Citation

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
