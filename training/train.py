"""REVE pretraining loop: Accelerate, mixed precision, clipping, the schedule stepped per batch, a state per epoch, resume,
and the encoder exported. Derived from elouayas/reve_eeg (MIT): src/train.py at 06a7059 with patches 3, 4, 6, 7, 9 and 10.

    accelerate launch -m training.train --config configs/reve-base.yaml data.path=<store>.zarr run=<name> out=<dir> seed=1

REVE-Small is the same with model.encoder.depth=4 (reve_eeg's encoder/small.yaml).
Writes <out>/<run>/: config.yaml; states/epoch_<k> (Accelerate states, the last trainer.keep_states); loss.csv (epoch, step,
loss, lr: one row per step, an epoch's rows added once every rank's state is saved, the file replaced whole); encoder.pth (reve_eeg's key layout) and
encoder/ (braindecode's save_pretrained), and encoder_epoch_<k>.pth and encoder_epoch_<k>/ every trainer.encoder_every
epochs. The same command on the same <out>/<run> continues after loss.csv's last epoch (patch 9), on the same number of
processes (refused otherwise).

Fewer GPUs than the baseline's 16 train the same run, slower: each process still takes batches of data.tokens, and
gradients are accumulated over trainer.reference_gpus / processes batches before each optimiser step, so every step
sees 16 batches, at the same learning rate and with the same steps per epoch (loss.csv: one row per optimiser step).

Differences from reve_eeg, one per line:
- YAML with dotted key=value overrides, no Hydra; resume is automatic, from states/epoch_<k> (no `last` copy, no REVE_START_EPOCH).
- loss.csv has rank 0's loss of every step and the rate the step used, not one moving average per epoch (patch 3).
- the same seed draws other initial weights than reve_eeg (another draw order): seed=1 does not repeat a SEED=1 run.
- the loss is printed every trainer.log_every steps (patch 6); Weights & Biases is off unless wandb.enabled=true, then
  logs reve_eeg's keys at the same steps, lr the rate the step used (reve_eeg's: the next step's).
- each encoder export is also a braindecode save_pretrained directory.
- the loader is not prepared by Accelerate (training/data.py shards it), so a resume on one process shuffles as the
  uninterrupted run (reve_eeg's: Accelerate's loader reset its sampler's epoch).
"""

import argparse
import re
import shutil
import sys
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs, set_seed
from braindecode.models import REVE

from training.data import MaskedWindows, build_loader, open_store
from training.mae import ReveMAE
from training.optim import build_optimizer, build_scheduler


def load_config(argv):
    """`--config <yaml>` then dotted `key=value` overrides of existing keys, each value read as YAML."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", metavar="key=value")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    for item in a.overrides:
        key, value = item.split("=", 1)
        *parents, leaf = key.split(".")
        d = cfg
        for k in parents:
            d = d[k]
        if leaf not in d:
            raise KeyError(f"unknown setting {key}")
        number = re.fullmatch(r"[-+]?\d+(\.\d*)?[eE][-+]?\d+", value)  # YAML 1.1 reads 1e-3 as a string
        d[leaf] = float(value) if number else yaml.safe_load(value)
    required = {"data.path": cfg["data"]["path"], "seed": cfg["seed"], "run": cfg["run"], "out": cfg["out"]}
    if missing := [k for k, v in required.items() if v is None]:
        raise SystemExit(f"set {', '.join(missing)}")
    return cfg


def export(encoder, run_dir, name):
    torch.save(encoder.state_dict(), run_dir / f"{name}.pth")  # reve_eeg's REVE loads it with strict=True
    encoder.save_pretrained(run_dir / name)  # braindecode's REVE.from_pretrained(<dir>)


def accumulation(reference_gpus, processes):
    """Batches per optimiser step: the global batch of `reference_gpus` processes on `processes`."""
    if reference_gpus % processes:
        raise ValueError(f"trainer.reference_gpus={reference_gpus} is not a multiple of the {processes} processes: use "
                         f"a process count that divides it (1, 2, 4, 8, 16 for 16) or set trainer.reference_gpus")
    return reference_gpus // processes


def main(argv=None):
    cfg = load_config(sys.argv[1:] if argv is None else argv)
    t, w = cfg["trainer"], cfg["wandb"]
    if w["enabled"]:  # Accelerate only warns when wandb is missing, then logs nothing
        try:
            import wandb  # noqa: F401
        except ImportError as e:
            raise SystemExit("wandb.enabled=true needs wandb (pip install wandb) and a login (wandb login)") from e
    run_dir = Path(cfg["out"]) / cfg["run"]
    states, log = run_dir / "states", run_dir / "loss.csv"
    # rank 0 reads it before it rewrites it (below, replaced whole, so another rank never reads half a file)
    before = yaml.safe_load((run_dir / "config.yaml").read_text()) if log.exists() else None
    if before is not None and "processes" not in before:  # a run directory from before the key: its states' rank count
        last = int(log.read_text().split()[-1].split(",")[0])
        before["processes"] = len(list((states / f"epoch_{last}").glob("random_states_*.pkl"))) or None

    accelerator = Accelerator(mixed_precision=t["mixed_precision"] or "no",  # YAML reads no as false
                              step_scheduler_with_optimizer=False,
                              kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(minutes=30))],
                              log_with="wandb" if w["enabled"] else None)
    # Patch 10: Python, NumPy and torch per rank (masks, noise, dropout); DDP broadcasts rank 0's weights.
    set_seed(cfg["seed"] * 1000 + accelerator.process_index)
    accelerator.print(f"seed {cfg['seed']} (torch: seed * 1000 + rank)")
    accum = accumulation(t["reference_gpus"], accelerator.num_processes)
    if before is not None and before["processes"] not in (None, accelerator.num_processes):
        raise ValueError(f"this run was launched on {before['processes']} processes, this launch has "
                         f"{accelerator.num_processes}: resume with the same number or start a new run")
    cfg["processes"] = accelerator.num_processes  # recorded in config.yaml for the check above
    if accelerator.is_main_process:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.tmp").write_text(yaml.safe_dump(cfg, sort_keys=False))
        (run_dir / "config.tmp").replace(run_dir / "config.yaml")
    if w["enabled"]:  # rank 0 only
        accelerator.init_trackers(w["project"], config=cfg, init_kwargs={"wandb": {
            "entity": w["entity"], "name": w["name"], "id": w["id"], "resume": "allow", "dir": w["dir"], "mode": w["mode"]}})

    mae = ReveMAE(REVE(**cfg["model"]["encoder"]), **cfg["model"]["decoder"], **cfg["mae"])
    loader = build_loader(MaskedWindows(open_store(cfg), cfg), cfg, seed=cfg["seed"],
                          rank=accelerator.process_index, world=accelerator.num_processes)  # this process's batches
    steps = len(loader) // accum  # optimiser steps per epoch; reve_eeg: len(sampler) // (n_gpus * n_nodes), accum 1
    if steps == 0:
        raise ValueError(f"{len(loader)} batches per process and {accum} batches a step leave no step in an epoch: "
                         "train on more data, or lower data.tokens (smaller batches)")
    optimizer = build_optimizer(mae, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps)
    mae, optimizer, scheduler = accelerator.prepare(mae, optimizer, scheduler)  # not the loader: it is sharded
    accelerator.print(f"windows {len(loader.dataset)}  steps per epoch {steps}  processes {accelerator.num_processes}  "
                      f"batches per step {accum}")

    first = 0
    if log.exists():  # patch 9: loss.csv's last epoch, written once its state was saved
        fresh = dict(scheduler.scheduler.lr_lambdas[0].__dict__)
        last = int(log.read_text().split()[-1].split(",")[0])
        accelerator.load_state(states / f"epoch_{last}")
        if (saved := scheduler.scheduler.lr_lambdas[0].__dict__) != fresh:
            raise ValueError(f"saved schedule {saved} differs from this launch's {fresh}: the process count, trainer.reference_gpus, the store "
                             "or the learning rate changed; resume with the same ones or start a new run")
        first = last + 1
        accelerator.print(f"resuming at epoch {first} of {t['epochs']}")

    mae.train()
    for epoch in range(first, t["epochs"]):
        loader.batch_sampler.set_epoch(epoch)  # patch 10: the order of (seed, epoch) alone, so a resume shuffles alike
        rows, start, ema = [], time.time(), None
        losses = []
        for i, batch in enumerate(loader):
            if i == steps * accum:  # a last incomplete group of batches is dropped, as unequal shards are
                break
            step, sync = divmod(i, accum)[0], (i + 1) % accum == 0
            with nullcontext() if sync else accelerator.no_sync(mae):  # gradients averaged across processes once a step
                loss = mae(*(v.to(accelerator.device) for v in batch))  # x, pos, masked, unmasked
                accelerator.backward(loss / accum)
            losses.append(loss.item())
            if not sync:
                continue
            accelerator.clip_grad_norm_(mae.parameters(), t["grad_clip_norm"])
            optimizer.step()
            optimizer.zero_grad()
            lr = optimizer.param_groups[0]["lr"]
            scheduler.step()
            rows.append((epoch, step, sum(losses) / accum, lr))
            losses = []
            ema = rows[-1][2] if ema is None else 0.95 * ema + 0.05 * rows[-1][2]  # reve_eeg's loss_ema, per epoch
            if step % t["log_every"] == 0:
                accelerator.print(f"epoch {epoch} step {step}/{steps} loss {rows[-1][2]:.4f} lr {lr:.3g} "
                                  f"{time.time() - start:.0f} s")
                if w["enabled"]:  # reve_eeg's keys (patch 6); Accelerate logs on rank 0 only
                    accelerator.log({"epoch": epoch + step / steps, "it": step, "loss": rows[-1][2], "loss_ema": ema,
                                     "lr": lr})

        accelerator.save_state(states / f"epoch_{epoch}")
        if not torch.backends.mps.is_available():  # its barrier fails where MPS exists (macOS); runs on CUDA and Linux
            accelerator.wait_for_everyone()  # every rank's random_states_<r>.pkl is written before the rows mark the epoch
        if accelerator.is_main_process:  # the file replaced whole: a kill leaves the previous one, never a partial row
            old = log.read_text() if log.exists() else "epoch,step,loss,lr\n"
            log.with_suffix(".tmp").write_text(old + "".join(f"{e},{s},{v},{r}\n" for e, s, v, r in rows))
            log.with_suffix(".tmp").replace(log)
            for old in sorted(states.glob("epoch_*"), key=lambda p: int(p.name[6:]))[:-t["keep_states"]]:
                shutil.rmtree(old)
            every = t["encoder_every"]
            if every and (epoch + 1) % every == 0 and epoch + 1 < t["epochs"]:  # patch 7
                export(accelerator.unwrap_model(mae).encoder, run_dir, f"encoder_epoch_{epoch + 1}")

    if accelerator.is_main_process:
        export(accelerator.unwrap_model(mae).encoder, run_dir, "encoder")
        accelerator.print(f"saved {run_dir / 'encoder.pth'} and {run_dir / 'encoder'}")
    accelerator.end_training()


if __name__ == "__main__":
    main()
