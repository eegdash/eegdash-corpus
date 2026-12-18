"""training/train.py on a tiny store written by EEGDash's writer and a tiny REVE: two epochs, an exact resume, the
encoder exported both ways, a two-process launch, the dataset overrides, and the config against reve_eeg and train.sh."""

import csv
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
NAMES = sorted(["C3", "C4", "Cz", "F3", "F4", "Fz", "O1", "P3", "P4", "Pz"])
# 2 layers of width 64, 40 channel-windows per batch: 20 windows of 8 channels (4 batches of 5) and 20 of 10
# (5 batches of 4), 9 steps per epoch; a 0.3 warm-up and cool-down gives each phase 2 steps.
TINY = ["model.encoder.embed_dim=64", "model.encoder.depth=2", "model.encoder.heads=2", "model.encoder.head_dim=32",
        "model.decoder.decoder_embed_dim=64", "model.decoder.decoder_depth=1", "model.decoder.decoder_heads=2",
        "model.decoder.decoder_head_dim=32", "data.tokens=40", "data.num_workers=0", "data.pin_memory=false",
        "scheduler.warmup=0.3", "scheduler.cooldown=0.3", "trainer.mixed_precision=no", "trainer.log_every=1",
        "trainer.encoder_every=1", "seed=1", "trainer.epochs=2"]


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """Two datasets, one bucket each: 8 and 10 channels, 20 windows of 2,000 samples each."""
    from eegdash.corpus_convert import WINDOW, Bank, Prepared, ZarrGroupWriter
    from eegdash.corpus_merge import merge_parts

    tmp, rng = tmp_path_factory.mktemp("store"), np.random.default_rng(0)
    bank = Bank(NAMES, rng.normal(0, 0.05, (len(NAMES), 3)).astype("float32"))
    licences = {"ds999901": "CC0-1.0", "ds999902": "CC0-1.0"}
    for dsid, names in zip(licences, (NAMES[:8], NAMES)):
        writer = ZarrGroupWriter(tmp / dsid, dsid, bank, compress=False)
        signal = rng.normal(0, 20, (20 * WINDOW + 1, len(names))).astype("<f4")
        writer.append(Prepared(signal, names, [], 200.0), "r0", {})
        writer.finalize({})
    merge_parts([tmp / d for d in licences], tmp, "tiny", link="copy", licences=licences)
    return tmp / "tiny" / "tiny.zarr"


@pytest.fixture(scope="module", autouse=True)
def on_cpu():
    with pytest.MonkeyPatch.context() as mp:  # not MPS or CUDA, as `accelerate launch --cpu`
        mp.setenv("ACCELERATE_USE_CPU", "true")
        yield


def train(store, out, *extra):
    from training.train import main

    main(["--config", str(ROOT / "configs/reve-base.yaml"), f"data.path={store}", "run=r", f"out={out}", *TINY, *extra])
    return out / "r"


def rows(run_dir):
    with open(run_dir / "loss.csv") as f:
        return [(int(r["epoch"]), int(r["step"]), float(r["loss"]), float(r["lr"])) for r in csv.DictReader(f)]


@pytest.fixture(scope="module")
def two_epochs(store, tmp_path_factory):
    """The run, and the max_norm of every clip_grad_norm_ call."""
    from accelerate import Accelerator

    clip, norms = Accelerator.clip_grad_norm_, []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Accelerator, "clip_grad_norm_", lambda self, params, max_norm, **kw: (
            norms.append(max_norm), clip(self, params, max_norm, **kw))[1])
        return train(store, tmp_path_factory.mktemp("full")), norms


def test_two_epochs_log_every_step_and_save_each_epoch(two_epochs):
    two_epochs, norms = two_epochs
    assert norms == [5.0] * 18  # clipped at every step
    r = rows(two_epochs)
    assert [(e, s) for e, s, _, _ in r] == [(e, s) for e in (0, 1) for s in range(9)]
    assert all(math.isfinite(loss) for _, _, loss, _ in r)
    lrs = [lr for *_, lr in r[:9]]  # warm-up from 1e-5, plateau at 2.4e-4, cool-down
    assert lrs[0] == pytest.approx(1e-5) and lrs[2:7] == pytest.approx([2.4e-4] * 5) and lrs[8] < 2.4e-4
    assert r[9][3] == pytest.approx(1e-6)  # the second cycle starts from end_lr
    assert sorted(p.name for p in (two_epochs / "states").iterdir()) == ["epoch_0", "epoch_1"]
    assert (two_epochs / "encoder_epoch_1.pth").exists() and (two_epochs / "encoder_epoch_1/config.json").exists()


def test_resume_repeats_the_uninterrupted_epoch(two_epochs, store, tmp_path):
    two_epochs, out = two_epochs[0], tmp_path / "cut"
    train(store, out, "trainer.epochs=1")  # stopped after epoch 0
    assert {e for e, *_ in rows(out / "r")} == {0}
    train(store, out)  # the same command: continues at epoch 1
    assert rows(out / "r") == rows(two_epochs)  # every step's loss and learning rate, bit for bit
    with pytest.raises(ValueError, match="saved schedule"):
        train(store, out, "trainer.epochs=3", "optimizer.lr=1e-3")  # patch 9b: another peak is refused


def test_wandb_off_by_default_and_on_logs_reve_eeg_keys(store, tmp_path, monkeypatch):
    """Off: no tracker, no log, no wandb import. On (wandb stubbed): reve_eeg's keys every trainer.log_every steps, the
    loss and lr of loss.csv, the moving average restarted each epoch."""
    from types import ModuleType

    from accelerate import Accelerator

    calls = []
    monkeypatch.setattr(Accelerator, "init_trackers", lambda self, project, config, init_kwargs: calls.append(
        (project, config["wandb"], init_kwargs)))
    monkeypatch.setattr(Accelerator, "log", lambda self, values: calls.append(values))
    assert yaml.safe_load((ROOT / "configs/reve-base.yaml").read_text())["wandb"]["enabled"] is False
    train(store, tmp_path / "off", "trainer.epochs=1")
    assert calls == [] and "wandb" not in sys.modules
    monkeypatch.setitem(sys.modules, "wandb", ModuleType("wandb"))
    run = train(store, tmp_path / "on", "wandb.enabled=true", "wandb.project=p", "wandb.id=reve-x", "trainer.log_every=4")
    project, w, kwargs = calls.pop(0)
    assert (project, w["id"]) == ("p", "reve-x") and kwargs == {"wandb": {
        "entity": None, "name": None, "id": "reve-x", "resume": "allow", "dir": None, "mode": "online"}}
    expected = []
    for e, s, loss, lr in rows(run):
        ema = loss if s == 0 else 0.95 * ema + 0.05 * loss
        if s % 4 == 0:
            expected.append({"epoch": e + s / 9, "it": s, "loss": loss, "loss_ema": ema, "lr": lr})
    assert len(expected) == 6 and calls == expected  # steps 0, 4, 8 of each epoch; loss.csv holds repr floats


def test_exported_encoder_loads_in_braindecode_and_reve_eeg(two_epochs, reve_src):
    from types import SimpleNamespace as NS

    from braindecode.models import REVE
    from models.encoder import get_reve_model

    two_epochs = two_epochs[0]
    sd = torch.load(two_epochs / "encoder.pth", map_location="cpu")
    loaded = REVE.from_pretrained(str(two_epochs / "encoder")).state_dict()
    assert set(loaded) == set(sd) and all(torch.equal(loaded[k], sd[k]) for k in sd)
    t = NS(embed_dim=64, depth=2, heads=2, head_dim=32, mlp_dim_ratio=2.66, use_geglu=True)
    ref = get_reve_model(NS(encoder=NS(transformer=t, freqs=4, noise_ratio=0.0025, patch_size=200, patch_overlap=20)))
    ref.load_state_dict(sd, strict=True)


def test_two_process_launch(store, tmp_path):
    """Two ranks (this file as the launched script, below): seeded seed * 1000 + rank, disjoint windows, another order
    each epoch."""
    # --cpu with several processes needs mpirun; torchrun's launcher (--multi_gpu) on CPU through ACCELERATE_USE_CPU
    env = dict(os.environ, ACCELERATE_USE_CPU="true", TRACE=str(tmp_path), PYTHONPATH=os.pathsep.join([str(ROOT), *sys.path]))
    cmd = [sys.executable, "-m", "accelerate.commands.launch", "--multi_gpu", "--num_processes", "2", "--num_machines", "1",
           "--mixed_precision", "no", "--dynamo_backend", "no", __file__,
           "--config", str(ROOT / "configs/reve-base.yaml"), f"data.path={store}", "run=r", f"out={tmp_path}", *TINY]
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    got = rows(tmp_path / "r")  # 4 + 5 batches over 2 ranks: 4 steps each (one dropped), rank 0's losses
    assert [(e, s) for e, s, _, _ in got] == [(e, s) for e in (0, 1) for s in range(4)]
    assert all(math.isfinite(loss) for _, _, loss, _ in got) and (tmp_path / "r/encoder.pth").exists()
    trace = [json.loads((tmp_path / f"rank{k}.json").read_text()) for k in (0, 1)]
    assert [t["seeds"] for t in trace] == [[1000], [1001]]
    windows = [[sorted(i for b in epoch for i in b) for epoch in t["epochs"]] for t in trace]
    for epoch in (0, 1):
        assert windows[0][epoch] and windows[1][epoch] and not set(windows[0][epoch]) & set(windows[1][epoch])  # no window shared
    assert all(t["epochs"][0] != t["epochs"][1] for t in trace)  # each epoch its own order


def test_dataset_overrides_take_a_bare_id_or_a_comma_list(store):
    from training.data import open_store
    from training.train import load_config

    def windows(*overrides):
        argv = ["--config", str(ROOT / "configs/reve-base.yaml"), f"data.path={store}", "run=r", "out=o", "seed=1"]
        return open_store(load_config([*argv, *overrides])).n_chans.tolist()

    assert windows("data.exclude=ds999901") == windows("data.datasets=ds999902") == [10] * 20
    assert windows("data.datasets=ds999901,ds999902") == windows("data.licences=CC0-1.0") == [8] * 20 + [10] * 20


def test_config_is_reve_eeg_with_train_sh_over_it(reve_src):
    """Every setting of configs/reve-base.yaml against reve_eeg's Hydra configs and loader, train.sh's defaults over them."""
    ours, sh = yaml.safe_load((ROOT / "configs/reve-base.yaml").read_text()), (ROOT / "train.sh").read_text()
    knob = dict(re.findall(r"(\w+)=\$\{\w+:-([^}]*)\}", sh))  # train.sh's VAR=${VAR:-default}

    def hydra(name):
        return yaml.safe_load((reve_src / "configs" / f"{name}.yaml").read_text())

    top, enc, dec, pre = hydra("config_train"), hydra(f"encoder/{knob['ENCODER']}"), hydra("decoder/base"), hydra("preprocessing/default")
    opt, sch, loader = hydra("optimizer/stable_adamw"), hydra("scheduler/trapezoid"), (reve_src / "utils/data_loading.py").read_text()
    e, d, m, o, t = (ours["model"]["encoder"], ours["model"]["decoder"], ours["masking"], ours["optimizer"], ours["trainer"])
    pairs = {
        **{f"encoder {k}": (e[k], enc["transformer"][k]) for k in ("embed_dim", "depth", "heads", "head_dim", "mlp_dim_ratio", "use_geglu")},
        **{f"encoder {k}": (e[k], enc[k]) for k in ("freqs", "patch_size", "patch_overlap")},
        "position noise": (ours["mae"]["position_noise"], enc["noise_ratio"]),
        **{f"decoder {k}": (d[f"decoder_{k}"], dec["transformer"][k]) for k in ("embed_dim", "depth", "heads", "head_dim", "mlp_dim_ratio")},
        "window": (e["n_times"], pre["window_duration"]), "clip": (ours["data"]["clip"], pre["clip"]),
        **{f"masking {a}": (m[a], pre["masking"][b]) for a, b in (("mask_ratio", "ratio"), ("radius", "radius_spat_mask"),
           ("block_patches", "radius_temp_mask"), ("dropout_ratio", "dropout_ratio"), ("dropout_radius", "dropout_radius"))},
        "weight decay": (o["weight_decay"], opt["weight_decay"]), "eps": (o["eps"], float(opt["eps"])),
        **{f"scheduler {a}": (ours["scheduler"][a], float(sch[b])) for a, b in (("warmup", "warmup_steps"),
           ("cooldown", "cooldown_steps"), ("start_lr", "start_lr"), ("end_lr", "end_lr"))},
        "secondary loss weight": (ours["mae"]["secondary_loss_weight"], top["token_avg_lambda"] * top["token_avg"]),
        "clip norm": (t["grad_clip_norm"], top["trainer"]["grad_clip_norm"] * top["trainer"]["grad_clip"]),
        "states kept": (t["keep_states"], top["checkpointing"]["max_states"]),
        "tokens": (ours["data"]["tokens"], int(re.search(r"C = (\d+) \* global_batch_size", loader)[1]) * int(knob["BS"])),
        "min channels": (ours["data"]["min_chans"], int(re.search(r"if c > (\d+)\]", loader)[1]) + 1),
        "epochs": (t["epochs"], int(knob["EPOCHS"])), "lr": (o["lr"], float(knob["LR"])),
        "betas": (o["betas"], [float(b) for b in knob["BETAS"].split(",")]), "workers": (ours["data"]["num_workers"], int(knob["WORKERS"])),
        "prefetch": (ours["data"]["prefetch_factor"], int(re.search(r"prefetch_factor=(\d+)", sh)[1])),
        "precision": (t["mixed_precision"], knob["MIXED_PRECISION"]), "encoder every": (t["encoder_every"], int(knob["REVE_ENCODER_EVERY"])),
    }
    assert len(pairs) == 40 and {k: v for k, v in pairs.items() if v[0] != v[1]} == {}
    assert hydra("encoder/small") == {**enc, "transformer": {**enc["transformer"], "depth": 4}}  # Small: depth=4


if __name__ == "__main__":  # test_two_process_launch's script: train.main, each rank's seed and batches written to TRACE
    import training.train as loop
    from braindecode.samplers import GroupedBatchSampler

    seeds, epochs, set_seed, iterate = [], [], loop.set_seed, GroupedBatchSampler.__iter__
    loop.set_seed = lambda seed: (seeds.append(seed), set_seed(seed))[1]
    GroupedBatchSampler.__iter__ = lambda self: iter(epochs.append(list(iterate(self))) or epochs[-1])
    loop.main(sys.argv[1:])
    Path(os.environ["TRACE"], f"rank{os.environ['RANK']}.json").write_text(json.dumps({"seeds": seeds, "epochs": epochs}))
