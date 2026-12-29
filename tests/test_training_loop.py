"""training/train.py on a tiny store written by EEGDash's writer and a tiny REVE: two epochs, an exact resume, the
encoder exported both ways, a two-process launch, the dataset overrides, and the baseline's settings pinned."""

import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
# 2 layers of width 64, 40 channel-windows per batch: 20 windows of 8 channels (4 batches of 5) and 20 of 10
# (5 batches of 4), 9 steps per epoch; a 0.3 warm-up and cool-down gives each phase 2 steps.
TINY = ["model.encoder.embed_dim=64", "model.encoder.depth=2", "model.encoder.heads=2", "model.encoder.head_dim=32",
        "model.decoder.decoder_embed_dim=64", "model.decoder.decoder_depth=1", "model.decoder.decoder_heads=2",
        "model.decoder.decoder_head_dim=32", "data.tokens=40", "data.num_workers=0", "data.pin_memory=false",
        "scheduler.warmup=0.3", "scheduler.cooldown=0.3", "trainer.mixed_precision=no", "trainer.log_every=1",
        "trainer.encoder_every=1", "seed=1", "trainer.epochs=2"]


@pytest.fixture(scope="module", autouse=True)
def on_cpu():
    with pytest.MonkeyPatch.context() as mp:  # not MPS or CUDA, as `accelerate launch --cpu`
        mp.setenv("ACCELERATE_USE_CPU", "true")
        yield


def train(store, out, *extra):
    from training.train import main

    main(["--config", str(ROOT / "configs/reve-base.yaml"), f"data.path={store}", "run=r", f"out={out}", *TINY,
          "trainer.reference_gpus=1", *extra])  # one process, one batch a step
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


def test_accumulation_keeps_the_reference_global_batch():
    from training.train import accumulation

    assert [accumulation(16, n) for n in (1, 2, 4, 8, 16)] == [16, 8, 4, 2, 1]
    for n in (3, 32):
        with pytest.raises(ValueError, match="not a multiple"):
            accumulation(16, n)


def test_fewer_processes_accumulate_batches_before_each_step(store, tmp_path, monkeypatch):
    """One process standing in for two (trainer.reference_gpus=2): two backward passes of half the loss, then one clip and
    one optimiser step; 9 batches give 4 steps an epoch (the ninth dropped), loss.csv one row a step with the pair's mean,
    the schedule over the 4 steps."""
    from accelerate import Accelerator

    events, backward, clip = [], Accelerator.backward, Accelerator.clip_grad_norm_
    monkeypatch.setattr(Accelerator, "backward", lambda self, loss, **kw: (events.append(("b", loss.item())), backward(self, loss, **kw))[1])
    monkeypatch.setattr(Accelerator, "clip_grad_norm_", lambda self, p, m, **kw: (events.append(("c", None)), clip(self, p, m, **kw))[1])
    run = train(store, tmp_path, "trainer.reference_gpus=2")
    assert [e for e, _ in events] == ["b", "b", "c"] * 8
    r = rows(run)
    assert [(e, s) for e, s, _, _ in r] == [(e, s) for e in (0, 1) for s in range(4)]
    halves = [v for e, v in events if e == "b"]
    assert [loss for _, _, loss, _ in r] == pytest.approx([halves[i] + halves[i + 1] for i in range(0, 16, 2)])
    assert r[0][3] == pytest.approx(1e-5) and r[1][3] == pytest.approx(2.4e-4)  # warm-up 0.3 of 4 steps: one step


def test_resume_refuses_another_process_count(store, tmp_path):
    run = train(store, tmp_path, "trainer.epochs=1")
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    assert cfg["processes"] == 1
    (run / "config.yaml").write_text(yaml.safe_dump({**cfg, "processes": 2}))  # as if launched on two
    with pytest.raises(ValueError, match="launched on 2 processes"):
        train(store, tmp_path)


def test_a_run_from_before_the_process_record_is_checked_by_its_states(store, tmp_path):
    """config.yaml without `processes` (written before the key): the rank count of the last state decides."""
    import shutil

    run = train(store, tmp_path, "trainer.epochs=1")
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    del cfg["processes"]
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    shutil.copy(run / "states/epoch_0/random_states_0.pkl", run / "states/epoch_0/random_states_1.pkl")  # two ranks
    with pytest.raises(ValueError, match="launched on 2 processes"):
        train(store, tmp_path)


def test_an_epoch_without_a_step_is_refused(store, tmp_path):
    with pytest.raises(ValueError, match="no step in an epoch"):
        train(store, tmp_path, "trainer.reference_gpus=16")  # 9 batches, 16 a step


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


def test_exported_encoder_loads_in_braindecode(two_epochs):
    from braindecode.models import REVE

    two_epochs = two_epochs[0]
    sd = torch.load(two_epochs / "encoder.pth", map_location="cpu")
    loaded = REVE.from_pretrained(str(two_epochs / "encoder")).state_dict()
    assert set(loaded) == set(sd) and all(torch.equal(loaded[k], sd[k]) for k in sd)


def test_two_process_launch(store, tmp_path):
    """Two ranks (this file as the launched script, below): seeded seed * 1000 + rank, disjoint windows, another order
    each epoch."""
    # --cpu with several processes needs mpirun; torchrun's launcher (--multi_gpu) on CPU through ACCELERATE_USE_CPU
    env = dict(os.environ, ACCELERATE_USE_CPU="true", TRACE=str(tmp_path), PYTHONPATH=os.pathsep.join([str(ROOT), *sys.path]))
    cmd = [sys.executable, "-m", "accelerate.commands.launch", "--multi_gpu", "--num_processes", "2", "--num_machines", "1",
           "--mixed_precision", "no", "--dynamo_backend", "no", __file__,
           "--config", str(ROOT / "configs/reve-base.yaml"), f"data.path={store}", "run=r", f"out={tmp_path}", *TINY, "trainer.reference_gpus=2"]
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


def test_config_holds_the_baseline_settings():
    """configs/reve-base.yaml's settings are the baseline's (reve-base-reve-v0-run1 and -run2); a changed value fails
    here."""
    ours = yaml.safe_load((ROOT / "configs/reve-base.yaml").read_text())
    assert {k: ours[k] for k in ("data", "masking", "model", "mae", "optimizer", "scheduler", "trainer", "seed")} == {
        "data": {"path": None, "licences": None, "datasets": None, "exclude": [], "sd_floor": 1e-6, "clip": 15.0,
                 "tokens": 4800, "min_chans": 7, "num_workers": 8, "prefetch_factor": 4, "pin_memory": True},
        "masking": {"mask_ratio": 0.55, "radius": 0.03, "block_patches": 3, "dropout_ratio": 0.1,
                    "dropout_radius": 0.04},
        "model": {"encoder": {"n_outputs": None, "n_chans": 19, "n_times": 2000, "sfreq": 200, "embed_dim": 512,
                              "depth": 22, "heads": 8, "head_dim": 64, "mlp_dim_ratio": 2.66, "use_geglu": True,
                              "freqs": 4, "patch_size": 200, "patch_overlap": 20},
                  "decoder": {"decoder_embed_dim": 512, "decoder_depth": 4, "decoder_heads": 8, "decoder_head_dim": 64,
                              "decoder_mlp_dim_ratio": 2.66}},
        "mae": {"secondary_loss_weight": 0.1, "secondary_mlp_ratio": 4, "position_noise": 0.0025, "init_std": 0.02,
                "init_cutoff_factor": 3.0},
        "optimizer": {"lr": 2.4e-4, "weight_decay": 0.01, "betas": [0.9, 0.95], "eps": 1e-9},
        "scheduler": {"warmup": 0.1, "cooldown": 0.1, "start_lr": 1e-5, "end_lr": 1e-6},
        "trainer": {"epochs": 17, "mixed_precision": "fp16", "grad_clip_norm": 5.0, "log_every": 100,
                    "encoder_every": 5, "keep_states": 5, "reference_gpus": 16},
        "seed": None,  # required on the command line; pretrain.sh's default 1
    }


if __name__ == "__main__":  # test_two_process_launch's script: train.main, each rank's seed and batches written to TRACE
    import training.train as loop
    from braindecode.samplers import GroupedBatchSampler

    seeds, epochs, set_seed, iterate = [], [], loop.set_seed, GroupedBatchSampler.__iter__
    loop.set_seed = lambda seed: (seeds.append(seed), set_seed(seed))[1]
    GroupedBatchSampler.__iter__ = lambda self: iter(epochs.append(list(iterate(self))) or epochs[-1])
    loop.main(sys.argv[1:])
    Path(os.environ["TRACE"], f"rank{os.environ['RANK']}.json").write_text(json.dumps({"seeds": seeds, "epochs": epochs}))
