"""apply_patches.sh applies every edit to a pristine reve_eeg checkout and is idempotent."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

RETRAIN = Path(__file__).resolve().parents[1]
FILES = ("src/train.py", "src/utils/data_loading.py", "src/utils/ddp_setup.py")
P12_UNDO = [  # patch 12 (new, old), as apply_patches.sh writes it
    ("    def _cut(masked, keep):  # PATCH 12: random extras go, never the dropout channels (was: the highest indices)\n"
     "        keep = np.array([], dtype=int) if keep is None else np.asarray(keep)\n"
     "        return np.concatenate([keep, np.random.permutation(np.setdiff1d(masked, keep))])[:num_masked_chans]\n\n", ""),
    ("    if dropout_ratio > 0:  # PATCH 12: a random part of the drawn neighbourhood, not its lowest indices\n"
     "        dropout_channels = np.random.permutation(spatial_masking(pos, dropout_ratio, dropout_ratio_radius))[: int(dropout_ratio * n_chans)]\n",
     "    if dropout_ratio > 0:\n"
     "        dropout_channels = spatial_masking(pos, dropout_ratio, dropout_ratio_radius)[: int(dropout_ratio * n_chans)]\n"),
    ("        _cut(spatial_masking(pos, masking_ratio, radius_spat_mask, dropout_channels), dropout_channels)\n"
     "        for _ in range(num_block_patches)\n",
     "        spatial_masking(pos, masking_ratio, radius_spat_mask, dropout_channels)[:num_masked_chans]\n"
     "        for _ in range(num_block_patches)\n"),
    ("    isolated_masks = [  # PATCH 12: the dropout channels stay hidden in the trailing patches too\n"
     "        _cut(spatial_masking(pos, masking_ratio, radius_spat_mask, dropout_channels), dropout_channels)\n"
     "        for _ in range(num_isolated_patches)\n",
     "    isolated_masks = [\n"
     "        spatial_masking(pos, masking_ratio, radius_spat_mask)[:num_masked_chans] for _ in range(num_isolated_patches)\n"),
]
P10_UPGRADE_UNDO = [  # patch 10's upgrade of 2026-12-01 (new, old)
    ('random.Random(f"{self.seed}-{self.epoch}")  # PATCH 10: per epoch, per seed (not seed + epoch)',
     "random.Random(self.seed + self.epoch)  # PATCH 10: per epoch, per seed"),
    ("epoch k depends on (seed, k) only", "epoch k depends on seed + k only"),
]


def unpatch(text: str, pairs) -> str:
    for new, old in pairs:
        text = text.replace(new, old)
    return text


@pytest.fixture
def pristine(reve_src, tmp_path):
    """Copy the three patched files from the checkout, then undo our edits to get the 06a7059 text."""
    root = tmp_path / "reve_eeg"
    for f in FILES:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(reve_src.parent / f, root / f)
    undo = {
        "src/utils/data_loading.py": [('            if len(index_data) > 1 and index_data[-1]["flag_reduce"] != index_data[-2]["flag_reduce"]:',
                                       '            if index_data[-1]["flag_reduce"] != index_data[-2]["flag_reduce"]:'),
                                      ("    # PATCH 11: the MAE lays tokens out channel-major, b (c h) e: channel c, patch t is token c * num_patches + t\n"
                                       "    masked_indices = (num_patches * mask + flat_indices).ravel()\n"
                                       "    unmasked_indices = (num_patches * unmask + flat_indices).ravel()\n",
                                       "    masked_indices = (n_chans * flat_indices + mask).ravel()\n"
                                       "    unmasked_indices = (n_chans * flat_indices + unmask).ravel()\n")],
        "src/train.py": [("    mae = accelerator.prepare(mae)  # PATCH 4: DDP-wrapped on >1 GPU; the MAE type check rejected it\n",
                          "    mae = ensure_type(accelerator.prepare(mae), MAE)\n"),
                         ('            if args.wandb.log and batch_idx % 100 == 0:  # PATCH 6: every 100 iterations, epoch as a fraction\n'
                          '                accelerator.log({"epoch": epoch + batch_idx / max(1, n_iter_per_train), "it": batch_idx,\n'
                          '                                 "loss_ema": loss_ema, "loss": loss_g, "lr": optimizer.param_groups[0]["lr"]})\n',
                          '            if args.wandb.log:\n'
                          '                accelerator.log({"epoch": epoch, "it": batch_idx, "loss_ema": loss_ema, "loss": loss_g})\n')],
        "src/utils/ddp_setup.py": [('        if args.wandb.offline:  # PATCH 5: offline only when asked, not for every lustre path\n',
                                    '        if "lustre" in args.data.path or args.wandb.offline:\n'),
                                   ('                "entity": args.wandb.entity,  # PATCH 5: was the literal "online" when not offline\n',
                                    '                "entity": args.wandb.entity if args.wandb.offline else "online",\n')],
    }
    for f, pairs in undo.items():
        p = root / f
        s = unpatch(p.read_text(), P12_UNDO + P10_UPGRADE_UNDO)
        for new, old in pairs:
            s = s.replace(new, old)
        if f == "src/utils/data_loading.py":  # strip patch 8: the dispatch lines and the appended block
            s = s.replace('    if str(args.data.path).rstrip("/").endswith(".zarr"):  # PATCH 8: the published Zarr corpus\n'
                          '        return _zarr_train_loader(args)\n', "")
            if "\n\n# ---- PATCH 8" in s:
                s = s[:s.index("\n\n# ---- PATCH 8")]
        if f == "src/utils/data_loading.py":  # patch 10 a-d back to REVE's unseeded sampler
            s = s.replace('    def __init__(self, dataset, batch_size, drop_last, n_gpu, mode="train", seed=None):\n'
                          '        self.seed, self.epoch = seed, 0  # PATCH 10: seeded, the shuffle is the same on every rank (set_epoch)\n',
                          '    def __init__(self, dataset, batch_size, drop_last, n_gpu, mode="train"):\n')
            s = s.replace('            rng = random if self.seed is None else random.Random(self.seed + self.epoch)  # PATCH 10: per epoch, per seed\n', "")
            s = s.replace('                group_indices = self.groups[c] if self.seed is None else list(self.groups[c])  # a copy: epoch k depends on seed + k only\n'
                          '                rng.shuffle(group_indices)\n',
                          '                group_indices = self.groups[c]\n                random.shuffle(group_indices)\n')
            s = s.replace('            rng.shuffle(indices)\n', '            random.shuffle(indices)\n')
            s = s.replace('    def set_epoch(self, epoch):  # PATCH 10: train.py calls it before each epoch, so a resumed run shuffles as a fresh one would\n'
                          '        self.epoch = epoch\n\n', "")
            s = s.replace('        seed=args.seed if train else None,  # PATCH 10\n', "")
        if f == "src/train.py" and "# PATCH 10" in s:  # patch 10 e-f back to REVE's unseeded loop
            a = s.index("    # PATCH 10: torch seeded per rank")
            s = s[:a] + s[s.index("\n", s.index('    accelerator.print(f"seed {args.seed} (torch: ', a)) + 1:]
            s = s.replace("        _bs = train_loader.batch_sampler  # PATCH 10: REVE's GroupedSampler, inside Accelerate's shard on >1 GPU\n"
                          '        getattr(_bs, "batch_sampler", _bs).set_epoch(epoch)\n', "")
        if f == "src/train.py" and "# PATCH 9" in s:  # patch 9 back to REVE's resume lines
            a, b = s.index("    first_epoch = 0\n"), s.index("    pbar = tqdm(range(first_epoch, args.trainer.epochs))\n")
            s = (s[:a] + '    if args.checkpointing.load_last_state:\n'
                 '        accelerator.load_state(pjoin(args.checkpointing.state_path, "last"))\n\n'
                 '    pbar = tqdm(range(args.trainer.epochs))\n' + s[b + len("    pbar = tqdm(range(first_epoch, args.trainer.epochs))\n"):])
        if f == "src/train.py":  # strip the patch 3 + 7 block (from the PATCH 3 line to the blank line after it)
            start = s.find("        if accelerator.is_main_process:  # PATCH 3")
            if start != -1:
                end = s.find("\n\n", start)
                s = s[:start] + s[end + 1:]
        p.write_text(s)
    return root


def run(root):
    return subprocess.run(["bash", str(RETRAIN / "patches" / "apply_patches.sh"), str(root)],
                          capture_output=True, text=True, env={"PYTHON": sys.executable, "PATH": "/usr/bin:/bin"})


def test_apply_then_noop(pristine):
    r = run(pristine)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("applied (") == 19 and "already" not in r.stdout and "upgrade" not in r.stdout, r.stdout
    train = (pristine / "src/train.py").read_text()
    assert "ensure_type(accelerator.prepare(mae), MAE)" not in train and all(f"PATCH {k}" in train for k in (3, 4, 6, 7, 9, 10))
    ddp = (pristine / "src/utils/ddp_setup.py").read_text()
    assert '"lustre" in args.data.path' not in ddp and 'else "online"' not in ddp
    dl = (pristine / "src/utils/data_loading.py").read_text()
    assert "len(index_data) > 1" in dl and "PATCH 8" in dl and dl.count("class ZarrEEGDataset") == 1
    assert dl.count("seed=args.seed") == 2 and "def set_epoch" in dl   # patch 10: both loaders seed the sampler
    assert dl.count("# PATCH 11") == 1 and "(n_chans * flat_indices + mask)" not in dl
    assert dl.count("# PATCH 12") == 3 and "[:num_masked_chans] for _ in range(num_isolated_patches)" not in dl
    r2 = run(pristine)
    assert r2.returncode == 0 and r2.stdout.count("already applied") == 19, r2.stdout


def _resume_epochs(train_text, state_dir, env=None, epochs=17, scheduler=None, saved=None):
    """Run the patched resume block of train.py (loss.csv read from the working directory) against a states folder,
    load_state restoring `saved` into `scheduler`; return the epochs the loop would run."""
    import os, textwrap
    from os.path import join as pjoin
    from types import SimpleNamespace as NS
    a = train_text.index("    first_epoch = 0\n")
    b = train_text.index("    pbar = tqdm(range(first_epoch, args.trainer.epochs))\n")
    block = textwrap.dedent(train_text[a:b]) + "pbar = list(range(first_epoch, args.trainer.epochs))\n"
    loaded = []

    def load_state(path):
        loaded.append(path)
        if saved is not None:
            scheduler.load_state_dict(saved)
    acc = NS(load_state=load_state, print=lambda *x: None)
    args = NS(checkpointing=NS(load_last_state=True, state_path=str(state_dir)), trainer=NS(epochs=epochs))
    old = dict(os.environ)
    os.environ.update(env or {})
    try:
        ns = {"os": os, "pjoin": pjoin, "accelerator": acc, "args": args, "scheduler": NS(scheduler=scheduler or NS())}
        exec(block, ns)
    finally:
        os.environ.clear(); os.environ.update(old)
    assert loaded == [pjoin(str(state_dir), "last")]
    return ns["pbar"]


def _states(root: Path, *epochs) -> Path:
    for d in [*(f"epoch_{k}" for k in epochs), "last"]:
        (root / "states" / d).mkdir(parents=True)
    return root / "states"


def _loss_csv(run_dir: Path, last_epoch: int) -> None:
    (run_dir / "loss.csv").write_text("epoch,loss_ema,iterations,seconds\n" + "".join(f"{k},0.12,7174,16000.0\n" for k in range(last_epoch + 1)))


def test_a_resumed_run_continues_after_its_last_saved_epoch(pristine, tmp_path, monkeypatch):
    """DeltaAI test 3292081 (2026-10-02): a resume looped from epoch 0 again, so it would have run 17 more epochs and
    overwritten the first part's snapshots. The next epoch follows loss.csv's last row, written once `last` is saved
    (upgrade 2026-12-01): a job cut while saving states/epoch_7 leaves epoch_7 on disk and `last` at epoch 6, and resumes
    at 7, not 8. A run without loss.csv (a copied state holding only `last`) starts at 0 or where REVE_START_EPOCH says."""
    run(pristine)
    train = (pristine / "src/train.py").read_text()
    states = _states(tmp_path, 5, 6, 7)
    monkeypatch.chdir(tmp_path)
    _loss_csv(tmp_path, 6)
    assert _resume_epochs(train, states) == list(range(7, 17))
    _loss_csv(tmp_path, 10)
    assert _resume_epochs(train, states) == list(range(11, 17))
    (tmp_path / "loss.csv").unlink()
    assert _resume_epochs(train, states) == list(range(0, 17))
    assert _resume_epochs(train, states, {"REVE_START_EPOCH": "11"}) == list(range(11, 17))


def _trapezoid(reve_src, n_iter: int, peak: float = 2.4e-4):
    """REVE's CyclicTrapezoidLR as get_lr_scheduler builds it for n_iter steps per epoch (configs/scheduler/trapezoid.yaml)."""
    import torch
    from utils.optim import CyclicTrapezoidLR
    w = int(0.1 * n_iter)
    return CyclicTrapezoidLR(torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=peak), w, n_iter - 2 * w, w, 1e-5, peak, 1e-6)


def test_a_resume_refuses_a_schedule_other_than_the_saved_one(pristine, reve_src, tmp_path, monkeypatch):
    """load_state restores the scheduler's cycle length and peak from the checkpoint, so a resume on 8 GPUs of a run
    saved on 16 (twice the steps per epoch) or with another LR kept the old schedule silently; the patched resume
    (upgrade of patch 9, 2026-12-01) stops and names both schedules."""
    run(pristine)
    train = (pristine / "src/train.py").read_text()
    states = _states(tmp_path, 6)
    monkeypatch.chdir(tmp_path)
    _loss_csv(tmp_path, 6)
    saved = _trapezoid(reve_src, 7174).state_dict()
    silent = _trapezoid(reve_src, 14348)
    silent.load_state_dict(saved)
    assert silent.steps_per_cycle == 7174  # what Accelerate's load_state does to the freshly built schedule
    assert _resume_epochs(train, states, scheduler=_trapezoid(reve_src, 7174), saved=saved) == list(range(7, 17))
    with pytest.raises(ValueError, match=r"\[7174, 0.00024\] differs from this launch's \[14348, 0.00024\]"):
        _resume_epochs(train, states, scheduler=_trapezoid(reve_src, 14348), saved=saved)
    with pytest.raises(ValueError, match=r"\[7174, 0.001\]: the GPU count"):
        _resume_epochs(train, states, scheduler=_trapezoid(reve_src, 7174, peak=1e-3), saved=saved)


def test_zarr_loader_replaced_not_duplicated_when_it_changes(pristine):
    """Editing zarr_loader.py and re-running on Expanse must leave one copy of the block, the new one."""
    run(pristine)
    dl = pristine / "src/utils/data_loading.py"
    dl.write_text(dl.read_text().replace("class _ZarrSamples:", "class _ZarrSamples:  # older version"))
    r = run(pristine)
    assert r.returncode == 0 and "patch 8b (Zarr loader): applied" in r.stdout, r.stdout
    s = dl.read_text()
    assert s.count("# ---- PATCH 8") == 1 and "older version" not in s


def _rank_seed(train_text: str, seed: int, rank: int):
    """Run train.py's seeding block for (seed, rank); return the torch seed, the first draws of torch, NumPy and Python's
    random, and the print."""
    import random, textwrap
    from types import SimpleNamespace as NS
    import numpy as np
    import torch
    a = train_text.index("    # PATCH 10: torch seeded per rank")
    b = train_text.index("\n", train_text.index('    accelerator.print(f"seed {args.seed} (torch: ', a)) + 1
    printed = []
    exec(textwrap.dedent(train_text[a:b]), {"args": NS(seed=seed), "accelerator": NS(process_index=rank, print=printed.append)})
    return torch.initial_seed(), (*torch.rand(3).tolist(), np.random.rand(), random.random()), printed


def test_train_seeds_torch_per_rank_from_the_config(pristine):
    """Patch 10: rank r seeds torch, NumPy and random with args.seed * 1000 + r (upgrade 2026-12-01; seed + r made seed 3's
    rank 0 replay seed 2's rank 1); DDP then broadcasts rank 0's weights; the print names the seed."""
    run(pristine)
    train = (pristine / "src/train.py").read_text()
    runs = {(seed, rank): _rank_seed(train, seed, rank) for seed, rank in ((2, 0), (2, 1), (3, 0), (42, 3))}
    assert {k: v[0] for k, v in runs.items()} == {(2, 0): 2000, (2, 1): 2001, (3, 0): 3000, (42, 3): 42003}
    assert len({v[1] for v in runs.values()}) == 4                       # four distinct streams
    assert _rank_seed(train, 2, 1)[1] == runs[(2, 1)][1]                 # the same (seed, rank), the same stream
    assert runs[(42, 3)][2] == ["seed 42 (torch: seed * 1000 + rank)"]
    assert 'getattr(_bs, "batch_sampler", _bs).set_epoch(epoch)' in train


def _hidden_grid(source: str, seed: int):
    """Run the source's create_block_masks with REVE's settings on the 19 standard 10-20 electrodes (19 x 11 tokens);
    return the indices and the hidden set read as the MAE reads it (b (c h) e: channel k // 11, patch k % 11)."""
    import mne
    import numpy as np
    import torch
    from scipy.spatial import KDTree
    ns = {"np": np, "torch": torch, "KDTree": KDTree}
    exec(source[source.index("def spatial_masking("):source.index("class EEGDataset(")], ns)
    ch_pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    pos = np.array([ch_pos[n] for n in "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2".split()])
    np.random.seed(seed)
    m, u = ns["create_block_masks"](19, 0.55, 0.03, 3, 11, pos, 0.1, 0.04)  # preprocessing/default.yaml
    grid = np.zeros(19 * 11, bool)
    grid[m.numpy()] = True
    return m.numpy(), u.numpy(), grid.reshape(19, 11)


def _blocks(grid) -> bool:
    """Patches 3b, 3b + 1, 3b + 2 hide the same 10 channels (int(0.55 * 19)): every hidden run in patches 0-8 is 3 long."""
    return all((grid[:, 3 * b:3 * b + 3] == grid[:, [3 * b]]).all() and grid[:, 3 * b].sum() == 10 for b in range(3))


def test_block_masks_hide_blocks_in_the_model_token_order(pristine):
    """Patch 11 (2026-11-30): unpatched, create_block_masks numbers token (patch t, channel c) t * 19 + c and the MAE
    reads it as channel k // 11, patch k % 11, so the blocks come out scrambled; patched, the same draws hide the same
    110 of 209 tokens at c * 11 + t, i.e. each block's electrodes over 3 consecutive patches. Patch 12 changes the draws
    (a random cut), not the blocks or the count."""
    dl = pristine / "src/utils/data_loading.py"
    before = [_hidden_grid(dl.read_text(), seed) for seed in range(5)]
    assert not any(_blocks(g) for _, _, g in before)  # the test catches the bug
    run(pristine)
    for seed, (m0, _, _) in enumerate(before):
        m, u, grid = _hidden_grid(unpatch(dl.read_text(), P12_UNDO), seed)  # patch 11 without 12: the same draws
        assert _blocks(grid)
        assert len(m) == 110 and len(u) == 99 and sorted([*m, *u]) == list(range(209))
        assert (m == (m0 % 19) * 11 + m0 // 19).all()  # the same draws, renumbered
        m, u, grid = _hidden_grid(dl.read_text(), seed)
        assert _blocks(grid) and len(m) == 110 and len(u) == 99


def _dropout_draws(source: str, pos, draws: int = 200, seeds=range(5)) -> list:
    """The source's create_block_masks with REVE's settings, `draws` draws for each NumPy seed: per draw the hidden and
    visible indices, the hidden grid (channel, patch; patch 11's layout) and the dropout channels, i.e. the hidden set
    every block draw starts from (spatial_masking's fourth argument)."""
    import numpy as np
    import torch
    from scipy.spatial import KDTree
    ns = {"np": np, "torch": torch, "KDTree": KDTree}
    exec(source[source.index("def spatial_masking("):source.index("class EEGDataset(")], ns)
    spatial_masking, starts, out = ns["spatial_masking"], [], []

    def spy(C, masking_ratio, radius, precomp_masked_indices=None):
        if precomp_masked_indices is not None:
            starts.append(precomp_masked_indices)
        return spatial_masking(C, masking_ratio, radius, precomp_masked_indices)
    ns["spatial_masking"] = spy
    n = len(pos)
    for seed in seeds:
        np.random.seed(seed)
        for _ in range(draws):
            starts.clear()
            m, u = ns["create_block_masks"](n, 0.55, 0.03, 3, 11, pos, 0.1, 0.04)  # preprocessing/default.yaml
            grid = np.zeros(n * 11, bool)
            grid[m.numpy()] = True
            out.append((m.numpy(), u.numpy(), grid.reshape(n, 11), starts[0]))
    return out


def test_block_masks_hide_dropped_channels_throughout_and_cut_at_random(pristine, reve_src):
    """Patch 12 (2026-12-01) on 129-channel EGI (E1-E128 and Cz at REVE's own positions; 80.6 % of v0's samples have
    125-129 channels), 1,000 draws. Before, the quota of int(0.55 * 129) = 70 channels was cut from the sorted draw, so
    the last channel, Cz, was hidden in 0.19 of its tokens (0.63 with a random cut), and no draw hid all its 12 dropout
    channels over the 11 patches (seen in patch 9 or 10, or cut from a block); after, every draw does, and the same 770
    of 1,419 tokens are hidden."""
    import json
    import numpy as np
    bank = json.loads((reve_src.parent / "hf/reve-positions/positions.json").read_text())
    pos = np.array([bank[n] for n in [f"E{i}" for i in range(1, 129)] + ["Cz"]], dtype=np.float32)
    dl = pristine / "src/utils/data_loading.py"
    run(pristine)
    for after, source in ((False, unpatch(dl.read_text(), P12_UNDO)), (True, dl.read_text())):
        draws = _dropout_draws(source, pos)
        assert all(len(d) == 12 and len(m) == 770 and len(u) == 649 for m, u, _, d in draws)
        assert all(sorted([*m, *u]) == list(range(1419)) for m, u, _, _ in draws[:50])
        throughout = [grid[d].all() for _, _, grid, d in draws]
        last = np.mean([grid[-1].mean() for _, _, grid, _ in draws])
        assert (all(throughout) and 0.55 < last < 0.7) if after else (not any(throughout) and last < 0.25), (after, last)
