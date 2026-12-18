"""download.sh and pretrain.sh, the two scripts of the pretraining tutorial: the commands they compose, what they
refuse, and that neither is tied to one cluster. Every external program is a stub on PATH that records its arguments."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


FAKE_EEGDASH = '''"""Stand-in for eegdash: records each call and, as EEGDash does, refuses without accept_licences=True."""
import os
from pathlib import Path

LOG = Path(os.environ["FAKE_LOG"])
TERMS = "This download holds 78 datasets, each under its own licence: CC0-1.0 (52).\\nPass accept_licences=True to accept these terms and download."


class LicenceTermsNotAccepted(RuntimeError):
    pass


class Report:
    downloaded, skipped = 2, 1


class EEGDashCorpus:
    @classmethod
    def from_server(cls, corpus_id):
        with LOG.open("a") as f:
            f.write(f"from_server {corpus_id}\\n")
        return cls()

    def download_zarr(self, dest, *, accept_licences=False, verify="size", n_jobs=8):
        with LOG.open("a") as f:
            f.write(f"download_zarr {dest} accept_licences={accept_licences} verify={verify} n_jobs={n_jobs}\\n")
        if accept_licences is not True:
            raise LicenceTermsNotAccepted(TERMS)
        return Report()
'''


@pytest.fixture
def stubs(tmp_path):
    """A bin/ of stand-ins (accelerate, nvidia-smi, python with a fake eegdash) that log their calls to calls.log."""
    bin_dir, log = tmp_path / "bin", tmp_path / "calls.log"
    bin_dir.mkdir()
    (bin_dir / "accelerate").write_text(f'#!/bin/bash\necho "accelerate $*" >> "{log}"\n')
    (bin_dir / "nvidia-smi").write_text('#!/bin/bash\nfor i in 0 1 2 3; do echo "GPU $i: stub"; done\n')
    (bin_dir / "python").write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    fake = tmp_path / "fake" / "eegdash"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text(FAKE_EEGDASH)
    (fake / "corpus.py").write_text("from eegdash import LicenceTermsNotAccepted\n")
    return bin_dir, log


def run(script: str, args: list[str], env_extra: dict, stubs) -> subprocess.CompletedProcess:
    bin_dir, log = stubs
    keep = {k: v for k, v in os.environ.items() if k in ("HOME", "TMPDIR", "LANG")}
    fake = {"PYTHONPATH": str(bin_dir.parent / "fake"), "FAKE_LOG": str(log)}
    env = {**keep, "PATH": f"{bin_dir}:/usr/bin:/bin:/sbin:/usr/sbin", **fake, **env_extra}
    return subprocess.run(["bash", str(REPO / script), *args], capture_output=True, text=True, env=env)


def patched_checkout(tmp_path: Path) -> Path:
    """A folder that looks like a patched reve_eeg checkout to pretrain.sh (the marker patch 8 leaves)."""
    reve = tmp_path / "reve_eeg"
    (reve / "src" / "utils").mkdir(parents=True)
    (reve / "src" / "utils" / "data_loading.py").write_text("    return _zarr_train_loader(args)  # PATCH 8\n")
    return reve


def test_download_prints_the_licence_terms_and_downloads_nothing_until_accepted(tmp_path, stubs):
    r = run("download.sh", [str(tmp_path / "data")], {}, stubs)
    assert r.returncode != 0 and "DATA=" not in r.stdout
    assert "each under its own licence" in r.stderr
    assert r.stderr.strip().splitlines()[-1] == f"To accept them and download: ACCEPT_LICENCES=1 bash download.sh {tmp_path}/data"
    assert stubs[1].read_text().splitlines()[-1].endswith("accept_licences=False verify=size n_jobs=8")
    for other in ("yes", "true"):  # only 1 accepts
        assert run("download.sh", [str(tmp_path / "data")], {"ACCEPT_LICENCES": other}, stubs).returncode != 0


def test_download_with_acceptance_fetches_the_store_and_prints_the_path(tmp_path, stubs):
    r = run("download.sh", [str(tmp_path / "data")], {"ACCEPT_LICENCES": "1"}, stubs)
    assert r.returncode == 0, r.stderr
    assert stubs[1].read_text().splitlines() == [
        "from_server eegdash-corpus-reve-v0",
        f"download_zarr {tmp_path}/data/eegdash-corpus-reve-v0 accept_licences=True verify=size n_jobs=8"]
    assert "2 files downloaded, 1 already there" in r.stdout
    assert r.stdout.strip().splitlines()[-1] == f"DATA={tmp_path}/data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr"


def test_download_passes_the_check_and_the_parallel_files(tmp_path, stubs):
    r = run("download.sh", [str(tmp_path / "data")], {"ACCEPT_LICENCES": "1", "VERIFY": "hash", "JOBS": "32"}, stubs)
    assert r.returncode == 0, r.stderr
    assert stubs[1].read_text().splitlines()[-1].endswith("accept_licences=True verify=hash n_jobs=32")


def test_download_refuses_without_a_directory(stubs):
    r = run("download.sh", [], {"ACCEPT_LICENCES": "1"}, stubs)
    assert r.returncode != 0 and "usage" in r.stderr and not stubs[1].exists()


def launch_line(log: Path) -> str:
    lines = [c for c in log.read_text().splitlines() if c.startswith("accelerate launch")]
    assert len(lines) == 1
    return lines[0]


def test_pretrain_on_one_machine_uses_its_gpus_and_the_baselines_settings(tmp_path, stubs):
    env = {"DATA": "/d/eegdash-corpus-reve-v0.zarr", "CKPT": str(tmp_path / "ckpt"), "REVE_EEG": str(patched_checkout(tmp_path))}
    r = run("pretrain.sh", [], env, stubs)
    assert r.returncode == 0, r.stderr
    line = launch_line(stubs[1])
    assert "--num_processes 4 --num_machines 1 " in line and "--machine_rank" not in line
    assert "--multi_gpu" in line  # stated on one machine too: a saved `accelerate config` may say one GPU
    for setting in ("encoder=base", "data.path=/d/eegdash-corpus-reve-v0.zarr", "trainer.epochs=17", "trainer.batch_size=300",
                    "trainer.lr=2.4e-4", "optimizer.betas=[0.9,0.95]", "seed=1", "name=reve-base-reve-v0-seed1", "checkpointing.load_last_state=False"):
        assert setting in line, setting


def test_pretrain_with_one_gpu_launches_one_process(tmp_path, stubs):
    env = {"DATA": "/d/x.zarr", "CKPT": str(tmp_path / "ckpt"), "REVE_EEG": str(patched_checkout(tmp_path)), "GPUS": "1"}
    r = run("pretrain.sh", [], env, stubs)
    assert r.returncode == 0, r.stderr
    line = launch_line(stubs[1])
    assert "--num_processes 1 --num_machines 1 " in line and "--multi_gpu" not in line


def test_pretrain_on_several_machines_passes_the_rendezvous(tmp_path, stubs):
    env = {"DATA": "/d/x.zarr", "CKPT": str(tmp_path / "ckpt"), "REVE_EEG": str(patched_checkout(tmp_path)), "NNODES": "4"}
    for missing in ({"NODE_RANK": "2"}, {"MAIN_HOST": "n01"}):
        r = run("pretrain.sh", [], {**env, **missing}, stubs)
        assert r.returncode != 0 and "several machines" in r.stderr and not stubs[1].exists()
    r = run("pretrain.sh", [], {**env, "NODE_RANK": "2", "MAIN_HOST": "n01", "SEED": "3"}, stubs)
    assert r.returncode == 0, r.stderr
    line = launch_line(stubs[1])
    assert "--num_processes 16 --num_machines 4 " in line and "--multi_gpu" in line
    assert "--machine_rank 2 --main_process_ip n01 --main_process_port 29500" in line
    assert "trainer.n_nodes=4" in line and "seed=3" in line and "name=reve-base-reve-v0-seed3" in line


def test_pretrain_resumes_a_run_that_saved_a_state(tmp_path, stubs):
    ckpt = tmp_path / "ckpt"
    (ckpt / "states" / "reve-base-reve-v0-seed1" / "last").mkdir(parents=True)
    env = {"DATA": "/d/x.zarr", "CKPT": str(ckpt), "REVE_EEG": str(patched_checkout(tmp_path))}
    assert run("pretrain.sh", [], env, stubs).returncode == 0
    assert "checkpointing.load_last_state=True" in launch_line(stubs[1])


def test_pretrain_finds_reve_eeg_beside_the_repository(tmp_path, stubs):
    """The Quick start clones reve_eeg next to this repository, not into the home directory (small on clusters)."""
    repo = tmp_path / "work" / "eegdash-corpus"
    repo.mkdir(parents=True)
    shutil.copy(REPO / "pretrain.sh", repo / "pretrain.sh")
    (repo / "train.sh").write_text(f'#!/bin/bash\necho "train REVE_EEG=$REVE_EEG" >> "{stubs[1]}"\n')
    reve = patched_checkout(tmp_path / "work")
    env = {"DATA": "/d/x.zarr", "CKPT": str(tmp_path / "ckpt"), "PATH": f"{stubs[0]}:/usr/bin:/bin"}
    r = subprocess.run(["bash", str(repo / "pretrain.sh")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert stubs[1].read_text().strip() == f"train REVE_EEG={reve}"


def test_pretrain_refuses_a_missing_store_and_an_unpatched_checkout(tmp_path, stubs):
    reve = patched_checkout(tmp_path)
    assert run("pretrain.sh", [], {"CKPT": "/c", "REVE_EEG": str(reve)}, stubs).returncode != 0
    (reve / "src" / "utils" / "data_loading.py").write_text("# as cloned\n")
    r = run("pretrain.sh", [], {"DATA": "/d/x.zarr", "CKPT": "/c", "REVE_EEG": str(reve)}, stubs)
    assert r.returncode == 1 and "apply_patches.sh" in r.stderr and not stubs[1].exists()


def test_neither_script_is_tied_to_a_scheduler_or_a_site():
    """The tutorial must run on a workstation or any cluster: no scheduler directive, no account, no site path."""
    for name in ("download.sh", "pretrain.sh"):
        text = (REPO / name).read_text()
        assert not re.search(r"#SBATCH|\bsrun\b|\bsbatch\b|\bqsub\b|SLURM_|--account|--partition|/expanse|/work/hdd", text), name


def pins(name: str) -> dict:
    lines = [ln.strip() for ln in (REPO / name).read_text().splitlines() if "==" in ln and not ln.startswith("#")]
    return {ln.split("==")[0].lower().replace("_", "-"): ln.split("==")[1].split("+")[0] for ln in lines}


def test_the_short_requirements_are_the_full_environments_pins():
    short, full = pins("requirements-pretraining.txt"), pins("requirements.txt")
    assert {"torch", "zarr", "accelerate", "hydra-core", "transformers", "huggingface-hub"} <= set(short)
    assert {k: full.get(k) for k in short} == short
    assert short["torch"] == full["torchaudio"] == "2.10.0"   # the baseline's torch, built for CUDA 12.6


def test_the_training_requirements_share_the_full_environments_pins():
    """requirements-training.txt (the braindecode route): every package requirements.txt also pins at its version."""
    short, full = pins("requirements-training.txt"), pins("requirements.txt")
    assert {"torch", "accelerate", "torch-optimi", "zarr"} <= set(short)
    assert {k: full[k] for k in short if k in full} == {k: v for k, v in short.items() if k in full}
