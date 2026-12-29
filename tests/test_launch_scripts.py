"""download.sh and pretrain.sh, the two scripts of the pretraining tutorial: the commands they compose, what they
refuse, and that neither is tied to one cluster. Every external program is a stub on PATH that records its arguments."""

import os
import re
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
        LOG.with_suffix(".threads").write_text(f"{os.environ.get('OMP_NUM_THREADS')} {os.environ.get('OPENBLAS_NUM_THREADS')}")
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


def test_download_caps_the_maths_threads_unless_set(tmp_path, stubs):
    threads = stubs[1].with_suffix(".threads")
    run("download.sh", [str(tmp_path / "data")], {}, stubs)
    assert threads.read_text() == "1 1"
    run("download.sh", [str(tmp_path / "data")], {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "2"}, stubs)
    assert threads.read_text() == "4 2"


def test_download_refuses_without_a_directory(stubs):
    r = run("download.sh", [], {"ACCEPT_LICENCES": "1"}, stubs)
    assert r.returncode != 0 and "usage" in r.stderr and not stubs[1].exists()


def launch_line(log: Path) -> str:
    lines = [c for c in log.read_text().splitlines() if c.startswith("accelerate launch")]
    assert len(lines) == 1
    return lines[0]


def test_pretrain_on_one_machine_uses_its_gpus_and_the_baselines_config(tmp_path, stubs):
    r = run("pretrain.sh", [], {"DATA": "/d/eegdash-corpus-reve-v0.zarr", "CKPT": str(tmp_path / "ckpt")}, stubs)
    assert r.returncode == 0, r.stderr
    assert launch_line(stubs[1]) == ("accelerate launch --num_processes 4 --num_machines 1 --multi_gpu -m training.train "
                                     "--config configs/reve-base.yaml data.path=/d/eegdash-corpus-reve-v0.zarr "
                                     f"out={tmp_path}/ckpt run=run seed=1")


def test_pretrain_with_one_gpu_launches_one_process(tmp_path, stubs):
    r = run("pretrain.sh", [], {"DATA": "/d/x.zarr", "CKPT": str(tmp_path / "ckpt"), "GPUS": "1"}, stubs)
    assert r.returncode == 0, r.stderr
    line = launch_line(stubs[1])
    assert "--num_processes 1 --num_machines 1 -m" in line and "--multi_gpu" not in line


def test_pretrain_on_several_machines_passes_the_rendezvous_and_the_overrides(tmp_path, stubs):
    env = {"DATA": "/d/x.zarr", "CKPT": str(tmp_path / "ckpt"), "NNODES": "4"}
    for missing in ({"NODE_RANK": "2"}, {"MAIN_HOST": "n01"}):
        r = run("pretrain.sh", [], {**env, **missing}, stubs)
        assert r.returncode != 0 and "several machines" in r.stderr and not stubs[1].exists()
    r = run("pretrain.sh", ["trainer.mixed_precision=bf16", "data.num_workers=16"],
            {**env, "NODE_RANK": "2", "MAIN_HOST": "n01", "SEED": "3"}, stubs)
    assert r.returncode == 0, r.stderr
    line = launch_line(stubs[1])
    assert "--num_processes 16 --num_machines 4 --multi_gpu --machine_rank 2 --main_process_ip n01 --main_process_port 29500 -m" in line
    assert line.endswith("run=run seed=3 trainer.mixed_precision=bf16 data.num_workers=16")


def test_slurm_example_runs_pretrain_once_per_machine_with_its_index(tmp_path, stubs):
    """pretrain.sbatch outside Slurm, with srun and scontrol stubbed: srun runs its command once per node with that
    node's SLURM_NODEID, as Slurm does with one task per node."""
    bin_dir, log = stubs
    (bin_dir / "scontrol").write_text('#!/bin/bash\nprintf "n01\\nn02\\n"\n')
    (bin_dir / "srun").write_text('#!/bin/bash\necho "srun $*" >> "$FAKE_LOG"\nwhile [[ $1 == --* ]]; do shift; done\nfor i in $(seq 0 $((SLURM_NNODES - 1))); do SLURM_NODEID=$i "$@"; done\n')
    for f in ("scontrol", "srun"):
        (bin_dir / f).chmod(0o755)
    env = {"DATA": "/d/x.zarr", "CKPT": str(tmp_path / "ckpt"), "SLURM_NNODES": "2", "SLURM_JOB_NODELIST": "n[01-02]",
           "SLURM_SUBMIT_DIR": str(REPO), "SLURM_GPUS_ON_NODE": "4", "SLURM_CPUS_PER_TASK": "32"}
    r = run("pretrain.sbatch", ["data.num_workers=16"], env, stubs)
    assert r.returncode == 0, r.stderr
    lines = [c for c in log.read_text().splitlines() if c.startswith("accelerate launch")]
    assert log.read_text().startswith("srun --ntasks-per-node=1 --cpus-per-task=32 bash -c")  # srun 22.05+ does not inherit it
    assert [re.search(r"--machine_rank (\d)", c).group(1) for c in lines] == ["0", "1"]
    assert all("--num_processes 8 --num_machines 2 --multi_gpu" in c and "--main_process_ip n01" in c
               and c.endswith("run=run seed=1 data.num_workers=16") for c in lines)
    assert run("pretrain.sbatch", [], {k: v for k, v in env.items() if k != "DATA"}, stubs).returncode != 0


def test_pretrain_refuses_a_missing_store_or_checkpoint_directory(tmp_path, stubs):
    for env in ({"CKPT": "/c"}, {"DATA": "/d/x.zarr"}):
        r = run("pretrain.sh", [], env, stubs)
        assert r.returncode != 0 and ("set DATA" in r.stderr or "set CKPT" in r.stderr) and not stubs[1].exists()


def test_neither_script_is_tied_to_a_scheduler_or_a_site():
    """The tutorial must run on a workstation or any cluster: no scheduler directive, no account, no site path."""
    for name in ("download.sh", "pretrain.sh"):
        text = (REPO / name).read_text()
        assert not re.search(r"#SBATCH|\bsrun\b|\bsbatch\b|\bqsub\b|SLURM_|--account|--partition|/expanse|/work/hdd", text), name


def pins(name: str) -> dict:
    lines = [ln.strip() for ln in (REPO / name).read_text().splitlines() if "==" in ln and not ln.startswith("#")]
    return {ln.split("==")[0].lower().replace("_", "-"): ln.split("==")[1].split("+")[0] for ln in lines}


def test_the_training_requirements_share_the_full_environments_pins():
    """requirements-training.txt (the braindecode route): every package requirements.txt also pins at its version."""
    short, full = pins("requirements-training.txt"), pins("requirements.txt")
    assert {"torch", "accelerate", "torch-optimi", "zarr"} <= set(short)
    assert {k: full[k] for k in short if k in full} == {k: v for k, v in short.items() if k in full}
