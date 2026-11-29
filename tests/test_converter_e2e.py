"""End to end, offline: synthetic BIDS dataset -> EEGDash local discovery -> converter -> REVE loader batch."""

import csv
import json
import warnings

import mne
import numpy as np
import pytest
from mne_bids import BIDSPath, write_raw_bids

from eegdash_to_reve import Bank, convert_shard

DSID = "ds999901"
CH = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


def make_bids(root, runs):
    """runs: list of (subject, run, seconds). 250 Hz, 19 EEG (mixed-case 10-20 names) + EOG + one unknown name."""
    rng = np.random.default_rng(0)
    for subject, run, seconds in runs:
        names, types = CH + ["EOG1", "XX7"], ["eeg"] * len(CH) + ["eog", "eeg"]
        info = mne.create_info(names, 250.0, types)
        data = rng.normal(0, 20e-6, (len(names), int(250 * seconds)))
        raw = mne.io.RawArray(data, info, verbose="ERROR")
        raw.set_meas_date(0)
        bp = BIDSPath(root=root, subject=subject, task="rest", run=run, datatype="eeg")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            write_raw_bids(raw, bp, format="BrainVision", allow_preload=True, overwrite=True, verbose="ERROR")


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    make_bids(cache / DSID, [("01", "01", 40), ("01", "02", 30), ("02", "01", 25), ("02", "02", 6)])  # last one is < 10 s
    return cache


@pytest.fixture(scope="module")
def bank():
    xyz = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    names = [n for n in CH if n in xyz] + ["CZ", "biosemi128_A1"]
    pos = np.array([xyz[n] for n in CH] + [xyz["Cz"], [0, 0, 0.095]], dtype=np.float32)
    return Bank(names, pos)


def test_second_run_is_noop_when_done(cache, bank, tmp_path, scripts_on_path):
    out = tmp_path / "part"
    convert_shard(DSID, ["02"], cache, out, offline=True, bank=bank)
    marker = (out / "_DONE").read_text()
    convert_shard(DSID, ["02"], cache, out, offline=True, bank=bank)  # _DONE present -> skipped
    assert (out / "_DONE").read_text() == marker
    with pytest.raises(ValueError, match="different recipe or dataset selection"):
        convert_shard(DSID, ["01"], cache, out, bank=bank)
    unchanged = Bank(bank.names, bank.xyz.copy())
    assert convert_shard(DSID, ["02"], cache, out, bank=unchanged)["position_bank_sha256"] == bank.fingerprint()
    unchanged.xyz[0, 0] += 0.001
    with pytest.raises(ValueError, match="different or unrecorded electrode bank"):
        convert_shard(DSID, ["02"], cache, out, bank=unchanged)
    assert (out / "_DONE").read_text() == marker


@pytest.mark.parametrize("dataset", ["ds004362", "on004362"])
def test_held_out_refused(cache, bank, tmp_path, dataset):
    with pytest.raises(SystemExit, match="evaluation set"):
        convert_shard(dataset, None, cache, tmp_path / "x", bank=bank)


def test_bids_root_reads_a_tree_eegdash_does_not_carry(cache, bank, tmp_path):
    """--bids-root (I-CARE): the same tree read directly gives byte-identical samples to the EEGDash path, full
    relative paths in the manifest, and only the shard's subjects are opened."""
    import zarr

    via_eegdash = convert_shard(DSID, ["01"], cache, tmp_path / "a", bank=bank)
    direct = convert_shard("i-care", ["01"], tmp_path / "unused", tmp_path / "b", bank=bank,
                           bids_root=cache / DSID)
    assert direct["n_records_seen"] == 2 and direct["n_sessions"] == via_eegdash["n_sessions"] == 2
    a = zarr.open_group(tmp_path / "a/samples.zarr", mode="r")["0"]
    b = zarr.open_group(tmp_path / "b/samples.zarr", mode="r")["0"]
    for key in ("data", "session", "stats", "positions"):
        assert np.array_equal(a[key][:], b[key][:]), key
    assert b.attrs["dataset"] == "i-care" and b.attrs["channels"] == a.attrs["channels"]
    files = [r["file"] for r in csv.DictReader(open(tmp_path / "b/manifest_part.csv"))]
    assert files == ["sub-01/eeg/sub-01_task-rest_run-01_eeg.vhdr", "sub-01/eeg/sub-01_task-rest_run-02_eeg.vhdr"]
    meta = next(csv.DictReader(open(tmp_path / "b/manifest_part.csv")))
    assert (meta["subject"], meta["run"], meta["task"]) == ("01", "01", "rest")


def test_bids_root_behind_a_symlink_keeps_full_paths(cache, bank, tmp_path):
    """EEGDash recorded bare file names behind a symlinked root (2026-09-24); the direct reader must not."""

    (tmp_path / "link").symlink_to(cache / DSID)
    convert_shard("i-care", ["02"], tmp_path, tmp_path / "c", bank=bank, bids_root=tmp_path / "link")
    files = [r["file"] for r in csv.DictReader(open(tmp_path / "c/manifest_part.csv"))]
    assert files == ["sub-02/eeg/sub-02_task-rest_run-01_eeg.vhdr"]      # run-02 is < 10 s and skipped


TSV_DSID = "ds999902"
XX7_TRUE = "Oz"   # where the fixture's unknown channel XX7 really sits: a standard_1005 position the bank lacks


@pytest.fixture(scope="module")
def cache_tsv(tmp_path_factory):
    """Two subjects; sub-01 ships an electrodes.tsv (millimetres, rotated, shifted) that also places XX7."""
    from scipy.spatial.transform import Rotation

    cache = tmp_path_factory.mktemp("cache_tsv")
    make_bids(cache / TSV_DSID, [("01", "01", 30), ("02", "01", 30)])
    ch_pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    r = Rotation.from_euler("zyx", [30, -10, 5], degrees=True)
    rows = ["name\tx\ty\tz"] + [f"{n}\t" + "\t".join(f"{v:.3f}" for v in r.apply(ch_pos[m]) * 1000 + [3, -8, 20])
                                for n, m in [(c, c) for c in CH] + [("XX7", XX7_TRUE)]]
    eeg = cache / TSV_DSID / "sub-01" / "eeg"
    (eeg / "sub-01_electrodes.tsv").write_text("\n".join(rows) + "\n")
    (eeg / "sub-01_coordsystem.json").write_text(json.dumps({"EEGCoordinateSystem": "CapTrak", "EEGCoordinateUnits": "mm"}))
    return cache


def test_electrodes_tsv_places_a_channel_the_bank_lacks(cache_tsv, bank, tmp_path):
    """Only the subject with an electrodes.tsv keeps XX7 after alignment."""
    import zarr

    truth = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"][XX7_TRUE]
    s = convert_shard(TSV_DSID, None, cache_tsv, tmp_path / "part", bank=bank)
    assert s["channels_aligned_from_dataset"] == {"XX7": 1} and s["channels_dropped_no_position"] == {"XX7": 1}
    assert s["n_big_recordings"] == 2
    with (tmp_path / "part/manifest_part.csv").open() as file:
        man = {row["subject"]: row for row in csv.DictReader(file)}
    assert (man["01"]["n_positions_aligned"], man["02"]["n_positions_aligned"]) == ("1", "0")
    root = zarr.open_group(tmp_path / "part/samples.zarr", mode="r")
    g = root[man["01"]["big_recording_index"]]
    names = g.attrs["channels"]
    assert names == sorted(CH + ["XX7"])
    assert np.linalg.norm(g["positions"][names.index("XX7")] - truth) < 1e-3


def test_failed_conversion_is_retryable(cache, bank, tmp_path, monkeypatch):
    import eegdash_to_reve as converter

    out = tmp_path / "part"
    with monkeypatch.context() as scope:
        scope.setattr(converter, "preprocess_recording", lambda *a, **kw: converter.Skipped("test"))
        with pytest.raises(ValueError, match="no session"):
            convert_shard(DSID, ["01"], cache, out, bank=bank)
    assert not out.exists() and not list(tmp_path.glob(".convert-*"))
    assert convert_shard(DSID, ["01"], cache, out, bank=bank)["n_samples"] == 5


def test_conversion_uses_the_verified_local_file_list(cache, bank, tmp_path):
    from eegdash.corpus import EEGDashCorpus, write_file_list

    dataset = "demo-1.0"
    root = tmp_path / dataset
    root.symlink_to(cache / DSID, target_is_directory=True)
    listing = tmp_path / f"{dataset}.files.csv"
    write_file_list(root, listing)
    lines = listing.read_text().splitlines()
    listing.write_text("\n".join(line for line in lines if not line.startswith("sub-02/")) + "\n")
    assert EEGDashCorpus(dataset, cache_dir=tmp_path).verify(level="hash").ok
    out = tmp_path / "part"
    summary = convert_shard(dataset, None, tmp_path, out, bank=bank)
    assert summary["n_samples"] == 5 and summary["skipped_by_reason"] == {"outside_raw_file_list": 2}
    with (out / "manifest_part.csv").open() as file:
        assert {row["subject"] for row in csv.DictReader(file)} == {"01"}
