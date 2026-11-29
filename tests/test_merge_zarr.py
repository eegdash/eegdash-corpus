"""merge_parts.py on Zarr parts: one corpus store with the same guarantees as the memmap merge."""

import csv
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest
import zarr

from eegdash_to_reve import WINDOW, Bank, Prepared, ZarrGroupWriter
import merge_parts as mp
from merge_parts import main as merge_main, merge_parts, relabel


def merge(parts, out, **kw):
    return merge_parts(sorted(parts.iterdir()), out, **{"name": "eegdash-corpus-v0", **kw}).to_dict()

META = dict(subject="01", session="", run="1", task="x")
NAMES = ["C3", "C4", "Cz", "Fz", "Pz"]


def out_dir(tmp_path):
    return tmp_path / "zarr"


def out_store(tmp_path):
    return out_dir(tmp_path) / "eegdash-corpus-v0/eegdash-corpus-v0.zarr"


@pytest.fixture
def bank():
    return Bank(NAMES, np.arange(15, dtype=np.float32).reshape(5, 3) / 100)


def prep(names, T, seed):
    rng = np.random.default_rng(seed)
    return Prepared(rng.normal(0, 20, (T, len(names))).astype("<f4"), sorted(names), [], 500.0)


def make_part(parts, name, dataset, bank, sessions, writer=ZarrGroupWriter):
    """A finished part: sessions is a list of (channels, timesteps)."""
    w = writer(parts / name, dataset, bank)
    for k, (chans, T) in enumerate(sessions):
        w.append(prep(chans, T, seed=hash((name, k)) % 2**32), f"{dataset}/sub-01/r{k}", META)
    w.finalize({"dataset": dataset})                   # convert_shard's summary starts with the id
    return parts / name


@pytest.fixture
def two_parts(tmp_path, bank):
    parts = tmp_path / "parts"
    make_part(parts, "dsA_000", "dsA", bank, [(["C3", "C4"], 5000), (["Cz", "Fz", "Pz"], 4500), (["C3", "C4"], 6001)])
    make_part(parts, "dsB_000", "dsB", bank, [(["C3", "Cz"], 9000)])
    return parts


def open_part(parts, name, bucket):
    return zarr.open_group(parts / name / "samples.zarr", mode="r")[str(bucket)]


def test_buckets_renumbered_in_shard_order_and_data_unchanged(tmp_path, two_parts):
    info = merge(two_parts, out_dir(tmp_path))
    root = zarr.open_group(out_store(tmp_path), mode="r")
    sources = [("dsA_000", 0), ("dsA_000", 1), ("dsB_000", 0)]
    assert sorted(int(k) for k, _ in root.groups()) == [0, 1, 2]
    for new, (shard, old) in enumerate(sources):
        g, src = root[str(new)], open_part(two_parts, shard, old)
        for key in ("data", "session", "stats", "positions"):
            assert np.array_equal(g[key][:], src[key][:]), (new, key)
        assert g.attrs["source_shard"] == shard and g.attrs["bucket"] == new
        assert g.attrs["sessions"] == src.attrs["sessions"]
    assert info["n_buckets"] == 3 and info["datasets"] == ["dsA", "dsB"]
    assert root.attrs["n_samples"] == info["n_samples"] == sum(root[str(i)]["data"].shape[0] for i in range(3))
    assert root.attrs["window"] == WINDOW and root.attrs["format"] == "reve-samples"


def test_chunks_are_hard_linked_and_parts_left_untouched(tmp_path, two_parts):
    """Merging must not copy the corpus (tens of TB on Lustre) nor edit the shards it came from."""
    before = (two_parts / "dsB_000/samples.zarr/0/zarr.json").read_bytes()
    merge(two_parts, out_dir(tmp_path))
    chunk_files = [os.path.join(d, f) for d, _, fs in os.walk(out_store(tmp_path) / "2/data") for f in fs
                   if f != "zarr.json"]
    assert chunk_files and all(os.stat(f).st_nlink == 2 for f in chunk_files)
    assert os.stat(out_store(tmp_path) / "2/zarr.json").st_nlink == 1
    assert (two_parts / "dsB_000/samples.zarr/0/zarr.json").read_bytes() == before


def test_side_files(tmp_path, two_parts):
    merge(two_parts, out_dir(tmp_path))
    with open(out_store(tmp_path).parent / "eegdash-corpus-v0-buckets.csv") as f:
        buckets = list(csv.DictReader(f))
    assert [(b["bucket"], b["dataset"], b["shard"]) for b in buckets] == [
        ("0", "dsA", "dsA_000"), ("1", "dsA", "dsA_000"), ("2", "dsB", "dsB_000")]
    with open(out_store(tmp_path).parent / "eegdash-corpus-v0-manifest.csv") as f:
        manifest = list(csv.DictReader(f))
    assert [m["big_recording_index"] for m in manifest] == ["0", "1", "0", "2"]


def test_rerun_leaves_the_release_intact(tmp_path, two_parts):
    merge(two_parts, out_dir(tmp_path))
    before = snapshot(out_store(tmp_path).parent)
    with pytest.raises(ValueError, match="choose a new release name"):
        merge(two_parts, out_dir(tmp_path))
    assert snapshot(out_store(tmp_path).parent) == before


def test_refuses_held_out_dataset(tmp_path, two_parts, bank):
    make_part(two_parts, "ds004362_000", "ds004362", bank, [(["C3", "C4"], 5000)])
    with pytest.raises(ValueError, match="benchmark source"):
        merge(two_parts, out_dir(tmp_path))
    assert not (out_store(tmp_path)).exists()


def test_refuses_damaged_part(tmp_path, two_parts):
    """A session record that disagrees with the stored samples is what two concurrent writers leave behind."""
    g = zarr.open_group(two_parts / "dsB_000/samples.zarr", mode="r+")["0"]
    sessions = g.attrs["sessions"]
    sessions[0]["n_samples"] += 1
    g.attrs["sessions"] = sessions
    with pytest.raises(ValueError, match="damaged"):
        merge(two_parts, out_dir(tmp_path))


def test_refuses_incomplete_part(tmp_path, two_parts):
    (two_parts / "dsB_000/_DONE").unlink()
    with pytest.raises(ValueError, match="without _DONE"):
        merge(two_parts, out_dir(tmp_path))
    assert not out_store(tmp_path).exists()


def test_store_holds_only_zarr_and_side_files_sit_beside_it(tmp_path, two_parts):
    """Zarr warns about any foreign file in a store, so the manifest and report go beside it, named after it."""
    merge(two_parts, out_dir(tmp_path))
    assert {p.name for p in out_store(tmp_path).iterdir()} == {"zarr.json", "0", "1", "2"}
    assert {p.name for p in out_store(tmp_path).parent.iterdir()} == {
        "eegdash-corpus-v0.zarr", "eegdash-corpus-v0-buckets.csv", "eegdash-corpus-v0-manifest.csv"
    }


def test_two_corpora_share_the_folder(tmp_path, two_parts):
    """Two corpus versions live side by side; merging one leaves the other alone."""
    merge(two_parts, out_dir(tmp_path))
    merge(two_parts, out_dir(tmp_path), name="eegdash-corpus-v1")
    names = {p.name for p in out_dir(tmp_path).iterdir()}
    assert names == {"eegdash-corpus-v0", "eegdash-corpus-v1"}
    assert len(list(zarr.open_group(out_store(tmp_path), mode="r").groups())) == 3


def test_zarr_merge_requires_a_name(tmp_path, two_parts):
    """A store is published and trained on by its name: no default, and nothing written without one."""
    shards = tmp_path / "shards.tsv"
    shards.write_text("shard_id\ndsA_000\ndsB_000\n")
    with pytest.raises(SystemExit, match="2"):
        merge_main(["--parts", str(two_parts), "--out", str(out_dir(tmp_path)), "--shards", str(shards)])
    assert not out_dir(tmp_path).exists()


def test_zarr_merge_requires_a_shard_list(tmp_path, two_parts):
    """parts_zarr/ holds the parts of every corpus version: merging whatever is there would mix them."""
    with pytest.raises(SystemExit, match="2"):
        merge_main(["--parts", str(two_parts), "--out", str(out_dir(tmp_path)), "--name", "release"])
    assert not out_dir(tmp_path).exists()


def test_shard_list_selects_the_corpus(tmp_path, two_parts):
    """v0 from a subset of the parts, v1 from all of them, side by side, no reconversion."""
    one = tmp_path / "public.tsv"
    one.write_text("shard_id\ndsA_000\n")
    merge_main(["--parts", str(two_parts), "--out", str(out_dir(tmp_path)), "--shards", str(one),
                "--name", "eegdash-corpus-v0"])
    info = zarr.open_group(out_store(tmp_path), mode="r").attrs
    assert info["datasets"] == ["dsA"] and info["n_buckets"] == 2
    info_nc = merge(two_parts, out_dir(tmp_path), name="eegdash-corpus-v1")
    assert info_nc["datasets"] == ["dsA", "dsB"]
    assert info["n_samples"] < info_nc["n_samples"]


@pytest.mark.parametrize("legacy", [False, True])
def test_extension_retains_the_base_and_its_manifest(tmp_path, two_parts, legacy):
    alpha, beta = sorted(two_parts.iterdir())
    out = out_dir(tmp_path)
    if legacy:
        del zarr.open_group(alpha / "samples.zarr", mode="r+").attrs["recipe"]
    original = merge_parts([alpha], out, "base", link="copy")
    if legacy:
        del zarr.open_group(original.store, mode="r+").attrs["recipe"]
    before = snapshot(original.store.parent)
    release = merge_parts([beta], out, "next", base=original.store, link="copy")
    assert snapshot(original.store.parent) == before
    manifest = rows(release.store.with_name("next-manifest.csv"))
    assert [row["big_recording_index"] for row in manifest] == ["0", "1", "0", "2"]
    assert release.datasets == ["dsA", "dsB"] and release.n_base_buckets == 2


def test_extension_requires_the_base_session_manifest(tmp_path, two_parts):
    alpha, beta = sorted(two_parts.iterdir())
    out = out_dir(tmp_path)
    original = merge_parts([alpha], out, "base")
    original.store.with_name("base-manifest.csv").unlink()
    with pytest.raises(ValueError, match="missing base session manifest"):
        merge_parts([beta], out, "next", base=original.store)
    assert not (out / "next").exists()


def test_release_preserves_different_electrode_banks_across_datasets(tmp_path, two_parts, bank):
    _, beta = sorted(two_parts.iterdir())
    changed = Bank(bank.names, bank.xyz + 0.001)
    gamma = make_part(two_parts, "dsA_001", "dsA", changed, [(["C3", "C4"], 5000)])
    release = merge_parts([beta, gamma], out_dir(tmp_path), "separate")
    root = zarr.open_group(release.store, mode="r")
    assert [root[str(i)].attrs["position_bank_sha256"] for i in range(2)] == [
        bank.fingerprint(), changed.fingerprint(),
    ]


@pytest.mark.parametrize(
    "damage, message",
    [("bucket", "names a bucket 999"), ("missing", "missing session rows"), ("duplicate", "duplicate session")],
)
def test_invalid_manifest_leaves_no_partial_release(tmp_path, two_parts, damage, message):
    part = two_parts / "dsB_000/manifest_part.csv"
    manifest = rows(part)
    fields = list(manifest[0])
    if damage == "bucket":
        manifest[0]["big_recording_index"] = "999"
    elif damage == "missing":
        manifest.clear()
    else:
        manifest.append(manifest[0])
    mp.write_csv(part, manifest, fields)
    with pytest.raises(ValueError, match=message):
        merge(two_parts, out_dir(tmp_path))
    assert not list(out_dir(tmp_path).iterdir())


@pytest.mark.parametrize("preload", [False, True])
def test_braindecode_export_preserves_windows_positions_and_session_offsets(tmp_path, two_parts, preload):
    from braindecode.datautil.hub_formats import load_from_zarr

    from export_braindecode import export_braindecode

    merge(two_parts, out_dir(tmp_path))
    source = out_store(tmp_path)
    zarr.open_group(source, mode="r+")["0"].attrs["licence"] = "CC-BY-4.0"
    before = snapshot(source)
    out = export_braindecode(source, tmp_path / "preview.zarr", 0, start=1, count=3)
    dataset = load_from_zarr(out, preload=preload).set_return_ch_pos()
    bucket = zarr.open_group(source, mode="r")["0"]
    assert len(dataset) == 3
    assert dataset.description.loc[0, "licence"] == "CC-BY-4.0"
    assert dataset.description.loc[0, "position_bank_sha256"] == bucket.attrs["position_bank_sha256"]
    coords = bucket["positions"][:]
    for i, (session, offset) in enumerate([(0, WINDOW), (1, 0), (1, WINDOW)]):
        x, target, crop, positions = dataset[i]
        source_window = bucket["data"][i + 1].T.astype(np.float64)
        np.testing.assert_array_equal(x, (source_window * 1e-6).astype(np.float32))
        np.testing.assert_array_equal(positions, coords)
        assert target == -1 and crop == [offset // WINDOW, offset, offset + WINDOW]
        row = dataset.datasets[0].metadata.iloc[i]
        assert row["session_index"] == session
        assert row["source_file"] == bucket.attrs["sessions"][session]["file"]
    assert snapshot(source) == before
    with pytest.raises(ValueError, match="outside the source store"):
        export_braindecode(source, source / "preview.zarr", 0, count=1)


# ---- relabel: a dataset id renamed in the merged store and its side files, arrays untouched ----------------------



@pytest.fixture
def nc(tmp_path, bank):
    """eegdash-corpus-v0 from an I-CARE part (two buckets) and another dataset's part, with its shard list."""
    parts = tmp_path / "parts"
    make_part(parts, "dsB_000", "dsB", bank, [(["C3", "Cz"], 9000)])
    make_part(parts, "i-care_000", "i-care", bank, [(["C3", "C4"], 5000), (["Cz", "Fz", "Pz"], 4500)])
    plan = tmp_path / "nc_shards.tsv"
    plan.write_text("shard_id\tdataset\tmode\ndsB_000\tdsB\toffline\ni-care_000\ti-care\toffline\n")
    merge(parts, out_dir(tmp_path), name="eegdash-corpus-v0")
    return out_store(tmp_path), parts, plan


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_relabel_rewrites_attributes_and_side_files_and_leaves_arrays_alone(tmp_path, nc):
    store, parts, _ = nc
    before = snapshot(store)
    info = relabel(store, "i-care", "nm000289")
    root = zarr.open_group(store, mode="r")
    labels = {k: (g.attrs["dataset"], g.attrs["source_shard"]) for k, g in root.groups()}
    assert labels == {"0": ("dsB", "dsB_000"), "1": ("nm000289", "nm000289_000"), "2": ("nm000289", "nm000289_000")}
    assert root.attrs["datasets"] == ["dsB", "nm000289"]
    assert [(b["dataset"], b["shard"]) for b in root.attrs["buckets"]] == [("dsB", "dsB_000"), ("nm000289", "nm000289_000"),
                                                                           ("nm000289", "nm000289_000")]
    after = snapshot(store)
    changed = {k for k in before if before[k] != after[k]}
    assert changed == {"zarr.json", "1/zarr.json", "2/zarr.json"} and set(after) == set(before)
    assert np.array_equal(root["1"]["data"][:], open_part(parts, "i-care_000", 0)["data"][:])
    side = out_store(tmp_path).with_suffix("")
    assert [(b["dataset"], b["shard"]) for b in rows(f"{side}-buckets.csv")] == [
        ("dsB", "dsB_000"), ("nm000289", "nm000289_000"), ("nm000289", "nm000289_000")]
    assert [m["dataset_id"] for m in rows(f"{side}-manifest.csv")] == ["dsB", "nm000289", "nm000289"]
    assert info["groups"] == 2 and info["buckets rows"] == 2 and info["manifest rows"] == 2


def test_relabel_never_writes_through_a_hard_link_into_the_part(tmp_path, nc):
    """The store's zarr.json files are copies, but even a linked one must be replaced, not written in place."""
    store, parts, _ = nc
    part_meta = parts / "i-care_000/samples.zarr/0/zarr.json"
    os.unlink(store / "1/zarr.json")
    os.link(part_meta, store / "1/zarr.json")
    before = part_meta.read_bytes()
    relabel(store, "i-care", "nm000289")
    assert part_meta.read_bytes() == before and json.loads((store / "1/zarr.json").read_text())["attributes"]["dataset"] == "nm000289"


def test_relabel_is_idempotent(tmp_path, nc, capsys):
    store, *_ = nc
    relabel(store, "i-care", "nm000289")
    before = snapshot(out_dir(tmp_path))
    info = relabel(store, "i-care", "nm000289")
    assert snapshot(out_dir(tmp_path)) == before
    assert info["groups"] == 0 and info["buckets rows"] == 0 and info["manifest rows"] == 0 and not info["root"]
    assert "nothing to change" in capsys.readouterr().out


def test_relabel_dry_run_changes_nothing(tmp_path, nc, capsys):
    store, parts, plan = nc
    before, before_parts, before_plan = snapshot(out_dir(tmp_path)), sorted(p.name for p in parts.iterdir()), plan.read_bytes()
    info = relabel(store, "i-care", "nm000289", dry_run=True, parts=parts, plans=[plan])
    assert snapshot(out_dir(tmp_path)) == before and sorted(p.name for p in parts.iterdir()) == before_parts
    assert plan.read_bytes() == before_plan
    assert info["groups"] == 2 and "dry run" in capsys.readouterr().out


def test_relabel_refuses_a_target_that_labels_other_buckets(tmp_path, nc, bank):
    _, parts, _ = nc
    make_part(parts, "nm000289_000", "nm000289", bank, [(["C3", "C4"], 5000)])
    result = merge_parts(sorted(parts.iterdir()), out_dir(tmp_path), "collision")
    before = snapshot(out_dir(tmp_path))
    with pytest.raises(SystemExit, match="already labels other buckets"):
        relabel(result.store, "i-care", "nm000289")
    assert snapshot(out_dir(tmp_path)) == before


def test_relabel_renames_part_folders_and_their_shard_list(tmp_path, nc):
    store, parts, plan = nc
    other = snapshot(parts / "dsB_000")
    relabel(store, "i-care", "nm000289", parts=parts, plans=[plan])
    assert sorted(p.name for p in parts.iterdir()) == ["dsB_000", "nm000289_000"]
    assert snapshot(parts / "dsB_000") == other                              # another dataset's part untouched
    assert plan.read_text() == "shard_id\tdataset\tmode\ndsB_000\tdsB\toffline\nnm000289_000\tnm000289\toffline\n"


def part_labels(part):
    """Every place inside a part folder that records its dataset id."""
    root = zarr.open_group(part / "samples.zarr", mode="r")
    return {"root": root.attrs["dataset"], "buckets": sorted({g.attrs["dataset"] for _, g in root.groups()}),
            "manifest": sorted({r["dataset_id"] for r in rows(part / "manifest_part.csv")}),
            "summary": json.loads((part / "summary.json").read_text())["dataset"]}


NEW_LABELS = {"root": "nm000289", "buckets": ["nm000289"], "manifest": ["nm000289"], "summary": "nm000289"}


def test_relabel_rewrites_inside_a_part_it_renames_and_a_second_run_changes_nothing(tmp_path, nc, capsys):
    store, parts, plan = nc
    data = open_part(parts, "i-care_000", 0)["data"][:]
    info = relabel(store, "i-care", "nm000289", parts=parts, plans=[plan])
    part = parts / "nm000289_000"
    assert part_labels(part) == NEW_LABELS and info["part files"] == 5           # root, 2 buckets, manifest, summary
    assert np.array_equal(open_part(parts, "nm000289_000", 0)["data"][:], data)
    assert "part files rewritten" in capsys.readouterr().out
    before = snapshot(tmp_path)
    info = relabel(store, "i-care", "nm000289", parts=parts, plans=[plan])
    assert snapshot(tmp_path) == before and info["part files"] == 0
    assert "nothing to change" in capsys.readouterr().out


def test_relabel_rewrites_a_part_already_renamed_without_its_contents(tmp_path, nc, capsys):
    """The 2026-10-18 relabel renamed i-care_NNN to nm000289_NNN and left `i-care` inside."""
    store, parts, plan = nc
    relabel(store, "i-care", "nm000289", plans=[plan])                         # store and plan relabelled, parts not
    os.rename(parts / "i-care_000", parts / "nm000289_000")
    assert part_labels(parts / "nm000289_000")["summary"] == "i-care"
    capsys.readouterr()
    relabel(store, "i-care", "nm000289", parts=parts, plans=[plan])
    assert part_labels(parts / "nm000289_000") == NEW_LABELS
    assert sorted(p.name for p in parts.iterdir()) == ["dsB_000", "nm000289_000"]
    assert "nothing to change" not in capsys.readouterr().out
    relabel(store, "i-care", "nm000289", parts=parts, plans=[plan])
    assert "nothing to change" in capsys.readouterr().out


def test_relabel_dry_run_leaves_the_inside_of_parts_alone(tmp_path, nc, capsys):
    store, parts, plan = nc
    relabel(store, "i-care", "nm000289", plans=[plan])
    os.rename(parts / "i-care_000", parts / "nm000289_000")
    before = snapshot(tmp_path)
    capsys.readouterr()
    info = relabel(store, "i-care", "nm000289", dry_run=True, parts=parts, plans=[plan])
    out = capsys.readouterr().out
    assert snapshot(tmp_path) == before and info["part files"] == 5
    assert re.search(r"part files rewritten +5\n", out) and "nothing to change" not in out


def test_a_merge_after_the_relabel_keeps_the_new_id(tmp_path, nc):
    """Found 2026-10-24: re-merged from renamed but unrewritten parts, both stores came back labelled i-care."""
    store, parts, plan = nc
    relabel(store, "i-care", "nm000289", parts=parts, plans=[plan])
    merge_main(["--parts", str(parts), "--out", str(out_dir(tmp_path)), "--shards", str(plan),
                "--name", "relabelled"])
    root = zarr.open_group(out_dir(tmp_path) / "relabelled/relabelled.zarr", mode="r")
    assert root.attrs["datasets"] == ["dsB", "nm000289"]
    assert {g.attrs["dataset"] for _, g in root.groups()} == {"dsB", "nm000289"}
    assert {g.attrs["source_shard"] for _, g in root.groups()} == {"dsB_000", "nm000289_000"}
    side = out_store(tmp_path).with_suffix("")
    assert {m["dataset_id"] for m in rows(f"{side}-manifest.csv")} == {"dsB", "nm000289"}


def test_relabel_side_only_rewrites_copies_without_a_store(tmp_path, nc):
    """The repository keeps copies of the side files, not the store."""
    copies = tmp_path / "copies"
    copies.mkdir()
    for f in out_store(tmp_path).parent.glob("eegdash-corpus-v0-*"):
        (copies / f.name).write_bytes(f.read_bytes())
    with pytest.raises(SystemExit, match="no store"):
        relabel(copies / "eegdash-corpus-v0.zarr", "i-care", "nm000289")
    merge_main(["relabel", "--store", str(copies / "eegdash-corpus-v0.zarr"), "--from", "i-care", "--to", "nm000289", "--side-only"])
    assert [m["dataset_id"] for m in rows(copies / "eegdash-corpus-v0-manifest.csv")] == ["dsB", "nm000289", "nm000289"]
    original = (out_store(tmp_path).parent / "eegdash-corpus-v0-manifest.csv").read_bytes().replace(b"\ni-care,", b"\nnm000289,")
    assert (copies / "eegdash-corpus-v0-manifest.csv").read_bytes() == original   # only the id cells change, line ends kept


def test_the_merge_line_without_a_subcommand_still_works(tmp_path, two_parts):
    shards = tmp_path / "shards.tsv"
    shards.write_text("shard_id\ndsA_000\ndsB_000\n")
    merge_main(["--parts", str(two_parts), "--out", str(out_dir(tmp_path)), "--shards", str(shards), "--name", "eegdash-corpus-v0"])
    assert out_store(tmp_path).is_dir()


def test_manifest_unions_headers_across_parts(tmp_path, two_parts):
    old = two_parts / "dsA_000/manifest_part.csv"
    records = rows(old)
    for row in records:
        row.pop("n_positions_aligned")
    mp.write_csv(old, records, list(records[0]))
    merge(two_parts, out_dir(tmp_path))
    manifest = rows(out_store(tmp_path).with_name("eegdash-corpus-v0-manifest.csv"))
    assert [row["n_positions_aligned"] for row in manifest] == ["", "", "", "0"]


# ---- licence: each dataset's licence written into its buckets and the root, arrays untouched ----------------------

REPO = Path(__file__).resolve().parents[1]


def licence_table(tmp_path, **licences):
    t = tmp_path / "table.csv"
    t.write_text("dataset_id,licence\n" + "".join(f"{d},{lic}\n" for d, lic in licences.items()))
    return t


def test_licence_writes_bucket_and_root_attributes_and_leaves_arrays_alone(tmp_path, nc):
    store, parts, _ = nc
    before = snapshot(store)
    info = mp.licence(store, licence_table(tmp_path, dsB="CC0-1.0", **{"i-care": "CC-BY-NC-SA-4.0"}))
    root = zarr.open_group(store, mode="r")
    got = {k: (g.attrs["dataset"], g.attrs["licence"], g.attrs["source"]) for k, g in root.groups()}
    assert got == {"0": ("dsB", "CC0-1.0", "https://nemar.org/dataexplorer/detail?dataset_id=dsB"),
                   "1": ("i-care", "CC-BY-NC-SA-4.0", "https://nemar.org/dataexplorer/detail?dataset_id=i-care"),
                   "2": ("i-care", "CC-BY-NC-SA-4.0", "https://nemar.org/dataexplorer/detail?dataset_id=i-care")}
    assert root["1"].attrs["licence_url"] == "https://creativecommons.org/licenses/by-nc-sa/4.0/"
    assert root.attrs["licence"] == "other" and root.attrs["licence_file"] == "LICENSES.csv"
    assert root.attrs["licences"] == {"dsB": "CC0-1.0", "i-care": "CC-BY-NC-SA-4.0"}
    after = snapshot(store)
    assert {k for k in before if before[k] != after[k]} == {"zarr.json", "0/zarr.json", "1/zarr.json", "2/zarr.json"}
    assert np.array_equal(root["1"]["data"][:], open_part(parts, "i-care_000", 0)["data"][:])
    assert info["per_licence"] == {"CC0-1.0": 1, "CC-BY-NC-SA-4.0": 2}


def test_licence_reads_a_store_id_under_the_id_of_the_tables(tmp_path, nc):
    """The v1 store says nm000289 (or i-care, as here), the tables icare since 2026-10-30: the bucket keeps its id."""
    store, *_ = nc
    mp.licence(store, licence_table(tmp_path, dsB="CC0-1.0", icare="CC-BY-NC-SA-4.0"))
    root = zarr.open_group(store, mode="r")
    assert (root["1"].attrs["dataset"], root["1"].attrs["licence"]) == ("i-care", "CC-BY-NC-SA-4.0")
    assert root.attrs["licences"] == {"dsB": "CC0-1.0", "i-care": "CC-BY-NC-SA-4.0"}


def test_licence_source_points_openneuro_ids_to_openneuro():
    assert mp.source_url("ds004395") == "https://openneuro.org/datasets/ds004395"
    assert mp.source_url("nm000289") == "https://nemar.org/dataexplorer/detail?dataset_id=nm000289"


def test_licence_is_idempotent(tmp_path, nc, capsys):
    store, *_ = nc
    table = licence_table(tmp_path, dsB="CC0-1.0", **{"i-care": "CC-BY-NC-SA-4.0"})
    mp.licence(store, table)
    before = snapshot(store)
    assert mp.licence(store, table)["rewritten"] == 0 and snapshot(store) == before
    assert "nothing to change" in capsys.readouterr().out


@pytest.mark.parametrize("licences, why", [({"dsB": "CC0-1.0"}, "i-care: not in"),
                                           ({"dsB": "CC0-1.0", "i-care": ""}, "i-care: no licence"),
                                           ({"dsB": "CC0-1.0", "i-care": "custom"}, "no known URL")])
def test_licence_refuses_a_dataset_without_a_known_licence_and_writes_nothing(tmp_path, nc, licences, why):
    store, *_ = nc
    before = snapshot(store)
    with pytest.raises(SystemExit, match=why):
        mp.licence(store, licence_table(tmp_path, **licences))
    assert snapshot(store) == before


def test_licence_dry_run_changes_nothing(tmp_path, nc, capsys):
    store, *_ = nc
    before = snapshot(store)
    info = mp.licence(store, licence_table(tmp_path, dsB="CC0-1.0", **{"i-care": "CC-BY-NC-SA-4.0"}), dry_run=True)
    assert snapshot(store) == before and info["planned"] == 4 and info["rewritten"] == 0
    assert "dry run" in capsys.readouterr().out


def test_licence_never_writes_through_a_hard_link_into_the_part(tmp_path, nc):
    store, parts, _ = nc
    part_meta = parts / "i-care_000/samples.zarr/0/zarr.json"
    os.unlink(store / "1/zarr.json")
    os.link(part_meta, store / "1/zarr.json")
    before = part_meta.read_bytes()
    merge_main(["licence", "--store", str(store), "--table",
                str(licence_table(tmp_path, dsB="CC0-1.0", **{"i-care": "CC-BY-NC-SA-4.0"}))])
    assert part_meta.read_bytes() == before
    assert json.loads((store / "1/zarr.json").read_text())["attributes"]["licence"] == "CC-BY-NC-SA-4.0"


def test_the_v0_table_gives_every_v0_bucket_a_known_licence():
    """The licence step stops on a gap; the released corpus table and buckets side file show it here first."""
    table = {r["dataset_id"]: r["licence"] for r in rows(REPO / "corpus/eegdash-corpus-v0.csv")}
    used = {b["dataset"] for b in rows(REPO / "conversion/eegdash-corpus-v0-buckets.csv")}
    assert len(used) == 77 and all(table.get(mp.TABLE_IDS.get(d, d)) in mp.LICENCE_URLS for d in used)
