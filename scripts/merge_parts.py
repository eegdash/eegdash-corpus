# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""Merge converted parts into one store, or extend a finished store with them.

``<name>.zarr`` holds numbered buckets in part order, after any base buckets.
The root attributes record the recipe and bucket index. The companion
``<name>-buckets.csv`` mirrors the index. Each session's row in
``<name>-manifest.csv`` names its bucket in ``big_recording_index``.

:func:`merge_parts` checks recipe compatibility and duplicate datasets.
It copies Zarr metadata so source attributes stay intact, and links or copies
chunks. The staged store is checked before publication.

The relabel and licence commands also work on existing releases.
"""

from __future__ import annotations

import argparse
import csv
import errno
import io
import json
import os
import re
import shutil
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Sequence

import numpy as np

from eegdash.const import LOCAL_DATASET_ID
from eegdash_to_reve import HELD_OUT, PART_STORE, RECIPE, dataset_family, write_csv

LINK_MODES = ("hard", "symlink", "copy")
# The root attributes a store takes from its parts; the parts must agree on them.
STORE_KEYS = ("format", "version", "sfreq", "window", "units", "band_pass_hz")
BUCKET_FIELDS = ["bucket", "dataset", "shard", "n_samples", "n_sessions", "n_chans"]
META = "zarr.json"
# A store's dataset id -> the corpus tables' id where the two differ (corpus_tables.MANIFEST_ALIASES, kept equal by a
# test): the v1 store records I-CARE as nm000289, the tables call it icare since 2026-10-30.
TABLE_IDS = {"i-care": "icare", "nm000289": "icare"}


# --------------------------------------------------------------------- checks


def _differ(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """Report changed or missing keys, including keys set to JSON null."""
    missing = object()
    return sorted(
        k for k in a.keys() | b.keys() if a.get(k, missing) != b.get(k, missing)
    )


def bucket_problems(name: str, group: Any, window: int) -> list[str]:
    """What is wrong with one bucket; empty when it agrees with its record of sessions.

    Samples, session ids, stats, channels and positions must agree with the
    ``sessions`` attribute: a part two workers wrote at once does not
    (2026-09-19, an older layout).
    """
    try:
        sessions, channels = group.attrs["sessions"], group.attrs["channels"]
        data, positions, stats = group["data"], group["positions"], group["stats"]
        session = group["session"]
        if len(data.shape) != 3:
            return [f"bucket {name}: data of shape {data.shape}"]
        n, w, c = data.shape
        counts = [index(x["n_samples"]) for x in sessions]
        short = any(x["duration"] <= window for x in sessions)
    except (KeyError, TypeError) as exc:
        return [f"bucket {name}: unreadable ({exc!r})"]
    out = []
    if w != window or c != len(channels) or positions.shape != (c, 3):
        out.append(
            f"bucket {name}: data {data.shape} for {len(channels)} channels, "
            f"positions {positions.shape}"
        )
    total = sum(counts)
    valid_sessions = (
        session.shape == (n,) and total == n and all(c >= 0 for c in counts)
    )
    if valid_sessions:
        ends = np.cumsum(counts, dtype=np.int64)
        step = min(session.chunks[0], 1_000_000)
        for start in range(0, n, step):
            stop = min(n, start + step)
            expected = np.searchsorted(ends, np.arange(start, stop), side="right")
            if not np.array_equal(session[start:stop], expected):
                valid_sessions = False
                break
    if not valid_sessions:
        out.append(
            f"bucket {name}: {n} samples, {session.size} session ids, "
            f"{total} per the record of sessions or incorrect session order"
        )
    if stats.shape != (len(sessions), 2, c):
        out.append(f"bucket {name}: stats {stats.shape} for {len(sessions)} sessions")
    if short:
        out.append(f"bucket {name}: a session of {window} timesteps or fewer")
    return out


def _part_config(
    parts: list[Path], sources: list[Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Check that parts agree on the recipe and Zarr root attributes."""
    recipe, attrs = None, {}
    for part, src in zip(parts, sources, strict=True):
        # Parts from the original release recorded only the signal settings.
        other = src.attrs.get("recipe", RECIPE)
        sidecar = part / "recipe.json"
        if sidecar.is_file():
            legacy = json.loads(sidecar.read_text())
            if not isinstance(legacy, dict):
                raise ValueError(
                    f"part {part.name}: recipe.json must contain an object"
                )
            if "recipe" not in src.attrs:
                other = legacy
            elif isinstance(other, dict) and (diff := _differ(other, legacy)):
                raise ValueError(
                    f"part {part.name}: Zarr recipe and recipe.json disagree: {', '.join(diff)} differ"
                )
        if not isinstance(other, dict):
            raise ValueError(f"part {part.name}: Zarr recipe must be an object")
        settings = {k: src.attrs.get(k) for k in STORE_KEYS}
        if recipe is None:
            recipe, attrs = other, settings
        if diff := _differ(recipe, other):
            raise ValueError(
                f"part {part.name} was converted with another recipe than "
                f"{parts[0].name}: {', '.join(diff)} differ"
            )
        if diff := _differ(attrs, settings):
            raise ValueError(
                f"part {part.name} differs from {parts[0].name}: {', '.join(diff)}"
            )
    lacking = [k for k, v in attrs.items() if v is None]
    if lacking:
        raise ValueError(f"part {parts[0].name}: no {', '.join(lacking)} attribute")
    signal = {k: recipe.get(k) for k in ("sfreq", "window", "units")}
    signal["band_pass_hz"] = [recipe.get("l_freq"), recipe.get("h_freq")]
    if diff := _differ(signal, {k: attrs[k] for k in signal}):
        raise ValueError(
            f"part {parts[0].name}: Zarr settings and recipe disagree: {', '.join(diff)} differ"
        )
    return recipe, attrs


def _check_base(
    base: Path, recipe: dict[str, Any], store_attrs: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The base's root attributes and bucket index, once it is known to take the parts.

    A store written before the recipe was recorded (the published
    ``eegdash-corpus-v0``) is compared on what it does record. Its arrays are
    not read: each listed bucket must only be on disk.
    """
    meta = base / META
    if not meta.is_file():
        raise ValueError(f"{base}: not a Zarr v3 store (no {META})")
    attrs = json.loads(meta.read_text()).get("attributes", {})
    recorded = store_attrs
    if "recipe" not in attrs:
        recorded = {k: v for k, v in store_attrs.items() if k != "version"}
    base_recipe = attrs.get("recipe", recipe)
    if not isinstance(base_recipe, dict):
        raise ValueError(f"base {base.name}: Zarr recipe must be an object")
    diff = _differ(base_recipe, recipe) + _differ(
        recorded, {k: attrs[k] for k in recorded if k in attrs}
    )
    if diff:
        raise ValueError(
            f"base {base.name} was not converted as the parts were: "
            f"{', '.join(diff)} differ"
        )
    rows = [dict(r) for r in attrs.get("buckets") or []]
    k = len(rows)
    if [r.get("bucket") for r in rows] != list(range(k)) or attrs.get(
        "n_buckets", k
    ) != k:
        raise ValueError(f"base {base.name}: its buckets are not numbered 0 to {k - 1}")
    total = sum(int(r["n_samples"]) for r in rows)
    if attrs.get("n_samples", total) != total:
        raise ValueError(
            f"base {base.name}: n_samples {attrs['n_samples']}, its buckets {total}"
        )
    missing = [
        str(r["bucket"]) for r in rows if not (base / str(r["bucket"]) / META).is_file()
    ]
    if missing:
        raise ValueError(
            f"base {base.name}: {len(missing)} listed bucket(s) not on disk, "
            f"first: {', '.join(missing[:5])}"
        )
    return attrs, rows


def _check_datasets(
    sources: list[Any],
    recipe: dict[str, Any],
    base_attrs: dict[str, Any],
    base_rows: list[dict[str, Any]],
) -> None:
    """Refuse benchmark sources and duplicate dataset families."""
    mine = {src.attrs.get("dataset") for src in sources}
    if not all(isinstance(d, str) and d for d in mine):
        raise ValueError("each part must declare its dataset")
    held = set(base_attrs.get("datasets") or []) | {r.get("dataset") for r in base_rows}
    held.discard(None)
    held_out = HELD_OUT | {dataset_family(d) for d in recipe.get("refused") or ()}
    refused = sorted(d for d in mine | held if dataset_family(d) in held_out)
    if refused:
        raise ValueError(
            f"benchmark source(s) of recipe {recipe.get('name')!r}, never "
            f"pretrained on: {refused}"
        )
    aliases = sorted(
        d for d in mine if (family := dataset_family(d)) != d and family in mine
    )
    if aliases:
        raise ValueError(f"parts contain two archive copies of: {aliases}")
    held_families = {dataset_family(d) for d in held}
    twice = sorted(d for d in mine if dataset_family(d) in held_families)
    if twice:
        raise ValueError(
            f"dataset(s) already in the base: {twice}; a dataset is never stored twice"
        )


# -------------------------------------------------------------------- writing


def _place_bucket(src: Path, dst: Path, link: str) -> None:
    """Copy metadata and link or copy chunks without changing the source."""
    for dirpath, _, files in os.walk(src):
        folder = Path(dirpath)
        target = dst / folder.relative_to(src)
        target.mkdir(parents=True, exist_ok=True)
        for name in sorted(files):
            source, dest = folder / name, target / name
            if name == META:  # metadata is updated in the new store
                shutil.copyfile(source, dest)
            elif link == "copy":
                shutil.copy2(source, dest)
            elif link == "symlink":
                dest.symlink_to(source.resolve())
            else:
                try:
                    os.link(source, dest)
                except OSError as exc:
                    if exc.errno not in (
                        errno.EXDEV,
                        errno.ENOTSUP,
                        errno.ENOSYS,
                        errno.EPERM,
                    ):
                        raise
                    raise ValueError(
                        f"hard links are not possible from {folder} to {target} "
                        f"({exc.strerror or exc}): pass link='symlink' or link='copy'"
                    ) from exc


def _manifest_fields(paths: Sequence[Path]) -> list[str]:
    fields: dict[str, None] = {}
    for path in paths:
        with path.open(newline="") as file:
            fields.update(dict.fromkeys(csv.DictReader(file).fieldnames or []))
    return list(fields) or ["dataset_id", "file"]


def _write_manifest_rows(source: Path, buckets: Mapping[int, dict], writer: csv.DictWriter) -> None:
    """Stream remapped rows and require exactly one row per indexed session."""
    seen = {key: bytearray(int(bucket["n_sessions"])) for key, bucket in buckets.items()}
    with source.open(newline="") as file:
        for row in csv.DictReader(file):
            try:
                key, session = (int(row[field]) for field in ("big_recording_index", "session_index"))
            except (KeyError, TypeError, ValueError) as err:
                raise ValueError(f"{source}: invalid bucket or session index") from err
            if key not in buckets:
                raise ValueError(f"{source}: names a bucket {key} it lacks")
            bucket, sessions = buckets[key], seen[key]
            if row.get("dataset_id") != bucket["dataset"] or not 0 <= session < len(sessions):
                raise ValueError(f"{source}: wrong dataset or session for bucket {key}")
            if sessions[session]:
                raise ValueError(f"{source}: duplicate session {session} in bucket {key}")
            sessions[session] = 1
            row["big_recording_index"] = bucket["bucket"]
            writer.writerow(row)
    if any(0 in sessions for sessions in seen.values()):
        raise ValueError(f"{source}: missing session rows")


# --------------------------------------------------------------------- report


@dataclass
class MergeReport:
    """The result of :func:`merge_parts`."""

    store: Path
    name: str
    n_buckets: int = 0
    n_samples: int = 0
    n_base_buckets: int = 0
    datasets: list[str] = field(default_factory=list)
    new_datasets: list[str] = field(default_factory=list)
    link: str = "hard"
    seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "store": str(self.store),
            "seconds": round(self.seconds, 1),
        }


# ---------------------------------------------------------------------- merge


def merge_parts(
    parts: Sequence[str | Path],
    out: str | Path,
    name: str,
    *,
    base: str | Path | None = None,
    link: str = "hard",
) -> MergeReport:
    """Publish ordered parts in ``<out>/<name>/`` with the Zarr store and both CSVs.

    The store is ``<name>.zarr`` inside the release directory. Parts need
    ``_DONE``, ``manifest_part.csv``, and ``samples.zarr``. A read-only
    *base* keeps its bucket numbers, manifest rows and licences. Refuse
    incompatible recipes, benchmark sources, duplicate datasets and
    overlapping input and output paths.

    *link* is ``hard``, ``symlink`` or ``copy``. Choose a new name for each release.
    """
    import zarr  # noqa: PLC0415 (optional dependency)

    t0 = time.monotonic()
    if link not in LINK_MODES:
        raise ValueError(f"link must be one of {LINK_MODES}, got {link!r}")
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"a store's name is a plain file name, got {name!r}")
    parts = [Path(p) for p in parts]
    if not parts:
        raise ValueError("a merge needs at least one part")
    roots = {p.resolve(): p for p in parts}
    if len(roots) != len(parts):
        raise ValueError("a merge needs distinct part directories")
    missing = [p.name for p in parts if not (p / "_DONE").exists()]
    if missing:
        raise ValueError(
            f"{len(missing)} part(s) without _DONE, convert them first: "
            f"{', '.join(missing[:5])}"
        )
    for part in parts:
        lacking = [
            f for f in ("manifest_part.csv", PART_STORE) if not (part / f).exists()
        ]
        if lacking:
            raise ValueError(
                f"part {part}: no {', '.join(lacking)} (not a finished part)"
            )
    out = Path(out)
    target = out / name
    base = None if base is None else Path(base)
    if base is not None:
        roots[base.resolve()] = base
    mine = target.resolve()
    for held, source in roots.items():
        if mine.is_relative_to(held) or held.is_relative_to(mine):
            raise ValueError(
                f"the release {target} and input {source} must lie outside each other"
            )
    if target.exists() or target.is_symlink():
        raise ValueError(f"{target} exists: choose a new release name")

    sources = [zarr.open_group(p / PART_STORE, mode="r") for p in parts]
    recipe, store_attrs = _part_config(parts, sources)
    window = int(store_attrs["window"])
    base_attrs, base_rows = (
        ({}, []) if base is None else _check_base(base, recipe, store_attrs)
    )
    _check_datasets(sources, recipe, base_attrs, base_rows)
    base_manifest = base.with_name(f"{base.stem}-manifest.csv") if base else None
    if base_manifest is not None and not base_manifest.is_file():
        raise ValueError(f"missing base session manifest: {base_manifest}")

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out, prefix=".merge-") as staging:
        release = Path(staging) / name
        release.mkdir()
        partial = release / f"{name}.zarr"
        store = zarr.open_group(partial, mode="w")
        for row in base_rows:
            key = str(row["bucket"])
            _place_bucket(base / key, partial / key, link)
            shape = (int(row["n_samples"]), window, int(row["n_chans"]))
            if store[key]["data"].shape != shape:
                raise ValueError(
                    f"base bucket {key}: data {store[key]['data'].shape}, index {shape}"
                )
        rows = list(base_rows)
        manifests = [part / "manifest_part.csv" for part in parts]
        fields = _manifest_fields([base_manifest, *manifests] if base_manifest else manifests)
        with (release / f"{name}-manifest.csv").open("w", newline="") as file:
            manifest = csv.DictWriter(file, fields)
            manifest.writeheader()
            if base_manifest:
                _write_manifest_rows(base_manifest, {r["bucket"]: r for r in base_rows}, manifest)
            for part, src in zip(parts, sources, strict=True):
                dataset = src.attrs["dataset"]
                remap = {}
                for key in sorted(src.group_keys(), key=int):
                    number = len(rows)
                    _place_bucket(part / PART_STORE / key, partial / str(number), link)
                    g = store[str(number)]
                    if problems := bucket_problems(key, g, window):
                        raise ValueError(f"damaged part {part.name}: {'; '.join(problems)}")
                    if g.attrs.get("dataset") != dataset:
                        raise ValueError(
                            f"part {part.name}: bucket {key} belongs to another dataset"
                        )
                    n_samples, _, n_chans = g["data"].shape
                    rows.append(
                        dict(
                            bucket=number,
                            dataset=dataset,
                            shard=part.name,
                            n_samples=n_samples,
                            n_sessions=len(g.attrs["sessions"]),
                            n_chans=n_chans,
                        )
                    )
                    g.attrs.update(bucket=number, source_shard=part.name)
                    remap[int(key)] = rows[-1]
                _write_manifest_rows(part / "manifest_part.csv", remap, manifest)

        new_datasets = sorted({r["dataset"] for r in rows[len(base_rows) :]})
        datasets = sorted(
            set(base_attrs.get("datasets") or []) | {r["dataset"] for r in rows}
        )
        attrs: dict[str, Any] = {
            **store_attrs,
            "recipe": recipe,
            "datasets": datasets,
            "n_buckets": len(rows),
            "n_samples": sum(int(r["n_samples"]) for r in rows),
            "buckets": rows,
            "local_datasets": [d for d in datasets if LOCAL_DATASET_ID.fullmatch(d)],
        }
        if base is not None:
            attrs["base"] = {
                "name": base.name.removesuffix(".zarr"),
                "n_buckets": len(base_rows),
                "n_samples": base_attrs.get(
                    "n_samples", sum(int(r["n_samples"]) for r in base_rows)
                ),
            }
            attrs.update(
                {
                    k: base_attrs[k]
                    for k in ("licence", "licences", "licence_file")
                    if k in base_attrs
                }
            )
        store.attrs.update(attrs)
        write_csv(
            release / f"{name}-buckets.csv",
            rows,
            list(dict.fromkeys([*BUCKET_FIELDS, *(k for r in rows for k in r)])),
        )
        release.rename(target)
    return MergeReport(
        store=target / partial.name,
        name=name,
        n_buckets=len(rows),
        n_samples=attrs["n_samples"],
        n_base_buckets=len(base_rows),
        datasets=datasets,
        new_datasets=new_datasets,
        link=link,
        seconds=time.monotonic() - t0,
    )


def zarr_problems(store: Path) -> list[str]:
    """Validate a published store for check_layout.py."""
    import zarr

    root = zarr.open_group(store, mode="r")
    return [
        problem
        for name, group in root.groups()
        for problem in bucket_problems(name, group, root.attrs["window"])
    ]


def read_csv(p: Path, delimiter=",") -> list[dict]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def side_files(store: Path) -> dict[str, Path]:
    """The files merge_zarr writes beside <out>/<name>.zarr."""
    side = store.with_suffix("")
    return {k: Path(f"{side}-{k}") for k in ("buckets.csv", "manifest.csv", "CONVERSION_REPORT.md")}


def renamed_shard(shard: str, old: str, new: str) -> str:
    """i-care_046 -> nm000289_046; any other name unchanged."""
    return new + shard[len(old):] if shard.startswith(f"{old}_") else shard


def write_atomic(path: Path, text: str) -> None:
    """Write beside, then rename over: never writes through a hard link (a store's zarr.json copied from a part)."""
    tmp = path.with_name(f".{path.name}.relabel-tmp")
    tmp.write_text(text, newline="")
    os.replace(tmp, path)


def read_rows(path: Path, delimiter: str = ",") -> tuple[list[list[str]], str, str]:
    """(rows as lists, header first; the line ending; the text), so a rewrite changes only the relabelled cells."""
    with open(path, newline="") as f:                 # keep \r\n: csv.writer's default ending, as merge wrote it
        text = f.read()
    ending = "\r\n" if text.split("\n", 1)[0].endswith("\r") else "\n"
    return list(csv.reader(text.splitlines(keepends=True), delimiter=delimiter)), ending, text


def rows_text(rows: list[list[str]], ending: str, delimiter: str = ",") -> str:
    buf = io.StringIO(newline="")
    csv.writer(buf, delimiter=delimiter, lineterminator=ending).writerows(rows)
    return buf.getvalue()


def relabel_csv(path: Path, old: str, new: str, id_col: str, shard_col: str | None = None,
                delimiter: str = ",") -> tuple[str | None, int]:
    """(new text, or None when nothing changes; rows whose id or shard changed). Refuses a file where both ids label
    rows. A shard list (shards.tsv) is the same call with id_col "dataset", shard_col "shard_id", delimiter tab."""
    rows, ending, before = read_rows(path, delimiter)
    head = rows[0]
    i, j = head.index(id_col), (head.index(shard_col) if shard_col else None)
    ids = {r[i] for r in rows[1:] if r}
    if old in ids and new in ids:
        raise SystemExit(f"{path.name}: rows labelled both {old} and {new}; refusing to merge two datasets")
    n = 0
    for r in rows[1:]:
        if not r:
            continue
        was = list(r)
        if r[i] == old:
            r[i] = new
        if j is not None:
            r[j] = renamed_shard(r[j], old, new)
        n += r != was
    text = rows_text(rows, ending, delimiter)
    return (text if text != before else None), n


def id_pattern(old: str) -> re.Pattern:
    """The id as a word, alone or as a shard prefix (i-care, i-care_046), never inside another id."""
    return re.compile(rf"(?<![\w.-]){re.escape(old)}(?=_\d|[^\w-]|$)", re.M)


def group_meta(path: Path) -> dict:
    """A Zarr v3 node's zarr.json; a v2 store (.zattrs) is refused rather than half-handled."""
    if not path.is_file():
        raise SystemExit(f"{path} missing: not a Zarr v3 store (relabel edits zarr.json only)")
    return json.loads(path.read_text())


def meta_text(meta: dict) -> str:
    return json.dumps(meta, indent=2, allow_nan=True)  # as zarr 3 writes it


def relabel_part(part: Path, old: str, new: str) -> dict[Path, str]:
    """The rewrites inside one part folder (the files, not its name). The 2026-10-18 relabel only renamed the folders,
    so the next merge read `i-care` back from their contents (found 2026-10-24)."""
    writes: dict[Path, str] = {}
    store = part / PART_STORE
    if store.is_dir():
        root = group_meta(store / "zarr.json")
        if root.get("attributes", {}).get("dataset") == old:
            root["attributes"]["dataset"] = new
            writes[store / "zarr.json"] = meta_text(root)
        for key in sorted((p.name for p in store.iterdir() if p.is_dir() and p.name.isdigit()), key=int):
            path = store / key / "zarr.json"
            meta = group_meta(path)
            a, before = meta.get("attributes", {}), meta_text(meta)
            if a.get("dataset") == old:
                a["dataset"] = new
            if "source_shard" in a:
                a["source_shard"] = renamed_shard(a["source_shard"], old, new)
            if meta_text(meta) != before:
                writes[path] = meta_text(meta)
    if (part / "manifest_part.csv").is_file():
        text, _ = relabel_csv(part / "manifest_part.csv", old, new, "dataset_id")
        if text is not None:
            writes[part / "manifest_part.csv"] = text
    if (part / "summary.json").is_file():          # the converter's `dataset` key; file paths do not carry the id
        summ = json.loads((part / "summary.json").read_text())
        if summ.get("dataset") == old:
            summ["dataset"] = new
            writes[part / "summary.json"] = json.dumps(summ, indent=1, default=str)  # as eegdash_to_reve.py writes it
    return writes


def relabel(store: Path, old: str, new: str, dry_run: bool = False, parts: Path | None = None,
            plans: list[Path] = (), side_only: bool = False) -> dict:
    """Plan every change, refuse a clash, print the plan, then (unless dry_run) write it. Returns the counts."""
    if old == new:
        raise SystemExit("--from and --to are the same id")
    writes: dict[Path, str] = {}
    summary = {"groups": 0, "groups labelled": 0, "root": False, "buckets rows": 0, "manifest rows": 0,
               "report lines": 0, "plan rows": 0, "parts": [], "part files": 0}

    if not side_only:
        if not store.is_dir():
            raise SystemExit(f"{store}: no store (pass --side-only to rewrite the side files alone)")
        root = group_meta(store / "zarr.json")
        attrs = root.get("attributes", {})
        if root.get("consolidated_metadata"):
            raise SystemExit(f"{store}: consolidated metadata present; relabel would leave it stale")
        datasets = attrs.get("datasets", [])
        if old in datasets and new in datasets:
            raise SystemExit(f"{store}: {new} already labels other buckets; refusing to merge two datasets")
        for key in sorted((p.name for p in store.iterdir() if p.is_dir() and p.name.isdigit()), key=int):
            path = store / key / "zarr.json"
            meta = group_meta(path)
            a = meta.get("attributes", {})
            if a.get("dataset") == old:
                a["dataset"] = new
                if "source_shard" in a:
                    a["source_shard"] = renamed_shard(a["source_shard"], old, new)
                writes[path] = meta_text(meta)
                summary["groups"] += 1
            summary["groups labelled"] += a.get("dataset") == new
        if old in datasets or any(b.get("dataset") == old for b in attrs.get("buckets", [])):
            attrs["datasets"] = sorted({new if d == old else d for d in datasets})
            for b in attrs.get("buckets", []):
                if b.get("dataset") == old:
                    b["dataset"] = new
                b["shard"] = renamed_shard(b.get("shard", ""), old, new)
            writes[store / "zarr.json"] = meta_text(root)
            summary["root"] = True

    side = side_files(store)
    for name, id_col, shard_col, key in (("buckets.csv", "dataset", "shard", "buckets rows"),
                                         ("manifest.csv", "dataset_id", None, "manifest rows")):
        if side[name].is_file():
            text, summary[key] = relabel_csv(side[name], old, new, id_col, shard_col)
            if text is not None:
                writes[side[name]] = text
        else:
            print(f"   no {side[name].name}: skipped")
    if side["CONVERSION_REPORT.md"].is_file():
        report = side["CONVERSION_REPORT.md"].read_text()
        lines = sum(bool(id_pattern(old).search(l)) for l in report.splitlines())
        if lines:
            writes[side["CONVERSION_REPORT.md"]] = id_pattern(old).sub(new, report)
            summary["report lines"] = lines
    for plan in plans:
        text, n = relabel_csv(plan, old, new, "dataset", "shard_id", "\t")
        if text is not None:
            writes[plan] = text
            summary["plan rows"] += n
    if parts is not None:
        for p in sorted(parts.iterdir()):
            if not (p.is_dir() and (p.name.startswith(f"{old}_") or p.name.startswith(f"{new}_"))):
                continue
            inside = relabel_part(p, old, new)         # paths under the old name: written before the folder moves
            writes.update(inside)
            summary["part files"] += len(inside)
            if p.name.startswith(f"{old}_"):
                target = parts / renamed_shard(p.name, old, new)
                if target.exists():
                    raise SystemExit(f"{target} exists; refusing to rename {p.name} onto it")
                summary["parts"].append((p, target))

    store_tag = "side files of " if side_only else ""
    w = max(27, *(len(f.name) + 2 for f in side.values()))
    print(f"relabel {old} -> {new} in {store_tag}{store}{'  (dry run: nothing written)' if dry_run else ''}")
    if not side_only:
        print(f"   {'bucket groups changed':<{w}}{summary['groups']} (labelled {new} afterwards: {summary['groups labelled']})")
        print(f"   {'root attributes':<{w}}{'changed' if summary['root'] else 'unchanged'}")
    print(f"   {side['buckets.csv'].name:<{w}}{summary['buckets rows']} rows changed")
    print(f"   {side['manifest.csv'].name:<{w}}{summary['manifest rows']} rows changed")
    print(f"   {side['CONVERSION_REPORT.md'].name:<{w}}{summary['report lines']} lines changed")
    if plans:
        print(f"   {'shard lists':<{w}}{summary['plan rows']} rows changed in {len(plans)} file(s)")
    if parts is not None:
        print(f"   {'part folders renamed':<{w}}{len(summary['parts'])}")
        print(f"   {'part files rewritten':<{w}}{summary['part files']}")
    if not writes and not summary["parts"]:
        print("   nothing to change")
    if dry_run:
        return summary
    for path, text in writes.items():
        write_atomic(path, text)
    for src, dst in summary["parts"]:
        os.rename(src, dst)
    print(f"relabel done: {len(writes)} file(s) rewritten, {len(summary['parts'])} folder(s) renamed")
    return summary


LICENCE_URLS = {
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-SA-4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
    "CC-BY-NC-4.0": "https://creativecommons.org/licenses/by-nc/4.0/",
    "CC-BY-NC-SA-4.0": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
    "GPL-3.0": "https://www.gnu.org/licenses/gpl-3.0.html",
}


def source_url(dataset: str) -> str:
    """The dataset's page: OpenNeuro for ds ids (the original even when EEGDash serves the NEMAR twin), NEMAR otherwise."""
    if re.fullmatch(r"ds\d+", dataset):
        return f"https://openneuro.org/datasets/{dataset}"
    return f"https://nemar.org/dataexplorer/detail?dataset_id={dataset}"


def licence(store: Path, table: Path, dry_run: bool = False) -> dict:
    """Plan the licence attributes of every bucket and the root, refuse a dataset without a known licence, then write."""
    licences = {r["dataset_id"]: r.get("licence", "").strip() for r in read_csv(table)}
    for store_id, ours in TABLE_IDS.items():           # a bucket labelled nm000289 takes the table's icare row
        if ours in licences:
            licences.setdefault(store_id, licences[ours])
    root = group_meta(store / "zarr.json")
    if root.get("consolidated_metadata"):
        raise SystemExit(f"{store}: consolidated metadata present; licence would leave it stale")
    keys = sorted((p.name for p in store.iterdir() if p.is_dir() and p.name.isdigit()), key=int)
    metas = {k: group_meta(store / k / "zarr.json") for k in keys}
    used = sorted({m.get("attributes", {}).get("dataset", "") for m in metas.values()})
    bad = [f"{d}: not in {table.name}" if d not in licences else f"{d}: no licence" if not licences[d]
           else f"{d}: licence {licences[d]} has no known URL" for d in used
           if d not in licences or licences[d] not in LICENCE_URLS]
    if bad:
        raise SystemExit(f"{store}: refusing, nothing written:\n   " + "\n   ".join(bad))
    writes: dict[Path, str] = {}
    for k, meta in metas.items():
        a = meta.setdefault("attributes", {})
        before = meta_text(meta)
        d = a["dataset"]
        a.update(licence=licences[d], licence_url=LICENCE_URLS[licences[d]], source=source_url(d))
        if meta_text(meta) != before:
            writes[store / k / "zarr.json"] = meta_text(meta)
    attrs = root.setdefault("attributes", {})
    before = meta_text(root)
    attrs.update(licence="other", licences={d: licences[d] for d in used}, licence_file="LICENSES.csv")
    if meta_text(root) != before:
        writes[store / "zarr.json"] = meta_text(root)
    per = Counter(licences[metas[k]["attributes"]["dataset"]] for k in keys)
    print(f"licence {store} from {table}{'  (dry run: nothing written)' if dry_run else ''}")
    print(f"   {len(used)} datasets, {len(keys)} buckets")
    for lic, n in sorted(per.items(), key=lambda x: -x[1]):
        print(f"   {lic:<18}{sum(licences[d] == lic for d in used):>4} datasets {n:>5} buckets")
    print(f"   {len(writes)} zarr.json file(s) to rewrite" if writes else "   nothing to change")
    if not dry_run:
        for path, text in writes.items():
            write_atomic(path, text)
        print(f"licence done: {len(writes)} file(s) rewritten")
    return {"datasets": len(used), "buckets": len(keys), "rewritten": 0 if dry_run else len(writes),
            "planned": len(writes), "per_licence": dict(per)}


def main(argv: list[str] | None = None) -> None:
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("merge", "relabel", "licence", "-h", "--help"):
        argv.insert(0, "merge")                        # the documented merge lines carry no subcommand
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge", help="publish the ordered Zarr parts in a new release directory")
    m.add_argument("--parts", type=Path, required=True, help="root directory of converted parts")
    m.add_argument("--shards", type=Path, required=True, help="ordered shard list TSV")
    m.add_argument("--out", type=Path, required=True, help="parent directory of the new release")
    m.add_argument("--name", required=True)
    m.add_argument("--base", type=Path, help="Zarr store of an existing release")
    m.add_argument("--link", choices=LINK_MODES, default="hard")
    r = sub.add_parser("relabel", help="rename a dataset id in a merged Zarr store and its side files")
    r.add_argument("--store", required=True, help="<out>/<name>.zarr; the side files beside it are found from the name")
    r.add_argument("--from", dest="old", required=True, help="the id the store records, e.g. i-care")
    r.add_argument("--to", dest="new", required=True, help="the new id, e.g. nm000289")
    r.add_argument("--parts", default=None, help="rename the part folders <from>_NNN here to <to>_NNN; rewrite the id "
                                                "inside them and inside parts already named <to>_NNN")
    r.add_argument("--plans", nargs="*", default=[], help="shard lists (TSV) naming those parts, rewritten to match")
    r.add_argument("--side-only", action="store_true", help="rewrite the side files only (no store needed)")
    r.add_argument("--dry-run", action="store_true", help="print what would change, write nothing")
    lc = sub.add_parser("licence", help="write each dataset's licence into the bucket and root attributes of a Zarr store")
    lc.add_argument("--store", required=True, help="<out>/<name>.zarr")
    lc.add_argument("--table", required=True, help="the corpus table with dataset_id and licence, e.g. corpus/eegdash-corpus-v1.csv")
    lc.add_argument("--dry-run", action="store_true", help="print what would change, write nothing")
    a = ap.parse_args(argv)
    if a.cmd == "licence":
        licence(Path(a.store), Path(a.table), a.dry_run)
        return
    if a.cmd == "relabel":
        relabel(Path(a.store), a.old, a.new, a.dry_run, Path(a.parts) if a.parts else None,
                [Path(p) for p in a.plans], a.side_only)
        return
    names = [row["shard_id"] for row in read_csv(a.shards, delimiter="\t")]
    if any(Path(name).name != name or name in ("", ".", "..") for name in names):
        m.error("shard IDs must be plain directory names")
    parts = [a.parts / name for name in names]
    try:
        report = merge_parts(parts, a.out, a.name, base=a.base, link=a.link)
    except ValueError as err:
        m.error(str(err))
    print(json.dumps(report.to_dict(), indent=1))



if __name__ == "__main__":
    main()
