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
import io
import json
import os
import re
from collections import Counter
from pathlib import Path

from eegdash.corpus_merge import LINK_MODES, PART_STORE, merge_parts, write_csv as write_csv, zarr_problems as zarr_problems

# A store's dataset id -> the corpus tables' id where the two differ (corpus_tables.MANIFEST_ALIASES, kept equal by a
# test): the v1 store records I-CARE as nm000289, the tables call it icare since 2026-10-30.
TABLE_IDS = {"i-care": "icare", "nm000289": "icare"}


def read_csv(p: Path, delimiter=",") -> list[dict]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def side_files(store: Path) -> dict[str, Path]:
    """The side files beside the named store."""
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
