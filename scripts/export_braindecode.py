"""Export a slice of a REVE bucket to Braindecode's native Zarr format."""

from __future__ import annotations

import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import zarr
from braindecode.datasets import BaseConcatDataset, WindowsDataset
from braindecode.datautil.hub_formats import convert_to_zarr
from mne.io.constants import FIFF


def export_braindecode(
    source: str | Path | zarr.abc.store.Store,
    out: str | Path,
    bucket: int,
    *,
    start: int = 0,
    count: int,
) -> Path:
    """Copy selected windows through Braindecode's writer without editing the release.

    Signals are stored in volts with channels before time. Crop offsets are
    relative to the source session at the corpus sampling rate. MNE event
    samples are relative to the export. Target -1 marks unlabeled windows.
    """
    root = zarr.open_group(source, mode="r", zarr_format=3, use_consolidated=False)
    if root.attrs.get("format") != "reve-samples" or root.attrs.get("units") != "uV":
        raise ValueError("expected a REVE corpus store in microvolts")
    if bucket < 0 or str(bucket) not in root:
        raise ValueError(f"unknown bucket {bucket}")
    group = root[str(bucket)]
    n_windows, window, _ = group["data"].shape
    stop = start + count
    if start < 0 or count < 1 or stop > n_windows:
        raise ValueError(f"select a non-empty range within bucket {bucket} ({n_windows} windows)")

    out = Path(out)
    local = root.store.root if isinstance(root.store, zarr.storage.LocalStore) else None
    if local is not None and out.resolve().is_relative_to(local.resolve()):
        raise ValueError("the export must lie outside the source store")
    info = mne.create_info(group.attrs["channels"], root.attrs["sfreq"], "eeg")
    for ch, xyz in zip(info["chs"], group["positions"][:], strict=True):
        ch["loc"][:3] = xyz
        # REVE positions are in the bank's frame, with no head transform.
        ch["coord_frame"] = FIFF.FIFFV_COORD_UNKNOWN
    indices = np.arange(start, stop)
    session_ids = group["session"][start:stop]
    sessions = group.attrs["sessions"]
    ends = np.cumsum([session["n_samples"] for session in sessions])
    if (
        not len(ends)
        or ends[-1] != n_windows
        or not np.array_equal(session_ids, np.searchsorted(ends, indices, side="right"))
    ):
        raise ValueError(f"bucket {bucket}: inconsistent session index")
    within_session = indices - np.r_[0, ends[:-1]][session_ids]
    metadata = pd.DataFrame(
        {
            "target": -1,
            "i_window_in_trial": within_session,
            "i_start_in_trial": within_session * window,
            "i_stop_in_trial": (within_session + 1) * window,
            "session_index": session_ids,
            "source_file": [sessions[i]["file"] for i in session_ids],
            "corpus_window": indices,
        }
    )
    samples = group["data"][start:stop].transpose(0, 2, 1).astype(np.float64)
    samples *= 1e-6
    events = np.column_stack((np.arange(count) * window, np.zeros(count, int), np.ones(count, int)))
    epochs = mne.EpochsArray(samples, info, events=events, event_id={"unlabeled": 1}, metadata=metadata, verbose=False)
    description = {"dataset": group.attrs["dataset"], "bucket": bucket}
    for key in ("licence", "licence_url", "source", "position_bank_sha256"):
        if key in group.attrs:
            description[key] = group.attrs[key]
    windows = WindowsDataset(epochs, description=description)
    return convert_to_zarr(BaseConcatDataset([windows]), out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="local REVE Zarr store")
    parser.add_argument("out", type=Path, help="new Braindecode Zarr store")
    parser.add_argument("--bucket", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, required=True, help="number of windows to export")
    args = parser.parse_args()
    print(export_braindecode(args.source, args.out, args.bucket, start=args.start, count=args.count))


if __name__ == "__main__":
    main()
