"""Shared fixtures: a tiny store written by EEGDash's writer."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS, EVALUATION = ROOT / "scripts", ROOT / "evaluation"
for d in (SCRIPTS, EVALUATION, ROOT):  # tests import the scripts as modules, and the training package
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))


@pytest.fixture(scope="session")
def scripts_on_path():
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    return SCRIPTS


NAMES = sorted(["C3", "C4", "Cz", "F3", "F4", "Fz", "O1", "P3", "P4", "Pz"])


@pytest.fixture(scope="session")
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
