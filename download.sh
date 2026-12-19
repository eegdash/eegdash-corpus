#!/bin/bash
# Download eegdash-corpus-reve-v0, the converted Zarr store and its three tables (3.75 TB, 45,261 files), through EEGDash.
#
#   bash download.sh /data                                          # prints the datasets' licence terms, downloads nothing
#   ACCEPT_LICENCES=1 bash download.sh /data                        # -> /data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr
#   ACCEPT_LICENCES=1 VERIFY=hash JOBS=32 bash download.sh /data    # checks size and SHA-256; 32 files at a time
#
# Needs EEGDash's development version, which requirements-training.txt installs (README, Quick start). The corpus has no
# licence of its own: each dataset keeps its own, and ACCEPT_LICENCES=1 accepts them. After an interruption, run the
# same line again: a file already there with the listed size (and SHA-256, with VERIFY=hash) is skipped.
set -euo pipefail
# The download needs no maths threads. On a many-core login node, torch's OpenMP and scipy's OpenBLAS, imported through
# EEGDash, each starting a thread per core can stall the imports for hours; one each, unless set already.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
OUT=${1:?usage: bash download.sh <a directory with 4 TB free>}
DEST=$OUT/eegdash-corpus-reve-v0

python - "$DEST" "$OUT" << 'PY'
import os, sys
from eegdash import EEGDashCorpus
from eegdash.corpus import LicenceTermsNotAccepted

corpus = EEGDashCorpus.from_server("eegdash-corpus-reve-v0")
try:
    report = corpus.download_zarr(sys.argv[1], accept_licences=os.environ.get("ACCEPT_LICENCES") == "1",
                                  verify=os.environ.get("VERIFY", "size"), n_jobs=int(os.environ.get("JOBS", 8)))
except LicenceTermsNotAccepted as terms:
    sys.exit(f"{terms}\nTo accept them and download: ACCEPT_LICENCES=1 bash download.sh {sys.argv[2]}")
print(f"{report.downloaded} files downloaded, {report.skipped} already there")
PY
echo "DATA=$DEST/eegdash-corpus-reve-v0.zarr"
