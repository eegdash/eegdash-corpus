#!/bin/bash
# Pretrain REVE-Base from scratch on eegdash-corpus-reve-v0 with training/ (braindecode and EEGDash) and the baseline's
# settings, configs/reve-base.yaml (17 epochs, peak learning rate 2.4e-4, global batch 300 (REVE's term; 16 x 300 /
# channels samples per GPU), betas 0.9 and 0.95; the first three are the paper's too).
#
#   DATA=/data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr CKPT=/ckpt/reve-base-reve-v0 bash pretrain.sh
#
# One machine: every GPU it has is used (GPUS=2 uses two). Several machines (the baseline: 16 GPUs on 4 machines): run
# the same line once on each machine, with the number of machines, this machine's index and the first machine's name:
#
#   NNODES=4 NODE_RANK=0 MAIN_HOST=node01 DATA=... CKPT=... bash pretrain.sh     # on node01; NODE_RANK=1, 2, 3 on the others
#
# SEED (default 1) seeds the weights and the batch order. Any other setting of configs/reve-base.yaml is a key=value
# after the command (bash pretrain.sh trainer.mixed_precision=bf16 data.num_workers=16). Run again with the same CKPT,
# SEED, settings and number of GPUs, it continues after the last saved epoch. It writes $CKPT/run/encoder.pth (the pretrained encoder)
# and $CKPT/run/loss.csv.
set -euo pipefail
cd "$(dirname "$0")"
: "${DATA:?set DATA to the eegdash-corpus-reve-v0.zarr store (download.sh prints it)}"
: "${CKPT:?set CKPT to a directory for the checkpoints}"

GPUS=${GPUS:-$(nvidia-smi -L | wc -l)}                    # the GPUs of this machine
NNODES=${NNODES:-1}
NPROC=$((NNODES * GPUS))                                  # processes over all machines, one per GPU
ARGS=(--num_processes "$NPROC" --num_machines "$NNODES")
if [ "$NPROC" -gt 1 ]; then ARGS+=(--multi_gpu); fi       # stated, not left to a saved `accelerate config`
if [ "$NNODES" -gt 1 ]; then                              # where the machines find each other
  : "${MAIN_HOST:?several machines: set MAIN_HOST to the name of the first machine}"
  : "${NODE_RANK:?several machines: set NODE_RANK to the index of this machine, 0 on the first}"
  ARGS+=(--machine_rank "$NODE_RANK" --main_process_ip "$MAIN_HOST" --main_process_port 29500)
fi
exec accelerate launch "${ARGS[@]}" -m training.train --config configs/reve-base.yaml \
    data.path="$DATA" out="$CKPT" run=run seed="${SEED:-1}" "$@"
