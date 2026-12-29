#!/bin/bash
# pretrain.sh on a Slurm cluster: one task per machine, each running pretrain.sh with its index. An example: set the
# lines below for your site (an account, a partition, its GPU option), then, from this repository's folder:
#
#   DATA=/data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr CKPT=/ckpt/reve-base-reve-v0 sbatch pretrain.sbatch
#
# The baseline: 4 machines of 4 GPUs, about 26 h on 16 V100 (reve-base-reve-v0-run2). Fewer GPUs train the same run,
# slower: gradients are accumulated to the 16-GPU batch (trainer.reference_gpus), so the learning rate stays. States are
# saved at the end of each epoch only (about 1.5 h on 16 V100, an estimated 6 h on 4): a time limit shorter than one epoch saves
# nothing. A job cut by its limit continues from its last saved epoch when the same line is submitted again, on the
# same number of GPUs (another number is refused). Settings of configs/reve-base.yaml go after the script name
# (sbatch pretrain.sbatch data.num_workers=16).
#SBATCH --job-name=reve-pretrain
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=48:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"                                # sbatch runs a copy of this file, so not dirname "$0"
: "${DATA:?set DATA to the eegdash-corpus-reve-v0.zarr store (download.sh prints it)}"
: "${CKPT:?set CKPT to a directory for the checkpoints}"
export NNODES=$SLURM_NNODES MAIN_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
[ -z "${SLURM_GPUS_ON_NODE:-}" ] || export GPUS=$SLURM_GPUS_ON_NODE   # else pretrain.sh counts them
srun --ntasks-per-node=1 ${SLURM_CPUS_PER_TASK:+--cpus-per-task=$SLURM_CPUS_PER_TASK} bash -c 'NODE_RANK=$SLURM_NODEID exec bash pretrain.sh "$@"' pretrain "$@"
