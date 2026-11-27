#!/bin/bash
#SBATCH --job-name=seamm_weights
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=cpu-only
#SBATCH --time=02:00:00
#SBATCH --mail-type=NONE
#SBATCH --mem=4G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#
# Downloads pretrained weights of the reference models (CPU only) to $SEAMM_WEIGHTS/<name>. Arguments
# are model names of tools/download_weights.py.
#   sbatch --comment="SeaMM: reference model weights" scripts/download_weights.sbatch croma_large dofa_base

set -euo pipefail
pwd; hostname; date
source scripts/env.sh
check_comment
export CUDA_VISIBLE_DEVICES=""
python tools/download_weights.py "$@" --dest "$SEAMM_WEIGHTS"
du -sh "$SEAMM_WEIGHTS"/*
date
