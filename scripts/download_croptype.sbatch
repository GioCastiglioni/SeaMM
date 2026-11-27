#!/bin/bash
#SBATCH --job-name=seamm_croptype
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=cpu-only
#SBATCH --time=02:00:00
#SBATCH --mail-type=NONE
#SBATCH --mem=16G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#
# Downloads CropTypeMapping tiles (official splits; S1, S2, dates, labels) from the Source Cooperative mirror (CPU only).
# Arguments go to tools/download_croptype.py.
#   sbatch --comment="CropTypeMapping South Sudan" scripts/download_croptype.sbatch --country southsudan

set -euo pipefail
pwd; hostname; date
source scripts/env.sh
check_comment
export CUDA_VISIBLE_DEVICES=""
python tools/download_croptype.py --dest "$SEAMM_DATA/croptypemapping" "$@"
du -sh "$SEAMM_DATA/croptypemapping"/*
date
