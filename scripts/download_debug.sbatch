#!/bin/bash
#SBATCH --job-name=seamm_download
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=debug
#SBATCH --time=01:00:00
#SBATCH --mail-type=NONE
#SBATCH --mem=8G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#
# Downloads GEO-Bench-2 datasets (arguments) to $SEAMM_DATA/geobench2/<name>; resumable.
#   sbatch --comment="SeaMM: download GEO-Bench-2 PASTIS + BEN-v2 for in-distribution pretraining" \
#       scripts/download_debug.sbatch pastis benv2

set -euo pipefail
pwd; hostname; date
source scripts/env.sh
check_comment
export CUDA_VISIBLE_DEVICES=""
python tools/download_geobench2.py "$@" --dest "$SEAMM_DATA/geobench2" --parallel 4
du -sh "$SEAMM_DATA"/geobench2/*
date
