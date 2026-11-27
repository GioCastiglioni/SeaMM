#!/bin/bash
#SBATCH --job-name=seamm_cache
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=cpu-only
#SBATCH --time=02:00:00
#SBATCH --mail-type=NONE
#SBATCH --mem=96G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#
# Precomputes the season composites of a dataset (tools/composite_cache.py) read by dataset=<name>_cached;
# ends with a raw-vs-cache check of the training preprocessing per split. Arguments go to the tool.
#   sbatch --comment="CropTypeMapping season composites" scripts/composite_cache.sbatch --dataset croptype_ss

set -euo pipefail
pwd; hostname; date
source scripts/env.sh
check_comment
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
python tools/composite_cache.py --workers 31 "$@"
date
