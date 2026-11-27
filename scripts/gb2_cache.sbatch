#!/bin/bash
#SBATCH --job-name=seamm_gb2cache
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=cpu-only
#SBATCH --time=02:00:00
#SBATCH --mail-type=NONE
#SBATCH --mem=96G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#
# Precomputes the PASTIS season composites (~7.6 GB) read by dataset=gb2_pastis_cached.
#   sbatch --comment="SeaMM: PASTIS season-composite cache for in-situ pretraining" scripts/gb2_cache.sbatch

set -euo pipefail
pwd; hostname; date
source scripts/env.sh
check_comment
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
python tools/gb2_pastis_cache.py --dest "$SEAMM_DATA/geobench2/pastis_composites" --workers 31
du -sh "$SEAMM_DATA/geobench2/pastis_composites"
date
