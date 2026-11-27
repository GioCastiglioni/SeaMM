#!/bin/bash
#SBATCH --job-name=seamm_ft
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=regular
#SBATCH --mail-type=NONE
#SBATCH --mem=128G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --nodelist=peteroa
#SBATCH --time=1-00:00:00
#SBATCH --gres=gpu:1
#
# Downstream probe / finetune from a pretrained encoder.pth; arguments are Hydra overrides of
# configs/train.yaml (the model overrides must match the pretraining run). Example:
#   sbatch -J pastis_remm --comment="PASTIS UperNet probe of the ReMM encoder, season composites" \
#       scripts/finetune.sbatch dataset=pastis temporal=season_composite decoder=upernet \
#       pretrained=results/<run>/encoder.pth finetune=false

set -euo pipefail
pwd; hostname; date
source scripts/env.sh
check_comment

NPROC=$(n_gpus)
PORT=$(free_port)
torchrun --nnodes=1 --nproc_per_node="$NPROC" --master_port="$PORT" -m seamm.run --config-name=train "$@"
date
