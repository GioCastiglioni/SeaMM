#!/bin/bash
#SBATCH --job-name=seamm_pre
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=regular
#SBATCH --mail-type=NONE
#SBATCH --mem=200G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --nodelist=peteroa
#SBATCH --time=1-00:00:00
#SBATCH --gres=gpu:2
#
# Pretraining on SSL4EO-S12 v1.1; arguments are Hydra overrides of configs/pretrain.yaml
# (batch_size is per GPU). Example:
#   sbatch -J pre_remm --comment="ReMM alexnet+vit_s on SSL4EO, 100 epochs, first 23 h" \
#       scripts/pretrain.sbatch method=remm batch_size=128 num_workers=8 task.trainer.n_epochs=100 \
#       task.trainer.time_budget_hours=23 optimizer.lr=3e-4
# Continue a run that stopped on the time budget:
#   sbatch -J pre_remm --comment="ReMM ... continued" scripts/pretrain.sbatch method=remm ... \
#       exp_dir=results/<run> resume=true

set -euo pipefail
pwd; hostname; date
source scripts/env.sh
check_comment

NPROC=$(n_gpus)
PORT=$(free_port)
torchrun --nnodes=1 --nproc_per_node="$NPROC" --master_port="$PORT" -m seamm.run --config-name=pretrain "$@"
date
