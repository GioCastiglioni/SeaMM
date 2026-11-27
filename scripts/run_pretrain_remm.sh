#!/bin/bash
#SBATCH --job-name=SeasonPreT
#SBATCH --comment="SeaMM ReMM pretraining on SSL4EO-S12 v1.1 (alexnet stems + ViT-S fusion, 15 season subsets)"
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

# ReMM pretraining; every choice is a Hydra override of configs/pretrain.yaml. batch_size is per
# GPU (global 2 x 128). The job stops before an epoch that would not fit in time_budget_hours;
# to continue, resubmit with the run directory and RESUME=true:
#   EXP_DIR=results/<run> RESUME=true sbatch scripts/run_pretrain_remm.sh

pwd; hostname; date
source scripts/env.sh
export TORCH_NCCL_BLOCKING_WAIT=1

EXP_DIR=${EXP_DIR:-null}
RESUME=${RESUME:-false}

PORT=$(free_port)
torchrun --nnodes=1 --nproc_per_node=2 --master_port=$PORT -m seamm.run --config-name=pretrain \
dataset=ssl4eo_web \
seasons=meteorological \
model/stem=alexnet \
model.stem.truncate=conv5 \
model/fusion=vit_s \
model.sensor_fusion=sum \
model.group_axis=season \
method=remm \
method/masks=all \
method.views.sensor_dropout.sar=0.3 \
batch_size=128 \
num_workers=12 \
val_num_workers=2 \
optimizer.lr=3e-4 \
optimizer.weight_decay=1e-4 \
lr_scheduler=cosine \
lr_scheduler.warmup_epochs=5 \
task.trainer.n_epochs=45 \
task.trainer.log_interval=50 \
task.trainer.time_budget_hours=23 \
use_wandb=true \
wandb_project=SeaMM-SSL4EO \
exp_dir=$EXP_DIR \
resume=$RESUME
date
