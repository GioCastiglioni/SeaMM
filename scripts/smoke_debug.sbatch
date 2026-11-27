#!/bin/bash
#SBATCH --job-name=seamm_smoke
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=debug
#SBATCH --time=01:00:00
#SBATCH --mail-type=NONE
#SBATCH --mem=64G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --nodelist=peteroa
#SBATCH --gres=gpu:1
#
# Smoke test on one GPU: a few ReMM pretraining steps streaming SSL4EO, then a few downstream steps
# on the synthetic dataset (season-composite UperNet and per-date) from the produced encoder.pth.
# Outputs go to $SEAMM_OUTPUT/smoke_<jobid>. Extra arguments are appended to the pretraining overrides.
#   sbatch --comment="SeaMM smoke: pretrain + synthetic probes before the first real run" scripts/smoke_debug.sbatch

set -euo pipefail
pwd; hostname; date
source scripts/env.sh
check_comment

EXP="$SEAMM_OUTPUT/smoke_${SLURM_JOB_ID:-local}"
MODEL=(model/fusion=vit_t)
PORT=$(free_port)

torchrun --nnodes=1 --nproc_per_node=1 --master_port="$PORT" -m seamm.run --config-name=pretrain \
    "${MODEL[@]}" method=remm batch_size=16 num_workers=4 val_num_workers=2 \
    dataset.shuffle_buffer=20 dataset.shuffle_initial=5 \
    task.trainer.n_epochs=2 task.trainer.steps_per_epoch=10 task.trainer.val_steps=3 \
    task.trainer.log_interval=5 lr_scheduler.warmup_epochs=0 \
    exp_dir="$EXP/pretrain" "$@"

for TEMPORAL in season_composite per_date; do
    if [ "$TEMPORAL" = per_date ]; then DEC=per_date_upernet; else DEC=upernet; fi
    PORT=$(free_port)
    torchrun --nnodes=1 --nproc_per_node=1 --master_port="$PORT" -m seamm.run --config-name=train \
        "${MODEL[@]}" dataset=synthetic 'dataset.frames={optical:[6,12],sar:[6,12]}' \
        'dataset.length={train:160,val:40,test:40}' temporal=$TEMPORAL decoder=$DEC \
        batch_size=8 num_workers=4 val_num_workers=2 \
        pretrained="$EXP/pretrain/encoder.pth" task.trainer.n_epochs=1 task.trainer.steps_per_epoch=20 \
        task.evaluator.max_steps=5 task.trainer.log_interval=5 lr_scheduler.warmup_epochs=0 \
        exp_dir="$EXP/synthetic_$TEMPORAL"
done
date
