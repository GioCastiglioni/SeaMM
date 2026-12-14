#!/bin/bash
#SBATCH --job-name=SeaMMSSL4EO
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=regular
#SBATCH --mail-type=NONE
#SBATCH --mem=200G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=1-00:00:00
#SBATCH --gres=gpu:1

# Pretraining on SSL4EO-S12 v1.1 streamed from Hugging Face with the in-distribution recipe of run_insitu.sh: CoMM
# (method=cr) with every (season, sensor) as a modality, the 9 masks (8 singletons + full), batch 64, AdamW 3e-4,
# cosine with warm-up; seasons come from the dates (preprocessing pretrain_ssl4eo). Stems: STEM=terramind (frozen
# TerraMind v1 base per sensor, ViT-T fusion) or alexnet (conv5, ViT-B fusion). The run stops before an epoch
# that would not fit in the job (exit 3) and resumes from last.pth, which is kept after completion so the
# pretraining can be continued later. A chain is the same job submitted with dependencies:
#   J=$(sbatch --parsable --comment="..." scripts/run_pretrain_ssl4eo.sh)
#   J=$(sbatch --parsable --dependency=afterany:$J --comment="..." scripts/run_pretrain_ssl4eo.sh) ...
# A job whose run is already COMPLETED exits at once. Variables: STEM (terramind | alexnet), FUSION (vit_t for
# terramind, vit_b for alexnet), EPOCHS (40), WARMUP (5),
# WORKERS (16: the stream saturates at ~16 workers), SEED (0), RUN_ROOT ($SEAMM_OUTPUT/ssl4eo), JOB_HOURS (23.5),
# USE_WANDB (true), WANDB_PROJECT (SeaMM-SSL4EO), EXTRA (more Hydra overrides), DRY_RUN (print the command).

pwd; hostname; date
source scripts/env.sh
check_comment
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

STEM=${STEM:-terramind}
case $STEM in
    terramind) FUSION=${FUSION:-vit_t}; STEM_ARGS=(model/stem=terramind) ;;
    alexnet) FUSION=${FUSION:-vit_b}; STEM_ARGS=(model/stem=alexnet model.stem.truncate=conv5) ;;
    *) echo "unknown stem $STEM (terramind | alexnet)"; exit 1 ;;
esac
case $FUSION in vit_t|vit_b) ;; *) echo "unknown fusion $FUSION (vit_t | vit_b)"; exit 1 ;; esac
EPOCHS=${EPOCHS:-40}
WARMUP=${WARMUP:-5}
WORKERS=${WORKERS:-16}
SEED=${SEED:-0}
RUN_ROOT=${RUN_ROOT:-$SEAMM_OUTPUT/ssl4eo}
JOB_HOURS=${JOB_HOURS:-23.5}
USE_WANDB=${USE_WANDB:-true}
WANDB_PROJECT=${WANDB_PROJECT:-SeaMM-SSL4EO}
RUN=ssl4eo_cr_8mod_${STEM}_${FUSION/_/}_ep${EPOCHS}_seed${SEED}
EXP=$RUN_ROOT/$RUN/pretrain

if [ -f "$EXP/COMPLETED" ]; then
    echo "$RUN: pretraining already completed"
    exit 0
fi

ARGS=(
"${STEM_ARGS[@]}"
model/fusion=$FUSION
'model.input_bands=${dataset.bands}'
model.input_size=224
model.sensor_fusion=tokens
model.group_axis=season_sensor
model.slot_pool=mean
method=cr
method/masks=comm
method.views.sensor_dropout.sar=0.0
batch_size=64
num_workers=$WORKERS
val_num_workers=2
optimizer.lr=3e-4
optimizer.weight_decay=1e-4
lr_scheduler=cosine
lr_scheduler.warmup_epochs=$WARMUP
task.trainer.n_epochs=$EPOCHS
task.trainer.keep_last=true
task.trainer.time_budget_hours=$(python3 -c "print(round($JOB_HOURS - 0.25, 2))")
seed=$SEED
exp_dir=$EXP
resume=true
use_wandb=$USE_WANDB
wandb_project=$WANDB_PROJECT
task.trainer.wandb_name=${RUN}_pretrain
"+task.trainer.wandb_kwargs={group:${RUN},job_type:pretrain,tags:[ssl4eo,cr,${STEM},${FUSION},pretrain]}"
)
if [ "$FUSION" = vit_b ]; then ARGS+=(model.fusion.grad_checkpointing=true); fi  # batch 64 on one GPU
# shellcheck disable=SC2206
ARGS+=(${EXTRA:-})

if [ -n "${DRY_RUN:-}" ]; then
    echo python -m seamm.run --config-name=pretrain "${ARGS[@]}"
    exit 0
fi
python -m seamm.run --config-name=pretrain "${ARGS[@]}"
rc=$?
case $rc in
    0) echo "$RUN: pretraining completed" ;;
    3) echo "$RUN: stopped for the time budget; the next job of the chain resumes it" ;;
    *) echo "$RUN: failed with exit code $rc (the next job of the chain resumes from the last epoch)" ;;
esac
date
exit $rc
