#!/bin/bash
#SBATCH --job-name=SeaMMSSL4EODown
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=regular
#SBATCH --mail-type=NONE
#SBATCH --mem=240G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=1-00:00:00
#SBATCH --gres=gpu:1

# Downstream evaluation of an SSL4EO pretraining with frozen TerraMind stems (run_pretrain_ssl4eo.sh) on PASTIS
# season composites, with the protocol of run_insitu.sh: frozen probing (PANGAEA; stage downstream), fine-tuning of
# the fusion (OlmoEarth; stage finetune) and the same architecture with the fusion trained from scratch (stage
# scratch). TerraMind stays frozen in all of them (it is outside the state dict). Pyramid: fusion layers 2, 5, 8, 11
# only (TerraMind's blocks share their 14x14 grid, so they add no resolution), every (season, sensor) unit
# concatenated on channels (8 x 192), and a 1x1 conv of the decoder takes each level to IN_PROJ channels before the
# neck rescales it.
# The encoder is a snapshot pretrain/encoder_ep<PRE_EPOCH>.pth (cp pretrain/encoder.pth after that epoch), so a
# pretraining that goes on does not change it. Run directories:
#   RUN_ROOT/PRE_RUN/pastis_composites_ep<PRE_EPOCH>/{downstream, finetune_lr<lr>}
#   RUN_ROOT/pastis_composites_scratch_terramind_vitt_seed<seed>/scratch_lr<lr>
# Variables (defaults): PRE_RUN (ssl4eo_cr_8mod_terramind_vitt_ep40_seed0), PRE_EPOCH (required by downstream and
# finetune), STAGES ("downstream finetune scratch"), PROBE_LRS (1e-4), LRS ("1e-4 5e-4 1e-3"), UNFREEZE_AT (0.2),
# IN_PROJ (768), BATCH (8), DOWN_EPOCHS (80), SEED (0), RUN_ROOT ($SEAMM_OUTPUT/ssl4eo), USE_WANDB (true),
# WANDB_PROJECT (SeaMM-SSL4EO), PARALLEL (1; runs sharing the GPU, logs in RUN_ROOT/logs), JOB_HOURS (23.5), RESUME
# (1: continue stopped runs), EXTRA (more Hydra overrides for every run), DRY_RUN (print the commands).
#   PRE_EPOCH=16 PARALLEL=7 sbatch --comment="..." scripts/run_ssl4eo_downstream.sh

pwd; hostname; date
source scripts/env.sh
check_comment
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

PRE_RUN=${PRE_RUN:-ssl4eo_cr_8mod_terramind_vitt_ep40_seed0}
STAGES=${STAGES:-"downstream finetune scratch"}
PROBE_LRS=${PROBE_LRS:-1e-4}
LRS=${LRS:-"1e-4 5e-4 1e-3"}
UNFREEZE_AT=${UNFREEZE_AT:-0.2}
BATCH=${BATCH:-8}
SEED=${SEED:-0}
RUN_ROOT=${RUN_ROOT:-$SEAMM_OUTPUT/ssl4eo}
USE_WANDB=${USE_WANDB:-true}
WANDB_PROJECT=${WANDB_PROJECT:-SeaMM-SSL4EO}
RUN=(python -m seamm.run)
if [ -n "${DRY_RUN:-}" ]; then RUN=(echo RUN); PARALLEL=1; fi

ENCODER=$RUN_ROOT/$PRE_RUN/pretrain/encoder_ep${PRE_EPOCH:-}.pth
if [[ " $STAGES " == *" downstream "* || " $STAGES " == *" finetune "* ]] && [ ! -f "$ENCODER" ]; then
    echo "no encoder snapshot $ENCODER (set PRE_EPOCH and copy pretrain/encoder.pth there)"
    exit 1
fi
DOWN_DIR=$RUN_ROOT/$PRE_RUN/pastis_composites_ep${PRE_EPOCH:-}
SCRATCH_RUN=pastis_composites_scratch_terramind_vitt_seed${SEED}

JOB_START=$(date +%s)
JOB_HOURS=${JOB_HOURS:-23.5}
budget_args() {
    local left
    left=$(python3 -c "print(round(${JOB_HOURS} - ($(date +%s) - ${JOB_START}) / 3600 - 0.25, 2))")
    echo "task.trainer.time_budget_hours=$left"
    if [ -n "${RESUME:-}" ]; then echo "resume=true"; fi
}
PARALLEL=${PARALLEL:-1}
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-16} / PARALLEL - 1 ))
[ "$WORKERS" -lt 2 ] && WORKERS=2

ARGS=(
model/stem=terramind
model/fusion=vit_t
model.input_size=224
model.sensor_fusion=tokens
model.group_axis=season_sensor
model.slot_pool=mean
model.pyramid.source=fusion
model.pyramid.group_agg=concat
decoder.in_proj=${IN_PROJ:-768}
dataset=gb2_pastis_cached
temporal=season_composite
task=segmentation
preprocessing=seg_default
decoder=upernet
criterion=cross_entropy
batch_size=$BATCH
val_batch_size=$BATCH
optimizer.weight_decay=5e-2
task.trainer.n_epochs=${DOWN_EPOCHS:-80}
seed=$SEED
num_workers=$WORKERS
)
PROBE_OPT=(lr_scheduler=multistep 'lr_scheduler.milestones=[0.6,0.9]' lr_scheduler.gamma=0.1
           lr_scheduler.warmup_epochs=0 finetune=false)
FT_OPT=(lr_scheduler=plateau finetune=true)
# shellcheck disable=SC2206
EXTRA_ARGS=(${EXTRA:-})

wandb_args() {  # wandb_args <group> <stage> <tag>
    echo "use_wandb=$USE_WANDB wandb_project=$WANDB_PROJECT task.trainer.wandb_name=${1}_${2}" \
         "+task.trainer.wandb_kwargs={group:${1},job_type:${2},tags:[ssl4eo,${3},terramind,vit_t,pastis,composites,${2}]}"
}

launch() {  # launch <log name> <command...>: in the foreground, or in the background with PARALLEL > 1
    local log=$1
    shift
    if [ "$PARALLEL" -le 1 ]; then
        "$@"
        return
    fi
    while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do wait -n; done
    mkdir -p "$RUN_ROOT/logs"
    echo "######## started $log in the background ($(date +%T)): $RUN_ROOT/logs/$log.log"
    "$@" > "$RUN_ROOT/logs/$log.log" 2>&1 &
}

run_stage() {  # run_stage <exp dir> <wandb group> <stage> <tag> <overrides...>
    local exp=$1 group=$2 stage=$3 tag=$4
    shift 4
    if [ -f "$exp/test_metrics.json" ]; then
        echo "$exp: already done"
        return 0
    fi
    echo; echo "######## $exp ($(date +%T))"
    "${RUN[@]}" --config-name=train "${ARGS[@]}" "$@" exp_dir="$exp" $(wandb_args "$group" "$stage" "$tag") \
        $(budget_args) "${EXTRA_ARGS[@]}" || echo "$exp failed or stopped (resume with RESUME=1)"
}

GROUP=${PRE_RUN}_pastis_composites_ep${PRE_EPOCH:-}
if [[ " $STAGES " == *" downstream "* ]]; then
    for lr in $PROBE_LRS; do
        stage=downstream; [ "$lr" = 1e-4 ] || stage=downstream_lr$lr
        launch "${GROUP}_$stage" run_stage "$DOWN_DIR/$stage" "$GROUP" "$stage" cr \
            "${PROBE_OPT[@]}" optimizer.lr=$lr pretrained="$ENCODER"
    done
fi
if [[ " $STAGES " == *" finetune "* ]]; then
    for lr in $LRS; do
        launch "${GROUP}_finetune_lr$lr" run_stage "$DOWN_DIR/finetune_lr$lr" "$GROUP" "finetune_lr$lr" cr \
            "${FT_OPT[@]}" optimizer.lr=$lr pretrained="$ENCODER" unfreeze_at=$UNFREEZE_AT
    done
fi
if [[ " $STAGES " == *" scratch "* ]]; then
    for lr in $LRS; do
        launch "${SCRATCH_RUN}_lr$lr" run_stage "$RUN_ROOT/$SCRATCH_RUN/scratch_lr$lr" "$SCRATCH_RUN" \
            "scratch_lr$lr" supervised "${FT_OPT[@]}" optimizer.lr=$lr pretrained=null unfreeze_at=0
    done
fi
wait
date
