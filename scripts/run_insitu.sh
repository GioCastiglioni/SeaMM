#!/bin/bash
#SBATCH --job-name=SeaMMInSitu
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

# In-distribution experiments on GEO-Bench-2 (So2Sat, BEN-v2, CloudSEN12, KuroSiwo, PASTIS) and CropTypeMapping South
# Sudan: CoMM (method=cr) pretraining of SeasonalMM with every (season, sensor) as a modality, frozen probing (PANGAEA
# protocol), fine-tuning and the same architecture trained from scratch (OlmoEarth recipe). Run directories:
#   RUN_ROOT/<dataset>_cr_8mod[_<input>][_vitb]_seed<seed>/{pretrain, downstream[_lr<lr>], finetune_lr<lr>}
#   RUN_ROOT/<dataset>_scratch[_<input>][_vitb]_seed<seed>/scratch_lr<lr>
# Pick the lr of a sweep by val_best in test_metrics.json.
# INPUTS for pastis and croptype_ss: pangaea6 (6 dates covering the seasons; an L-TAE per stem pools each season)
# and/or composites (one season composite per sensor, from scripts/composite_cache.sbatch). so2sat, benv2, cloudsen12
# (S2 only) and kuro_siwo (post-event S1 only) have one date and run with pangaea6 only; images larger than the encoder
# input (CloudSEN12, 512 px) are cropped in pretraining and training and tiled at evaluation (preprocessing seg_crop).
# Environment (defaults): DATASETS ("so2sat benv2 cloudsen12 kuro_siwo pastis croptype_ss"), INPUTS (pangaea6),
# STAGES ("pretrain downstream"; also finetune, scratch), PROBE_LRS (1e-4), LRS ("1e-4 5e-4 1e-3"), UNFREEZE_AT (0.2),
# BATCH (8), PRE_EPOCHS (100), DOWN_EPOCHS (80), WARMUP (5), MASKS (comm), SEED (0), RUN_ROOT (results/insitu),
# USE_WANDB (true), WANDB_PROJECT (SeaMM-GB2), PARALLEL (1; runs sharing the GPU, logs in RUN_ROOT/logs), JOB_HOURS
# (23.5), RESUME (1: continue the runs a previous job stopped; completed stages are skipped), FUSION (vit_t; vit_b:
# ViT-B fusion transformer, run names get _vitb and pretraining uses gradient checkpointing to fit one GPU).
#   sbatch --comment="..." scripts/run_insitu.sh
#   STAGES="finetune scratch" PARALLEL=6 sbatch --cpus-per-task=32 --mem=240G --comment="..." scripts/run_insitu.sh

pwd; hostname; date
source scripts/env.sh
check_comment
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

MASKS=${MASKS:-comm}
DATASETS=${DATASETS:-"so2sat benv2 cloudsen12 kuro_siwo pastis croptype_ss"}
SEED=${SEED:-0}
RUN_ROOT=${RUN_ROOT:-$SEAMM_OUTPUT/insitu}
USE_WANDB=${USE_WANDB:-true}
WANDB_PROJECT=${WANDB_PROJECT:-SeaMM-GB2}
WARMUP=${WARMUP:-5}
STAGES=${STAGES:-"pretrain downstream"}
LRS=${LRS:-"1e-4 5e-4 1e-3"}
PROBE_LRS=${PROBE_LRS:-1e-4}
UNFREEZE_AT=${UNFREEZE_AT:-0.2}
BATCH=${BATCH:-8}
FUSION=${FUSION:-vit_t}
case $FUSION in vit_t|vit_b) ;; *) echo "unknown fusion $FUSION (vit_t | vit_b)"; exit 1 ;; esac
INPUTS=${INPUTS:-${INPUT:-pangaea6}}
for INPUT in $INPUTS; do
    case $INPUT in pangaea6|composites) ;; *) echo "unknown input $INPUT (pangaea6 | composites)"; exit 1 ;; esac
done
RUN=(python -m seamm.run)

# Each run gets the time left in the job as task.trainer.time_budget_hours, so it stops cleanly before the wall time.
JOB_START=$(date +%s)
JOB_HOURS=${JOB_HOURS:-23.5}
budget_args() {
    local left
    left=$(python3 -c "print(round(${JOB_HOURS} - ($(date +%s) - ${JOB_START}) / 3600 - 0.25, 2))")
    echo "task.trainer.time_budget_hours=$left"
    if [ -n "${RESUME:-}" ]; then echo "resume=true"; fi
}
PARALLEL=${PARALLEL:-1}
if [ "$PARALLEL" -gt 1 ]; then
    WORKERS=$(( ${SLURM_CPUS_PER_TASK:-16} / PARALLEL - 1 ))
    [ "$WORKERS" -lt 2 ] && WORKERS=2
else
    WORKERS=$(( ${SLURM_CPUS_PER_TASK:-14} - 2 ))
fi

MODEL=(
model/stem=alexnet
model.stem.truncate=conv5
model/fusion=$FUSION
'model.input_bands=${dataset.bands}'
model.input_size=224
)
COMMON=(
seed=$SEED
num_workers=$WORKERS
)
PRE_OPT=(
batch_size=64
optimizer.lr=3e-4
optimizer.weight_decay=1e-4
lr_scheduler.warmup_epochs=$WARMUP
task.trainer.n_epochs=${PRE_EPOCHS:-100}
)
if [ "$FUSION" = vit_b ]; then PRE_OPT+=(model.fusion.grad_checkpointing=true); fi  # batch 64 on one GPU
DOWN_OPT=(  # PANGAEA; the lr comes from PROBE_LRS
batch_size=$BATCH
optimizer.weight_decay=5e-2
lr_scheduler=multistep
'lr_scheduler.milestones=[0.6,0.9]'
lr_scheduler.gamma=0.1
lr_scheduler.warmup_epochs=0
task.trainer.n_epochs=${DOWN_EPOCHS:-80}
)
FT_OPT=(  # OlmoEarth; the lr comes from LRS
batch_size=$BATCH
optimizer.weight_decay=5e-2
lr_scheduler=plateau
task.trainer.n_epochs=${DOWN_EPOCHS:-80}
finetune=true
)

wandb_args() {  # wandb_args <run> <dataset> <modality> <stage> [<method tag>]
    echo "use_wandb=$USE_WANDB wandb_project=$WANDB_PROJECT task.trainer.wandb_name=${1}_${4}" \
         "+task.trainer.wandb_kwargs={group:${1},job_type:${4},tags:[insitu,${5:-cr},${2},${3},${4}]}"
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

probe_stage() {  # probe_stage <lr>: downstream for PANGAEA's 1e-4, downstream_lr<lr> otherwise
    if [ "$1" = 1e-4 ]; then echo downstream; else echo "downstream_lr$1"; fi
}

run_dataset() {  # run_dataset <run> <dataset> <modality>: pretraining, then frozen probing
    local run=$1 name=$2 modality=$3
    local exp="$RUN_ROOT/$run"
    if [[ " $STAGES " == *" pretrain "* ]] && [ -f "$exp/pretrain/COMPLETED" ]; then
        echo "$name: pretraining already done"
    elif [[ " $STAGES " == *" pretrain "* ]]; then
        echo; echo "######## $name: pretraining ($(date +%T))"
        "${RUN[@]}" --config-name=pretrain "${MODEL[@]}" "${DATA[@]}" "${PRE[@]}" \
            "${COMMON[@]}" "${PRE_OPT[@]}" method=cr \
            exp_dir="$exp/pretrain" $(wandb_args "$run" "$name" "$modality" pretrain) $(budget_args) \
            || { echo "$name pretraining failed or stopped (resume with RESUME=1)"; return 1; }
    fi
    [[ " $STAGES " == *" downstream "* ]] || return 0
    if [ ! -f "$exp/pretrain/COMPLETED" ]; then
        echo "$name: the pretraining of $run has not completed; no probing"
        return 1
    fi
    local lr stage
    for lr in $PROBE_LRS; do
        stage=$(probe_stage "$lr")
        if [ -f "$exp/$stage/test_metrics.json" ]; then
            echo "$name: $stage already done"
            continue
        fi
        echo; echo "######## $name: $stage ($(date +%T))"
        "${RUN[@]}" --config-name=train "${MODEL[@]}" "${DATA[@]}" "${DOWN[@]}" \
            "${COMMON[@]}" "${DOWN_OPT[@]}" optimizer.lr=$lr pretrained="$exp/pretrain/encoder.pth" finetune=false \
            exp_dir="$exp/$stage" $(wandb_args "$run" "$name" "$modality" "$stage") $(budget_args) \
            || echo "$name $stage failed or stopped (resume with RESUME=1)"
    done
}

supervised() {  # supervised <run> <dataset> <finetune | scratch> <lr>; finetune reads <run>/pretrain/encoder.pth
    local run=$1 name=$2 stage=$3 lr=$4 init tag=cr
    if [ "$stage" = finetune ]; then
        [ -f "$RUN_ROOT/$run/pretrain/COMPLETED" ] || { echo "$name: the pretraining of $run has not completed"; return 1; }
        init=(pretrained="$RUN_ROOT/$run/pretrain/encoder.pth" unfreeze_at=$UNFREEZE_AT)
    else
        init=(pretrained=null unfreeze_at=0)
        tag=supervised
    fi
    if [ -f "$RUN_ROOT/$run/${stage}_lr$lr/test_metrics.json" ]; then
        echo "$name: $stage lr $lr already done"
        return 0
    fi
    echo; echo "######## $name: $stage, lr $lr ($(date +%T))"
    "${RUN[@]}" --config-name=train "${MODEL[@]}" "${DATA[@]}" "${DOWN[@]}" "${COMMON[@]}" "${FT_OPT[@]}" \
        optimizer.lr=$lr "${init[@]}" exp_dir="$RUN_ROOT/$run/${stage}_lr$lr" \
        $(wandb_args "$run" "$name" 8mod "${stage}_lr$lr" $tag) $(budget_args) \
        || { echo "$name $stage lr $lr failed or stopped (resume with RESUME=1)"; return 1; }
}

input_tag() {  # input_tag <dataset>: _<INPUT> for the series datasets, nothing for the single-date ones
    case $1 in so2sat|benv2|cloudsen12|kuro_siwo) ;; *) echo "_${INPUT}" ;; esac
}

fusion_tag() {  # _vitb for the ViT-B fusion, nothing for the default ViT-T
    if [ "$FUSION" != vit_t ]; then echo "_${FUSION/_/}"; fi
}

run_name() {  # run_name <dataset>: the pretraining run
    local masks=""
    if [ "$MASKS" != comm ]; then masks="_${MASKS}"; fi
    echo "${1}_cr_8mod$(input_tag "$1")${masks}$(fusion_tag)_seed${SEED}"
}

dataset_args() {  # sets DATA, PRE and DOWN for <dataset>; returns 1 if unknown, 2 if single-date with INPUT != pangaea6
    local pool=mean pre=pretrain_insitu
    case $1 in so2sat|benv2|cloudsen12|kuro_siwo) if [ "$INPUT" != pangaea6 ]; then return 2; fi ;; esac
    case $1 in
    so2sat) DATA=(dataset=gb2_so2sat temporal=fixed_slot)  # no dates: the frame goes to one fixed season
            DOWN=(task=classification preprocessing=cls_default decoder=cls_linear criterion=cross_entropy
                  val_batch_size=64) ;;
    benv2) DATA=(dataset=gb2_benv2 temporal=date_slot)
           DOWN=(task=multilabel preprocessing=cls_default decoder=cls_linear criterion=bce val_batch_size=64) ;;
    cloudsen12|kuro_siwo)
           DATA=(dataset=gb2_$1 temporal=date_slot)
           DOWN=(task=segmentation preprocessing=seg_crop decoder=upernet criterion=cross_entropy
                 val_batch_size=$BATCH)
           pre=pretrain_insitu_crop ;;
    pastis|croptype_ss)
           if [ "$1" = pastis ]; then DATA=(dataset=gb2_pastis); else DATA=(dataset=croptype_ss); fi
           if [ "$INPUT" = pangaea6 ]; then DATA+=(temporal=pangaea6); pool=ltae
           else DATA=("${DATA[0]}_cached" temporal=season_composite); fi
           DOWN=(task=segmentation preprocessing=seg_default decoder=upernet criterion=cross_entropy
                 val_batch_size=$BATCH) ;;
    *) return 1 ;;
    esac
    DATA+=(model.sensor_fusion=tokens model.group_axis=season_sensor model.slot_pool=$pool)
    PRE=(preprocessing=$pre method/masks=$MASKS method.views.sensor_dropout.sar=0.0)
}

for INPUT in $INPUTS; do
    for name in $DATASETS; do
        dataset_args "$name"
        rc=$?
        if [ $rc -eq 2 ]; then
            echo "$name has one date: it runs with INPUTS=pangaea6 only"
        elif [ $rc -ne 0 ]; then
            echo "unknown dataset $name"
        elif [[ " $STAGES " == *" pretrain "* || " $STAGES " == *" downstream "* ]]; then
            run=$(run_name "$name")
            launch "$run" run_dataset "$run" "$name" 8mod
        fi
    done
done
wait

if [[ " $STAGES " == *" finetune "* || " $STAGES " == *" scratch "* ]]; then
    for INPUT in $INPUTS; do
        for name in $DATASETS; do
            dataset_args "$name" || continue
            for lr in $LRS; do
                if [[ " $STAGES " == *" finetune "* ]]; then
                    run=$(run_name "$name")
                    launch "${run}_finetune_lr$lr" supervised "$run" "$name" finetune "$lr"
                fi
                if [[ " $STAGES " == *" scratch "* ]]; then
                    run="${name}_scratch$(input_tag "$name")$(fusion_tag)_seed${SEED}"
                    launch "${run}_lr$lr" supervised "$run" "$name" scratch "$lr"
                fi
            done
        done
    done
    wait
fi
date
