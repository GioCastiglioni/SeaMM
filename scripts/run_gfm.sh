#!/bin/bash
#SBATCH --job-name=SeaMMGFM
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=regular
#SBATCH --mail-type=NONE
#SBATCH --mem=160G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --nodelist=peteroa
#SBATCH --time=1-00:00:00
#SBATCH --gres=gpu:1

# Reference foundation models on GEO-Bench-2 and CropTypeMapping South Sudan, with the downstream protocol of
# scripts/run_insitu.sh: frozen probing (STAGES downstream, PANGAEA) and fine-tuning (finetune, OlmoEarth). Run
# directories: RUN_ROOT/<dataset>_<model>[_<input>]_seed<seed>/{downstream[_lr<lr>], finetune_lr<lr>}.
# Single-date models (CROMA, TerraMind, DOFA) encode every date alone and an L-TAE aggregates them; AnySat and MAESTRO
# read the dates with their own temporal mechanism. INPUTS for pastis and croptype_ss as in run_insitu.sh; the
# single-date datasets (so2sat, benv2, cloudsen12, kuro_siwo) run with pangaea6 only. On the single-sensor ones CROMA
# uses the ViT of that sensor alone; images larger than the encoder input are cropped in training and tiled at
# evaluation (preprocessing seg_crop), AnySat and MAESTRO with 224 px windows.
# Environment (defaults): MODELS ("croma_base terramind_base dofa_base anysat maestro_flairhub"), DATASETS ("so2sat
# benv2 cloudsen12 kuro_siwo pastis croptype_ss"), INPUTS (pangaea6), STAGES ("downstream finetune"), PROBE_LRS
# (1e-4), LRS ("1e-4 5e-4 1e-3"), UNFREEZE_AT (0.2), BATCH (8), DOWN_EPOCHS (80), SEED (0), RUN_ROOT (results/gfm),
# USE_WANDB (true), WANDB_PROJECT (SeaMM-GB2), OVERRIDES (extra Hydra overrides for every run), PARALLEL (1; runs
# sharing the GPU, logs in RUN_ROOT/logs), JOB_HOURS (23.5), RESUME (1: continue the runs a previous job stopped;
# completed runs are skipped).
#   MODELS=croma_base PARALLEL=4 sbatch --cpus-per-task=32 --mem=240G --comment="..." scripts/run_gfm.sh

pwd; hostname; date
source scripts/env.sh
check_comment
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

MODELS=${MODELS:-"croma_base terramind_base dofa_base anysat maestro_flairhub"}
DATASETS=${DATASETS:-"so2sat benv2 cloudsen12 kuro_siwo pastis croptype_ss"}
SEED=${SEED:-0}
USE_WANDB=${USE_WANDB:-true}
WANDB_PROJECT=${WANDB_PROJECT:-SeaMM-GB2}
RUN_ROOT=${RUN_ROOT:-$SEAMM_OUTPUT/gfm}
STAGES=${STAGES:-"downstream finetune"}
LRS=${LRS:-"1e-4 5e-4 1e-3"}
PROBE_LRS=${PROBE_LRS:-1e-4}
UNFREEZE_AT=${UNFREEZE_AT:-0.2}
BATCH=${BATCH:-8}
INPUTS=${INPUTS:-${INPUT:-pangaea6}}
for INPUT in $INPUTS; do
    case $INPUT in pangaea6|composites) ;; *) echo "unknown input $INPUT (pangaea6 | composites)"; exit 1 ;; esac
done
RUN=(python -m seamm.run)
read -ra EXTRA <<< "${OVERRIDES:-}"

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

COMMON=(
seed=$SEED
num_workers=$WORKERS
batch_size=$BATCH
val_batch_size=$BATCH
optimizer.weight_decay=5e-2
task.trainer.n_epochs=${DOWN_EPOCHS:-80}
)
DOWN_OPT=(  # PANGAEA; the lr comes from PROBE_LRS
lr_scheduler=multistep
'lr_scheduler.milestones=[0.6,0.9]'
lr_scheduler.gamma=0.1
lr_scheduler.warmup_epochs=0
finetune=false
)
FT_OPT=(  # OlmoEarth; the lr comes from LRS
lr_scheduler=plateau
finetune=true
unfreeze_at=$UNFREEZE_AT
)

wandb_args() {  # wandb_args <dataset> <model> <stage>
    local run
    run=$(run_dir "$2" "$1")
    echo "use_wandb=$USE_WANDB wandb_project=$WANDB_PROJECT task.trainer.wandb_name=${run}_${3}" \
         "+task.trainer.wandb_kwargs={group:${run},job_type:${3},tags:[gfm,${2},${1},${3},${INPUT}]}"
}

TASK_so2sat=(dataset=gb2_so2sat task=classification decoder=cls_linear criterion=cross_entropy)
TASK_benv2=(dataset=gb2_benv2 task=multilabel decoder=cls_linear criterion=bce)
TASK_cloudsen12=(dataset=gb2_cloudsen12 task=segmentation decoder=upernet criterion=cross_entropy)
TASK_kuro_siwo=(dataset=gb2_kuro_siwo task=segmentation decoder=upernet criterion=cross_entropy)
TASK_pastis=(task=segmentation criterion=cross_entropy)
TASK_croptype_ss=(task=segmentation criterion=cross_entropy)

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

recipe() {  # sets ARGS for <model> <dataset>
    local model=$1 name=$2 single=false data
    case $name in so2sat|benv2|cloudsen12|kuro_siwo) single=true ;; esac
    if $single && [ "$INPUT" != pangaea6 ]; then
        echo "$name has one date: it runs with INPUTS=pangaea6 only"
        return 1
    fi
    case $name in
    cloudsen12|kuro_siwo)  # one sensor at one date
        local absent=optical
        if [ "$name" = cloudsen12 ]; then absent=sar; fi
        ARGS=(temporal=fixed_slot)
        case $model in
        croma_base) ARGS+=(preprocessing=seg_crop "~model.input_bands.$absent") ;;
        terramind_base|dofa_base) ARGS+=(preprocessing=seg_crop) ;;
        anysat) ARGS+=(preprocessing=seg_crop model.input_size=224) ;;
        maestro_flairhub) ARGS+=(preprocessing=seg_crop_raw model.input_size=224) ;;
        *) echo "no recipe for model $model"; return 1 ;;
        esac
        return 0 ;;
    esac
    # pastis / croptype_ss: the same frames for every model (S1 with both orbits merged)
    if [ "$name" = pastis ]; then data=gb2_pastis; else data=croptype_ss; fi
    if [ "$INPUT" = pangaea6 ]; then data=(dataset=$data temporal=pangaea6)
    else data=(dataset=${data}_cached temporal=season_composite); fi
    case $model in
    croma_base|terramind_base|dofa_base)
        if $single; then
            ARGS=(temporal=fixed_slot preprocessing=cls_default)
        else
            ARGS=("${data[@]}" preprocessing=seg_default decoder=per_date_upernet decoder.sensor_mode=paired
                  decoder.encode_chunk=128)
        fi
        ;;
    anysat)
        # Patch size in metres (10 m pixels): 40 m, and 80 m on 32 px So2Sat as in AnySat's own probe.
        if $single; then
            ARGS=(temporal=fixed_slot preprocessing=cls_default)
            if [ "$name" = so2sat ]; then ARGS+=(model.patch_size=80); fi
        else
            ARGS=("${data[@]}" preprocessing=seg_default decoder=upernet)
        fi
        ;;
    maestro_flairhub)
        # Raw inputs divided by MAESTRO's norm_fac (So2Sat stores S2 reflectance in [0, 1]); in the series, the
        # merged S1 orbits are MAESTRO's S1 modality and the 6 dates are not thinned.
        if $single; then
            ARGS=(temporal=fixed_slot preprocessing=cls_raw)
            if [ "$name" = so2sat ]; then ARGS+=(model.norm_fac.optical=1.0); fi
        else
            ARGS=("${data[@]}" preprocessing=seg_raw decoder=upernet "~model.input_bands.sar_desc" model.num_dates.sar=6)
        fi
        ;;
    *) echo "no recipe for model $model"; return 1 ;;
    esac
}

run_dir() {  # run_dir <model> <dataset>: the input is part of the name for the series datasets
    case $2 in so2sat|benv2|cloudsen12|kuro_siwo) echo "${2}_${1}_seed${SEED}" ;; *) echo "${2}_${1}_${INPUT}_seed${SEED}" ;; esac
}

probe_stage() {  # probe_stage <lr>: downstream for PANGAEA's 1e-4, downstream_lr<lr> otherwise
    if [ "$1" = 1e-4 ]; then echo downstream; else echo "downstream_lr$1"; fi
}

run_one() {  # run_one <model> <dataset> <stage: downstream[_lr<lr>] | finetune_lr<lr>> <overrides...>
    local model=$1 name=$2 stage=$3
    shift 3
    local opt
    case $stage in
    downstream) opt=("${DOWN_OPT[@]}" optimizer.lr=1e-4) ;;
    downstream_lr*) opt=("${DOWN_OPT[@]}" optimizer.lr=${stage#downstream_lr}) ;;
    *) opt=("${FT_OPT[@]}" optimizer.lr=${stage#finetune_lr}) ;;
    esac
    if [ -f "$RUN_ROOT/$(run_dir "$model" "$name")/$stage/test_metrics.json" ]; then
        echo "$model on $name: $stage already done"
        return 0
    fi
    echo; echo "######## $model on $name: $stage ($(date +%T))"
    "${RUN[@]}" --config-name=train model="$model" "$@" "${COMMON[@]}" "${opt[@]}" \
        exp_dir="$RUN_ROOT/$(run_dir "$model" "$name")/$stage" $(wandb_args "$name" "$model" "$stage") $(budget_args) "${EXTRA[@]}" \
        || echo "$model on $name ($stage) failed or stopped (resume with RESUME=1)"
}

for INPUT in $INPUTS; do
    for model in $MODELS; do
        for name in $DATASETS; do
            recipe "$model" "$name" || continue
            task_var="TASK_${name}[@]"
            stages=()
            if [[ " $STAGES " == *" downstream "* ]]; then for lr in $PROBE_LRS; do stages+=("$(probe_stage "$lr")"); done; fi
            if [[ " $STAGES " == *" finetune "* ]]; then for lr in $LRS; do stages+=("finetune_lr$lr"); done; fi
            for stage in "${stages[@]}"; do
                launch "$(run_dir "$model" "$name")_$stage" run_one "$model" "$name" "$stage" "${!task_var}" "${ARGS[@]}"
            done
        done
    done
done
wait
date
