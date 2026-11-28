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

# Downstream evaluation of frozen reference foundation models on GEO-Bench-2 and CropTypeMapping South Sudan,
# with the protocol of
# scripts/run_insitu.sh. Single-date models (CROMA, TerraMind, DOFA) encode every date of a series alone
# (S1 paired with the nearest S2 date) and an L-TAE aggregates the dates; AnySat and MAESTRO read the
# series with their own temporal mechanism.
# Environment: MODELS ("croma_base terramind_base dofa_base anysat maestro_flairhub"), DATASETS
# ("so2sat benv2 pastis croptype_ss"), SEED (0), RUN_ROOT (results/gfm), USE_WANDB (true), WANDB_PROJECT (SeaMM-GB2),
# DOWN_EPOCHS (80), SMOKE (unset; 1 = a few steps per stage, no wandb, output under results/gfm_smoke).
# PARALLEL (1): how many runs share the job's GPU at once, each with its own log under RUN_ROOT/logs and
# (cpus-per-task / PARALLEL - 1) loader workers; request more CPUs and memory accordingly.
#   MODELS=croma_base sbatch --comment="GFM downstream: CROMA-B on So2Sat, BEN-v2, PASTIS" scripts/run_gfm.sh
#   SMOKE=1 sbatch --qos=debug --time=01:00:00 --comment="GFM downstream smoke" scripts/run_gfm.sh

pwd; hostname; date
source scripts/env.sh
check_comment
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

MODELS=${MODELS:-"croma_base terramind_base dofa_base anysat maestro_flairhub"}
DATASETS=${DATASETS:-"so2sat benv2 pastis croptype_ss"}
SEED=${SEED:-0}
USE_WANDB=${USE_WANDB:-true}
WANDB_PROJECT=${WANDB_PROJECT:-SeaMM-GB2}
RUN_ROOT=${RUN_ROOT:-$SEAMM_OUTPUT/gfm}
PARALLEL=${PARALLEL:-1}
if [ "$PARALLEL" -gt 1 ]; then
    WORKERS=$(( ${SLURM_CPUS_PER_TASK:-16} / PARALLEL - 1 ))
    [ "$WORKERS" -lt 2 ] && WORKERS=2
else
    WORKERS=12
fi
EXTRA=()
if [ -n "${SMOKE:-}" ]; then
    USE_WANDB=false
    RUN_ROOT=$SEAMM_OUTPUT/gfm_smoke
    DOWN_EPOCHS=1
    EXTRA=(task.trainer.steps_per_epoch=10 task.evaluator.max_steps=3)
fi

DOWN_OPT=(
seed=$SEED
num_workers=$WORKERS
batch_size=8
val_batch_size=8
optimizer.lr=1e-4
optimizer.weight_decay=5e-2
lr_scheduler=multistep
'lr_scheduler.milestones=[0.6,0.9]'
lr_scheduler.gamma=0.1
lr_scheduler.warmup_epochs=0
task.trainer.n_epochs=${DOWN_EPOCHS:-80}
)

wandb_args() {  # wandb_args <dataset> <model>
    local run="${1}_${2}_seed${SEED}"
    echo "use_wandb=$USE_WANDB wandb_project=$WANDB_PROJECT task.trainer.wandb_name=${run}_downstream" \
         "+task.trainer.wandb_kwargs={group:${run},job_type:downstream,tags:[gfm,${2},${1},downstream]}"
}

TASK_so2sat=(dataset=gb2_so2sat task=classification decoder=cls_linear criterion=cross_entropy)
TASK_benv2=(dataset=gb2_benv2 task=multilabel decoder=cls_linear criterion=bce)
TASK_pastis=(task=segmentation criterion=cross_entropy)
TASK_croptype_ss=(task=segmentation criterion=cross_entropy)

# launch <log name> <command...>: in the foreground, or in the background when PARALLEL > 1 (at most
# PARALLEL at a time, output to RUN_ROOT/logs/<log name>.log).
launch() {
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
    local model=$1 name=$2 single=false
    case $name in so2sat|benv2) single=true ;; esac
    case $model in
    croma_base|terramind_base|dofa_base)
        if $single; then
            ARGS=(temporal=fixed_slot preprocessing=cls_default)
        else
            ARGS=(temporal=per_date_all preprocessing=seg_default decoder=per_date_upernet
                  decoder.sensor_mode=paired decoder.encode_chunk=128)
            if [ "$name" = pastis ]; then ARGS+=(dataset=gb2_pastis); else ARGS+=(dataset=croptype_ss); fi
        fi
        ;;
    anysat)
        # Patch size in metres (10 m pixels): 40 m, and 80 m on 32 px So2Sat as in AnySat's own probe.
        # PASTIS: only the ascending S1 orbit, the one AnySat was pretrained with. CropTypeMapping: both
        # orbits, since most tiles have no ascending acquisition.
        if $single; then
            ARGS=(temporal=fixed_slot preprocessing=cls_default)
            if [ "$name" = so2sat ]; then ARGS+=(model.patch_size=80); fi
        else
            ARGS=(temporal=native_all preprocessing=seg_default decoder=upernet)
            if [ "$name" = pastis ]; then ARGS+=(dataset=gb2_pastis +dataset.sar_orbit_mode=asc); else ARGS+=(dataset=croptype_ss); fi
        fi
        ;;
    maestro_flairhub)
        # Raw inputs divided by MAESTRO's norm_fac and MAESTRO's own date selection (16 S2, 4 per S1 orbit).
        # PASTIS: both S1 orbits as separate modalities; CropTypeMapping: the descending orbit only (most tiles
        # have no ascending acquisition). So2Sat stores S2 as reflectance in [0, 1].
        if $single; then
            ARGS=(temporal=fixed_slot preprocessing=cls_raw)
            if [ "$name" = so2sat ]; then ARGS+=(model.norm_fac.optical=1.0); fi
        else
            ARGS=(temporal=maestro_dates preprocessing=seg_raw decoder=upernet)
            if [ "$name" = pastis ]; then ARGS+=(dataset=gb2_pastis_orbits); else ARGS+=(dataset=croptype_ss_desc); fi
        fi
        ;;
    *) echo "no recipe for model $model"; return 1 ;;
    esac
}

run_one() {  # run_one <model> <dataset> <exp_dir> <overrides...>
    local model=$1 name=$2 exp=$3
    shift 3
    python -m seamm.run --config-name=train model="$model" "$@" "${DOWN_OPT[@]}" \
        finetune=false exp_dir="$exp" $(wandb_args "$name" "$model") "${EXTRA[@]}" \
        || echo "$model on $name failed"
}

for model in $MODELS; do
    for name in $DATASETS; do
        recipe "$model" "$name" || continue
        task_var="TASK_${name}[@]"
        exp="$RUN_ROOT/${name}_${model}_seed${SEED}/downstream"
        echo; echo "######## $model on $name ($(date +%T))"
        launch "${name}_${model}_seed${SEED}" run_one "$model" "$name" "$exp" "${!task_var}" "${ARGS[@]}"
    done
done
wait
date
