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

# In-distribution CoMM (method=cr) pretraining on GEO-Bench-2 and CropTypeMapping, each followed by a downstream
# run on the frozen encoder. Datasets run in sequence.
# SETUP=unified (default): every (season, sensor) is a modality (8 groups, S1 and S2 as separate tokens), masks =
# each modality alone + the full set with equal weights; masks without data are left out of the loss. The same
# pipeline for every input: so2sat (no dates: one fixed season), benv2 (the season of its date), pastis and
# croptype_ss (season composites). Downstream: linear head on CLS (so2sat, benv2) or UperNet (pastis, croptype_ss).
# SETUP=variants: other choices of modality (run names without the 8mod tag): so2sat / benv2 with sensors as
# modalities in one fixed slot; pastis / croptype_ss with seasons as modalities (S1+S2 fused per season, 15
# weighted masks); pastis_sensor / croptype_ss_sensor with sensors as modalities on the season composites.
# MASKS (unified only, comm): the mask family of configs/method/masks; any other than comm is added to the run name.
# Environment: SETUP, MASKS, DATASETS ("so2sat benv2 pastis croptype_ss"), SEED (0), RUN_ROOT (results/insitu), USE_WANDB (true),
# WANDB_PROJECT (SeaMM-GB2), WARMUP (pretraining warm-up epochs, 5), STAGES ("pretrain downstream" or
# one of them), PRE_EPOCHS (100) / DOWN_EPOCHS (80).
# PARALLEL (1): how many runs share the job's GPU at once, each with its own log under RUN_ROOT/logs and
# (cpus-per-task / PARALLEL - 1) loader workers; request more CPUs and memory accordingly.
#   sbatch --comment="SeaMM in-distribution CoMM: So2Sat, BEN-v2, PASTIS, seed 0" scripts/run_insitu.sh
# Pretraining and downstream as two jobs (the second starts when the first ends well):
#   P=$(STAGES=pretrain sbatch --parsable --comment="..." scripts/run_insitu.sh)
#   STAGES=downstream sbatch --dependency=afterok:$P --comment="..." scripts/run_insitu.sh
# Smoke test (debug QoS, 2 epochs each, separate output root):
#   PRE_EPOCHS=2 DOWN_EPOCHS=2 WARMUP=1 USE_WANDB=false RUN_ROOT=results/insitu_smoke \
#   sbatch --qos=debug --time=01:00:00 --comment="SeaMM in-situ smoke: 2 epochs per stage" scripts/run_insitu.sh

pwd; hostname; date
source scripts/env.sh
check_comment
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

SETUP=${SETUP:-unified}
case $SETUP in unified|variants) ;; *) echo "unknown SETUP=$SETUP (unified | variants)"; exit 1 ;; esac
MASKS=${MASKS:-comm}
DATASETS=${DATASETS:-"so2sat benv2 pastis croptype_ss"}
SEED=${SEED:-0}
RUN_ROOT=${RUN_ROOT:-$SEAMM_OUTPUT/insitu}
USE_WANDB=${USE_WANDB:-true}
WANDB_PROJECT=${WANDB_PROJECT:-SeaMM-GB2}
WARMUP=${WARMUP:-5}
STAGES=${STAGES:-"pretrain downstream"}
PARALLEL=${PARALLEL:-1}
if [ "$PARALLEL" -gt 1 ]; then
    WORKERS=$(( ${SLURM_CPUS_PER_TASK:-16} / PARALLEL - 1 ))
    [ "$WORKERS" -lt 2 ] && WORKERS=2
else
    WORKERS=12
fi

# Same model on every dataset.
MODEL=(
model/stem=alexnet
model.stem.truncate=conv5
model/fusion=vit_t
'model.input_bands=${dataset.bands}'
model.input_size=224
)
# Downstream follows the PANGAEA protocol; the best validation checkpoint (best.pth) is scored on test.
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
DOWN_OPT=(
batch_size=8
val_batch_size=64
optimizer.lr=1e-4
optimizer.weight_decay=5e-2
lr_scheduler=multistep
'lr_scheduler.milestones=[0.6,0.9]'
lr_scheduler.gamma=0.1
lr_scheduler.warmup_epochs=0
task.trainer.n_epochs=${DOWN_EPOCHS:-80}
)

# wandb: one run per (run, stage), named <run>_<stage>, grouped by <run>.
wandb_args() {  # wandb_args <run> <dataset> <modality> <stage>
    echo "use_wandb=$USE_WANDB wandb_project=$WANDB_PROJECT task.trainer.wandb_name=${1}_${4}" \
         "+task.trainer.wandb_kwargs={group:${1},job_type:${4},tags:[insitu,cr,${2},${3},${4}]}"
}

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

run_dataset() {  # run_dataset <run> <dataset> <modality>
    local run=$1 name=$2 modality=$3
    local exp="$RUN_ROOT/$run"
    if [[ " $STAGES " == *" pretrain "* ]]; then
        echo; echo "######## $name: pretraining ($(date +%T))"
        python -m seamm.run --config-name=pretrain "${MODEL[@]}" "${DATA[@]}" "${PRE[@]}" \
            "${COMMON[@]}" "${PRE_OPT[@]}" method=cr \
            exp_dir="$exp/pretrain" $(wandb_args "$run" "$name" "$modality" pretrain) || { echo "$name pretraining failed"; return 1; }
    fi
    if [[ " $STAGES " == *" downstream "* ]]; then
        echo; echo "######## $name: downstream ($(date +%T))"
        python -m seamm.run --config-name=train "${MODEL[@]}" "${DATA[@]}" "${DOWN[@]}" \
            "${COMMON[@]}" "${DOWN_OPT[@]}" pretrained="$exp/pretrain/encoder.pth" finetune=false \
            exp_dir="$exp/downstream" $(wandb_args "$run" "$name" "$modality" downstream) || { echo "$name downstream failed"; return 1; }
    fi
}

unified() {  # sets DATA, PRE and DOWN for <dataset>
    case $1 in
    so2sat) DATA=(dataset=gb2_so2sat temporal=fixed_slot)  # no dates: every frame in one fixed season
            DOWN=(task=classification preprocessing=cls_default decoder=cls_linear criterion=cross_entropy) ;;
    benv2) DATA=(dataset=gb2_benv2 temporal=date_slot)
           DOWN=(task=multilabel preprocessing=cls_default decoder=cls_linear criterion=bce) ;;
    pastis|croptype_ss)  # composites from the cache of scripts/composite_cache.sbatch
           if [ "$1" = pastis ]; then DATA=(dataset=gb2_pastis_cached); else DATA=(dataset=croptype_ss_cached); fi
           DATA+=(temporal=season_composite)
           DOWN=(task=segmentation preprocessing=seg_default decoder=upernet criterion=cross_entropy) ;;
    *) return 1 ;;
    esac
    DATA+=(model.sensor_fusion=tokens model.group_axis=season_sensor)
    PRE=(preprocessing=pretrain_insitu method/masks=$MASKS method.views.sensor_dropout.sar=0.0)
}

for name in $DATASETS; do
    if [ "$SETUP" = unified ]; then
        if unified "$name"; then
            if [ "$MASKS" = comm ]; then run="${name}_cr_8mod"; else run="${name}_cr_8mod_${MASKS}"; fi
            launch "${run}_seed${SEED}" run_dataset "${run}_seed${SEED}" "$name" 8mod
        else
            echo "unknown dataset $name for SETUP=unified"
        fi
        continue
    fi
    case $name in
    so2sat|benv2)
        # Sensors are the modalities: masks {S1}, {S2}, {S1,S2}, one fixed season slot, no S1 dropout
        # (it would empty the {S1} mask).
        DATA=(dataset=gb2_$name temporal=fixed_slot model.sensor_fusion=tokens model.group_axis=sensor)
        PRE=(preprocessing=pretrain_insitu method/masks=comm method.views.sensor_dropout.sar=0.0)
        if [ "$name" = so2sat ]; then
            DOWN=(task=classification preprocessing=cls_default decoder=cls_linear criterion=cross_entropy)
        else
            DOWN=(task=multilabel preprocessing=cls_default decoder=cls_linear criterion=bce)
        fi
        launch "${name}_cr_seed${SEED}" run_dataset "${name}_cr_seed${SEED}" "$name" sensor
        ;;
    pastis)
        # Seasons are the modalities: one composite per season and sensor, all 15 season subsets.
        # Composites come from the cache of scripts/composite_cache.sbatch (~10x faster to load).
        DATA=(dataset=gb2_pastis_cached temporal=season_composite model.sensor_fusion=block model.group_axis=season)
        PRE=(preprocessing=pretrain_insitu method/masks=all)
        DOWN=(task=segmentation preprocessing=seg_default decoder=upernet criterion=cross_entropy)
        launch "pastis_cr_seed${SEED}" run_dataset "pastis_cr_seed${SEED}" pastis season
        ;;
    croptype_ss)
        DATA=(dataset=croptype_ss_cached temporal=season_composite model.sensor_fusion=block model.group_axis=season)
        PRE=(preprocessing=pretrain_insitu method/masks=all)
        DOWN=(task=segmentation preprocessing=seg_default decoder=upernet criterion=cross_entropy)
        launch "croptype_ss_cr_seed${SEED}" run_dataset "croptype_ss_cr_seed${SEED}" croptype_ss season
        ;;
    pastis_sensor|croptype_ss_sensor)
        # Ablation: the same season composites, but the sensors are the modalities (separate S1 / S2 tokens,
        # each sensor group holds its four seasons), masks {S2}, {S1}, {S1,S2} with equal weights and no S1
        # dropout, as so2sat / benv2.
        if [ "$name" = pastis_sensor ]; then src=gb2_pastis_cached; else src=croptype_ss_cached; fi
        DATA=(dataset=$src temporal=season_composite model.sensor_fusion=tokens model.group_axis=sensor)
        PRE=(preprocessing=pretrain_insitu method/masks=comm method.views.sensor_dropout.sar=0.0)
        DOWN=(task=segmentation preprocessing=seg_default decoder=upernet criterion=cross_entropy)
        launch "${name}_cr_seed${SEED}" run_dataset "${name}_cr_seed${SEED}" "$name" sensor
        ;;
    *) echo "unknown dataset $name" ;;
    esac
done
wait
date
