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
# run on the frozen encoder. Datasets run in sequence:
#   so2sat  sensor as modality (S1 | S2), single date  -> linear head on CLS, cross-entropy
#   benv2   sensor as modality (S1 | S2), single date  -> linear head on CLS, BCE (multi-label)
#   pastis       season as modality (4 seasons, S1+S2 in each) -> season composites, UperNet, cross-entropy
#   croptype_ss  CropTypeMapping South Sudan, same protocol as pastis
# Environment: DATASETS ("so2sat benv2 pastis"), SEED (0), RUN_ROOT (results/insitu), USE_WANDB (true),
# WANDB_PROJECT (SeaMM-GB2), WARMUP (pretraining warm-up epochs, 5), STAGES ("pretrain downstream" or
# one of them), PRE_EPOCHS (100) / DOWN_EPOCHS (80).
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

DATASETS=${DATASETS:-"so2sat benv2 pastis"}
SEED=${SEED:-0}
RUN_ROOT=${RUN_ROOT:-$SEAMM_OUTPUT/insitu}
USE_WANDB=${USE_WANDB:-true}
WANDB_PROJECT=${WANDB_PROJECT:-SeaMM-GB2}
WARMUP=${WARMUP:-5}
STAGES=${STAGES:-"pretrain downstream"}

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
num_workers=12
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

# wandb: one run per (dataset, stage), named <dataset>_cr_seed<S>_<stage>, grouped by <dataset>_cr_seed<S>.
wandb_args() {  # wandb_args <dataset> <modality> <stage>
    local run="${1}_cr_seed${SEED}"
    echo "use_wandb=$USE_WANDB wandb_project=$WANDB_PROJECT task.trainer.wandb_name=${run}_${3}" \
         "+task.trainer.wandb_kwargs={group:${run},job_type:${3},tags:[insitu,cr,${1},${2},${3}]}"
}

run_dataset() {
    local name=$1 modality=$2
    local exp="$RUN_ROOT/${name}_cr_seed${SEED}"
    if [[ " $STAGES " == *" pretrain "* ]]; then
        echo; echo "######## $name: pretraining ($(date +%T))"
        python -m seamm.run --config-name=pretrain "${MODEL[@]}" "${DATA[@]}" "${PRE[@]}" \
            "${COMMON[@]}" "${PRE_OPT[@]}" method=cr \
            exp_dir="$exp/pretrain" $(wandb_args "$name" "$modality" pretrain) || { echo "$name pretraining failed"; return 1; }
    fi
    if [[ " $STAGES " == *" downstream "* ]]; then
        echo; echo "######## $name: downstream ($(date +%T))"
        python -m seamm.run --config-name=train "${MODEL[@]}" "${DATA[@]}" "${DOWN[@]}" \
            "${COMMON[@]}" "${DOWN_OPT[@]}" pretrained="$exp/pretrain/encoder.pth" finetune=false \
            exp_dir="$exp/downstream" $(wandb_args "$name" "$modality" downstream) || { echo "$name downstream failed"; return 1; }
    fi
}

for name in $DATASETS; do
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
        run_dataset "$name" sensor
        ;;
    pastis)
        # Seasons are the modalities: one composite per season and sensor, all 15 season subsets.
        # Composites come from the cache of scripts/composite_cache.sbatch (~10x faster to load).
        DATA=(dataset=gb2_pastis_cached temporal=season_composite model.sensor_fusion=block model.group_axis=season)
        PRE=(preprocessing=pretrain_insitu method/masks=all)
        DOWN=(task=segmentation preprocessing=seg_default decoder=upernet criterion=cross_entropy)
        run_dataset pastis season
        ;;
    croptype_ss)
        DATA=(dataset=croptype_ss_cached temporal=season_composite model.sensor_fusion=block model.group_axis=season)
        PRE=(preprocessing=pretrain_insitu method/masks=all)
        DOWN=(task=segmentation preprocessing=seg_default decoder=upernet criterion=cross_entropy)
        run_dataset croptype_ss season
        ;;
    *) echo "unknown dataset $name" ;;
    esac
done
date
