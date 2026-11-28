#!/bin/bash
#SBATCH --job-name=SeaMMMaskAbl
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=regular
#SBATCH --mail-type=NONE
#SBATCH --mem=160G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=36
#SBATCH --nodelist=peteroa
#SBATCH --time=1-00:00:00
#SBATCH --gres=gpu:1

# Validation ablation on PASTIS (not for the paper): encoders pretrained with the 8-modality setup and two mask
# families (comm: each modality alone + full; structured: + S2 / S1 in all seasons + S1+S2 per season), probed
# downstream (frozen encoder, UperNet, the protocol of run_insitu.sh) with subsets of the inputs. Needs the
# pretraining runs of scripts/run_insitu.sh with DATASETS=pastis and MASKS=comm / MASKS=structured.
# Environment: SEED (0), RUN_ROOT (results/mask_ablation), PARALLEL (3), DOWN_EPOCHS (80).
#   sbatch --comment="PASTIS mask-family ablation" scripts/run_mask_ablation.sh

pwd; hostname; date
source scripts/env.sh
check_comment
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

SEED=${SEED:-0}
RUN_ROOT=${RUN_ROOT:-$SEAMM_OUTPUT/mask_ablation}
PARALLEL=${PARALLEL:-3}
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-36} / PARALLEL - 1 ))
mkdir -p "$RUN_ROOT/logs"

# The same model and downstream settings as scripts/run_insitu.sh.
COMMON=(
model/stem=alexnet model.stem.truncate=conv5 model/fusion=vit_t 'model.input_bands=${dataset.bands}'
model.input_size=224 model.sensor_fusion=tokens model.group_axis=season_sensor
task=segmentation preprocessing=seg_default decoder=upernet criterion=cross_entropy
seed=$SEED num_workers=$WORKERS batch_size=8 val_batch_size=64 optimizer.lr=1e-4 optimizer.weight_decay=5e-2
lr_scheduler=multistep 'lr_scheduler.milestones=[0.6,0.9]' lr_scheduler.gamma=0.1 lr_scheduler.warmup_epochs=0
task.trainer.n_epochs=${DOWN_EPOCHS:-80} finetune=false use_wandb=false
)
CACHED=(dataset=gb2_pastis_cached temporal=season_composite)
# probe name -> inputs: the groups kept by the decoder, or a raw single-date S2 frame (one acquisition, no composite)
declare -A PROBE=(
[full]="decoder.groups=null"
[s2_all]="decoder.groups=[S_optical,A_optical,W_optical,P_optical]"
[s1_all]="decoder.groups=[S_sar,A_sar,W_sar,P_sar]"
[summer_s1s2]="decoder.groups=[S_optical,S_sar]"
[summer_winter_s2]="decoder.groups=[S_optical,W_optical]"
[summer_s2]="decoder.groups=[S_optical]"
[single_date_s2]="raw"
)

probe() {  # probe <variant> <probe name>
    local run=pastis_cr_8mod data
    if [ "$1" != comm ]; then run="pastis_cr_8mod_$1"; fi
    local enc="$SEAMM_OUTPUT/insitu/${run}_seed${SEED}/pretrain/encoder.pth"
    if [ "${PROBE[$2]}" = raw ]; then
        data=(dataset=gb2_pastis 'dataset.sensors=[optical]' temporal=single_date decoder.groups=null)
    else
        data=("${CACHED[@]}" "${PROBE[$2]}")
    fi
    python -m seamm.run --config-name=train "${COMMON[@]}" "${data[@]}" pretrained="$enc" \
        exp_dir="$RUN_ROOT/$1/$2" || echo "$1 / $2 failed"
}

for variant in comm structured; do
    for name in full s2_all s1_all summer_s1s2 summer_winter_s2 summer_s2 single_date_s2; do
        while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do wait -n; done
        echo "######## $variant / $name ($(date +%T)): $RUN_ROOT/logs/${variant}_${name}.log"
        probe "$variant" "$name" > "$RUN_ROOT/logs/${variant}_${name}.log" 2>&1 &
    done
done
wait

python - "$RUN_ROOT" <<'PY'
import json, os, sys
root = sys.argv[1]
print(f"{'probe':18s} {'comm':>8s} {'structured':>11s}   (test mIoU)")
for name in ["full", "s2_all", "s1_all", "summer_s1s2", "summer_winter_s2", "summer_s2", "single_date_s2"]:
    row = []
    for v in ("comm", "structured"):
        f = os.path.join(root, v, name, "test_metrics.json")
        row.append(f"{json.load(open(f))['mIoU']:.2f}" if os.path.exists(f) else "-")
    print(f"{name:18s} {row[0]:>8s} {row[1]:>11s}")
PY
date
