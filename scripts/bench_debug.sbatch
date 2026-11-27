#!/bin/bash
#SBATCH --job-name=seamm_bench
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=debug
#SBATCH --time=00:50:00
#SBATCH --mail-type=NONE
#SBATCH --mem=120G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --nodelist=peteroa
#SBATCH --gres=gpu:1
#
# Peak GPU memory and step time per batch size (synthetic data), then SSL4EO streaming throughput
# and RAM per number of loader workers. 16 CPUs = one rank of a 2-GPU, 32-CPU job.
#   sbatch --comment="SeaMM bench: max batch for vit_t and SSL4EO loader throughput" scripts/bench_debug.sbatch

set -euo pipefail
pwd; hostname; date
source scripts/env.sh
check_comment
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "== GPU, alexnet + vit_t, sensor_fusion=sum"
python tools/bench_pretrain.py gpu --batches 64 128 192 256 384 512 768 -- model/fusion=vit_t
echo "== GPU, alexnet + vit_t, sensor_fusion=tokens"
python tools/bench_pretrain.py gpu --batches 64 128 192 256 384 512 -- model/fusion=vit_t model.sensor_fusion=tokens
echo "== GPU, alexnet + vit_s, sensor_fusion=sum"
python tools/bench_pretrain.py gpu --batches 64 128 256 384 -- model/fusion=vit_s
echo "== data, SSL4EO web stream, batch 64"
python tools/bench_pretrain.py data --workers 4 8 12 --batch 64 --seconds 150
date
