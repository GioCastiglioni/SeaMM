#!/bin/bash
#SBATCH --job-name=seamm_profile
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=debug
#SBATCH --time=01:00:00
#SBATCH --mail-type=NONE
#SBATCH --mem=120G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --nodelist=peteroa
#
# Where the SSL4EO input pipeline loses time (CPU only, 16 CPUs = one rank of a 2-GPU job):
#   1. raw HTTP rate, 1 and 8 connections: curl (anonymous) vs python reader without / with HF token
#   2. download shard 1 (S2L2A + S1GRD) to the local sample mirror (skipped if complete)
#   3. per-stage CPU cost on the local shard, keep_dtype on/off
#   4. DataLoader samples/s from local disk, 2..12 workers, keep_dtype on/off
#   5. DataLoader samples/s streamed from HF, 8 workers: python reader (+token), then curl
# Each step has its own time limit and a failure does not stop the next one. JSON results go to
# $SEAMM_OUTPUT/profile/<jobid>. The HF token is read by env.sh inside the job and never printed.
#   sbatch --comment="SeaMM loader profile: HF token, reader and CPU cost per stage" scripts/profile_debug.sbatch

set -uo pipefail
pwd; hostname; date
source scripts/env.sh
check_comment
export CUDA_VISIBLE_DEVICES=""

DEST="$SEAMM_DATA/ssl4eo_v11_sample"
HF=$(python -c "from omegaconf import OmegaConf; print(OmegaConf.load('configs/dataset/ssl4eo_web.yaml').download_url)")
OUT="$SEAMM_OUTPUT/profile/${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
P=(python tools/profile_loader.py)
echo "HF token: $([ -n "${HF_TOKEN:-}" ] && echo present || echo absent); $(curl --version | head -1)"

step() {  # step <seconds> <title> <command...>
    local limit=$1 title=$2
    shift 2
    echo; echo "######## $title ($(date +%T), limit ${limit}s)"
    local t0=$SECONDS
    timeout "$limit" "$@"
    local rc=$?
    echo "######## $title: exit $rc after $((SECONDS - t0)) s"
}

step 420 "1. raw HTTP rate" \
    "${P[@]}" http --shards $(seq 3 26) --connections 1 8 --seconds 40 --json "$OUT/http.json"
step 1500 "2. download shard 1" \
    "${P[@]}" download --shards 1 --dest "$DEST"
step 420 "3. per-stage cost, local" \
    "${P[@]}" stages --root "$DEST" --shards 1 --samples 192 --batch 64 --keep both --json "$OUT/stages.json"
step 900 "4. throughput, local disk" \
    "${P[@]}" throughput --root "$DEST" --shards 1 --workers 2 4 8 12 --batch 64 --batches 20 --warmup 2 \
    --keep both --json "$OUT/throughput_local.json"
step 420 "5a. throughput, HF stream, python reader" \
    "${P[@]}" throughput --root "$HF" --shards $(seq 30 61) --workers 8 --batch 64 --batches 20 --warmup 2 \
    --keep on --http python --json "$OUT/throughput_hf_python.json"
step 420 "5b. throughput, HF stream, curl" \
    "${P[@]}" throughput --root "$HF" --shards $(seq 70 101) --workers 8 --batch 64 --batches 20 --warmup 2 \
    --keep on --http curl --json "$OUT/throughput_hf_curl.json"
date
