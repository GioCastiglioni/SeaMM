#!/bin/bash
# Shared environment for the SeaMM launchers (sourced, not executed). Machine-specific settings
# (CONDA_ROOT, SEAMM_ENV, SEAMM_DATA, cache paths) go in scripts/env.local.sh, which is not tracked.
SEAMM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SEAMM_ROOT
if [ -r "$SEAMM_ROOT/scripts/env.local.sh" ]; then
    source "$SEAMM_ROOT/scripts/env.local.sh"
fi

CONDA_ROOT=${CONDA_ROOT:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "${SEAMM_ENV:-SeaMM}"

export PYTHONPATH=$SEAMM_ROOT:${PYTHONPATH:-}
export SEAMM_DATA=${SEAMM_DATA:-$HOME/workspace/datasets}
export SEAMM_OUTPUT=${SEAMM_OUTPUT:-$SEAMM_ROOT/results}
export SEAMM_WEIGHTS=${SEAMM_WEIGHTS:-$HOME/workspace/models}
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$SEAMM_ROOT/.cache/torchinductor}
export NCCL_BLOCKING_WAIT=1
export NCCL_TIMEOUT=1800
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$SEAMM_ROOT"

# Optional Hugging Face read-only token for the SSL4EO downloads. It lives outside the repo
# (~/.config/seamm/hf_token, mode 600), is read inside the job (so it is never part of the sbatch
# command, the batch script or the submission environment) and must never be printed.
if [ -z "${HF_TOKEN:-}" ] && [ -r "$HOME/.config/seamm/hf_token" ]; then
    HF_TOKEN="$(cat "$HOME/.config/seamm/hf_token")"
    export HF_TOKEN
fi

# Site policy: every job needs a real --comment. Refuse to run with the placeholder.
check_comment() {
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        local comment
        comment=$(squeue -h -j "$SLURM_JOB_ID" -o %k 2>/dev/null || true)
        if [[ "$comment" == *REQUIRED* ]]; then
            echo "Override the placeholder: sbatch --comment=\"<what this run is and why>\" ..." >&2
            exit 1
        fi
    fi
}

n_gpus() {
    if [ -n "${SLURM_GPUS_ON_NODE:-}" ]; then
        echo "$SLURM_GPUS_ON_NODE"
    elif [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        echo "$CUDA_VISIBLE_DEVICES" | awk -F, '{print NF}'
    else
        echo 1
    fi
}

free_port() {
    python -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()'
}
