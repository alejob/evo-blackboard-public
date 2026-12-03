#!/usr/bin/env bash
set -euo pipefail
root=/home/tperezacle/gemma4_31b
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    exec "$root/runtime.sh" chat "$@"
fi
exec srun --partition=cerberos --nodelist=cerberos --gres=gpu:1 \
    --cpus-per-task=8 --mem=64G --time=02:00:00 --job-name=gemma4-31b \
    --pty "$root/runtime.sh" chat "$@"
