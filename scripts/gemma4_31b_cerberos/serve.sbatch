#!/usr/bin/env bash
#SBATCH --partition=cerberos
#SBATCH --nodelist=cerberos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --job-name=gemma4-31b
#SBATCH --output=/home/tperezacle/gemma4_31b/logs/serve_%j.log
set -euo pipefail
exec /home/tperezacle/gemma4_31b/runtime.sh serve
