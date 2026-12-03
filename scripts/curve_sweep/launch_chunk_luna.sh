#!/bin/zsh
# usage: launch_chunk_luna.sh <chunk_id> [reps] [concurrency]   (run from the a2 worktree)
set -e
C=$1; R=${2:-3}; K=${3:-24}
cd "$(dirname "$0")/../.."
OUT=runs/probes/curve_full/luna_chunk_$C
mkdir -p $OUT
nohup /usr/bin/python3 -c "import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])" caffeinate -is ../evo-blackboard/.venv/bin/python scripts/structure_probe.py --mode live \
  --model openai/gpt-5.6-luna --max-tokens 16384 \
  --concurrency $K --reps $R --seed 8$C --split scripts/curve_sweep/chunk_$C.json --out $OUT \
  > $OUT.log 2>&1 &
echo "launched luna chunk $C pid $! -> $OUT"
