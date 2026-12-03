#!/bin/zsh
# usage: launch_chunk.sh <chunk_id> [reps] [concurrency]   (run from the a2 worktree)
set -e
C=$1; R=${2:-3}; K=${3:-12}
cd "$(dirname "$0")/../.."
OUT=runs/probes/curve_full/dsv41_chunk_$C
mkdir -p $OUT
nohup /usr/bin/python3 -c "import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])" caffeinate -is ../evo-blackboard/.venv/bin/python scripts/structure_probe.py --mode live \
  --model deepseek/deepseek-v4.1-flash --price-in 0.15 --price-out 0.60 \
  --concurrency $K --reps $R --seed 9$C --split scripts/curve_sweep/chunk_$C.json --out $OUT \
  > $OUT.log 2>&1 &
echo "launched chunk $C pid $! -> $OUT"
