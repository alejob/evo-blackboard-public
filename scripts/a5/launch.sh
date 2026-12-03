#!/bin/zsh
# usage: launch.sh <luna|dsv41> <chunk_id>   (run from the a2 worktree); 20 pools per task, registered A5 design
set -e
M=$1; C=$2
cd "$(dirname "$0")/../.."
OUT=runs/probes/a5/${M}_chunk_$C; mkdir -p $OUT
if [ $M = luna ]; then MODEL=openai/gpt-5.6-luna; PI=0.2; PO=1.2; K=24; MT=16384; else MODEL=deepseek/deepseek-v4.1-flash; PI=0.15; PO=0.60; K=12; MT=32768; fi
nohup /usr/bin/python3 -c "import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])" caffeinate -is ../evo-blackboard/.venv/bin/python scripts/structure_probe.py --mode live \
  --model $MODEL --price-in $PI --price-out $PO --max-tokens $MT --concurrency $K --reps 20 --seed 86$C --split scripts/a5/${M}_chunk_$C.json --out $OUT > $OUT.log 2>&1 &
echo "launched $M chunk $C pid $!"
