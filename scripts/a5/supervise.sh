#!/bin/zsh
# Keeps up to MAXK chunks per model in flight for the A5 sweep; one line per completion or death; exits when all have summaries.
cd "$(dirname "$0")/../.."
MAXK=${MAXK:-3}
typeset -A seen; first=1
while true; do
  alldone=1
  for M in luna dsv41; do
    running=$(ps -eo command | grep "structure_probe.py --mode live" | grep -v grep | grep -o "a5/${M}_chunk_[0-9]*" | sort -u | wc -l | tr -d ' ')
    for f in scripts/a5/${M}_chunk_*.json; do
      i=${${f##*_chunk_}%.json}; d=runs/probes/a5/${M}_chunk_$i
      if [ -f $d/summary.json ]; then
        [ -z "${seen[$M$i]}" ] && { seen[$M$i]=1; [ $first = 1 ] || echo "DONE ${M}_chunk_$i $(python3 -c "import json;d=json.load(open('$d/summary.json'));print('blind',d['blind_worker_accuracy'],'acc',d['accuracy'],'failed',d['failed_after_retry'],'cost',d['cost_usd'])")"; }
        continue
      fi
      alldone=0
      if [ -f $d.log ] && ! pgrep -f "a5/${M}_chunk_$i" >/dev/null; then
        [ -z "${seen[$M$i]}" ] && { seen[$M$i]=dead; echo "DIED ${M}_chunk_$i: $(tail -2 $d.log | tr '\n' ' ' | cut -c1-300)"; }
        continue
      fi
      if [ ! -f $d.log ] && [ "$running" -lt "$MAXK" ]; then scripts/a5/launch.sh $M $i; running=$((running+1)); fi
    done
  done
  [ $alldone = 1 ] && { echo "A5 SWEEP COMPLETE"; exit 0; }
  first=0; sleep 180
done
