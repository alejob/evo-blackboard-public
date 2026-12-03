#!/bin/zsh
# Keeps up to $MAXK chunks per model in flight, launching pending chunks as others finish.
# Prints one line per completion (with summary numbers) or per death; exits when every chunk of both models has a summary.
cd "$(dirname "$0")/../.."
MAXK=${MAXK:-4}; NCHUNK=14
report() { local d=$1; python3 -c "import json;d=json.load(open('$d/summary.json'));print('  blind',d['blind_worker_accuracy'],'acc',d['accuracy'],'failed',d['failed_after_retry'],'retried',d['retried'],'parse',d['parse_errors'],'cost',d['cost_usd'])"; }
typeset -A seen
first=1
while true; do
  alldone=1
  for M in dsv41 luna; do
    running=$(ps -eo command | grep "structure_probe.py --mode live" | grep -v grep | grep -o "curve_full/${M}_chunk_[0-9]*" | sort -u | wc -l | tr -d ' ')
    for i in $(seq -f "%02g" 0 $((NCHUNK-1))); do
      d=runs/probes/curve_full/${M}_chunk_$i
      if [ -f $d/summary.json ]; then
        [ -z "${seen[$M$i]}" ] && { seen[$M$i]=1; [ $first = 1 ] || { echo "DONE ${M}_chunk_$i"; report $d; }; }
        continue
      fi
      alldone=0
      if [ -f $d.log ] && ! pgrep -f "curve_full/${M}_chunk_$i" >/dev/null; then
        [ -z "${seen[$M$i]}" ] && { seen[$M$i]=dead; echo "DIED ${M}_chunk_$i: $(tail -2 $d.log | tr '\n' ' ' | cut -c1-300)"; }
        continue
      fi
      if [ ! -f $d.log ] && [ "$running" -lt "$MAXK" ]; then
        if [ $M = dsv41 ]; then scripts/curve_sweep/launch_chunk.sh $i 3 12; else scripts/curve_sweep/launch_chunk_luna.sh $i 3 24; fi
        running=$((running+1))
      fi
    done
  done
  for r in curve_dsv41_easy curve_dsv41_hard; do
    [ -f runs/probes/$r/summary.json ] && [ -z "${seen[$r]}" ] && { seen[$r]=1; [ $first = 1 ] || { echo "DONE $r"; report runs/probes/$r; }; }
  done
  [ $alldone = 1 ] && { echo "SWEEP COMPLETE: all $NCHUNK chunks for both models have summaries"; exit 0; }
  first=0
  sleep 120
done
