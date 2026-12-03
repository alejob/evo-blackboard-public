#!/usr/bin/env bash
set -euo pipefail
mode="${1:?Expected chat, serve or smoke-cpu}"
shift
case "$mode" in chat|serve|smoke-cpu) ;; *) exit 2 ;; esac
root=/home/tperezacle/gemma4_31b
bin=/home/tperezacle/.local/bin/ollama
export OLLAMA_HOST=127.0.0.1:11436
export OLLAMA_MODELS=/home/tperezacle/.ollama/models
export OLLAMA_NO_CLOUD=1 OLLAMA_NOPRUNE=1 OLLAMA_NOHISTORY=1
export OLLAMA_VULKAN=false
export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=f16 OLLAMA_KEEP_ALIVE=5m
if [[ "$mode" == smoke-cpu ]]; then
    export CUDA_VISIBLE_DEVICES=-1
    export OLLAMA_LLM_LIBRARY=cpu
    export OLLAMA_CONTEXT_LENGTH=2048
else
    : "${SLURM_JOB_ID:?GPU execution requires a Slurm allocation}"
    export OLLAMA_LLM_LIBRARY=cuda_v13
    # Slurm's global GPU index can be remapped by the GPU cgroup.
    # Require a single visible GPU and pin its UUID, as in the existing deployment.
    gpu_uuid=$(python3 - <<'PY'
import os, subprocess
assignment=os.environ.get('SLURM_STEP_GPUS') or os.environ.get('SLURM_JOB_GPUS','')
if not assignment or len(assignment.split(',')) != 1:
    raise SystemExit('Expected exactly one Slurm-assigned GPU')
visible=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
if len(visible)!=1 or not visible[0].strip().startswith('GPU-'):
    raise SystemExit('Expected exactly one cgroup-visible GPU')
uuid=visible[0].strip()
if assignment.startswith('GPU-') and assignment!=uuid:
    raise SystemExit('GPU UUID differs from Slurm assignment')
if not assignment.startswith('GPU-') and not assignment.isdecimal():
    raise SystemExit('Unsupported GPU assignment')
print(uuid)
PY
)
    export CUDA_VISIBLE_DEVICES="$gpu_uuid"
fi
if ss -ltnH | awk '{print $4}' | grep -Eq ':11436$'; then
    echo 'Port 11436 is occupied; stop its owner before launching.' >&2
    exit 1
fi
[[ -s "$OLLAMA_MODELS/manifests/registry.ollama.ai/library/gemma4/31b" ]]
log="$root/logs/ollama_${mode}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
"$bin" serve >"$log" 2>&1 &
server_pid=$!
cleanup() {
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
ready=false
for attempt in {1..60}; do
    kill -0 "$server_pid"
    if curl -fsS --max-time 2 http://127.0.0.1:11436/api/version >/dev/null 2>&1; then
        ready=true
        break
    fi
    sleep 1
done
[[ "$ready" == true ]]
"$bin" show gemma4:31b >/dev/null
printf 'Gemma 4 31B: %s; log: %s\n' "$OLLAMA_HOST" "$log"
case "$mode" in
    chat) "$bin" run gemma4:31b "$@" ;;
    serve) wait "$server_pid" ;;
    smoke-cpu)
        curl --fail-with-body --silent --show-error --max-time 300 \
            http://127.0.0.1:11436/api/generate \
            -H 'Content-Type: application/json' \
            -d '{"model":"gemma4:31b","prompt":"Hola","think":false,"stream":false,"keep_alive":"1m","options":{"num_ctx":2048,"num_predict":4,"num_thread":8,"num_gpu":0,"temperature":0}}' \
            > "$root/smoke_cpu.json"
        curl -fsS http://127.0.0.1:11436/api/ps > "$root/smoke_cpu_ps.json"
        python3 - "$root/smoke_cpu.json" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    result=json.load(stream)
if result.get('error') or not result.get('done') or result.get('eval_count',0)<1:
    raise SystemExit('Smoke check failed: '+str(result))
with open(sys.argv[1].replace('smoke_cpu.json','smoke_cpu_ps.json')) as stream:
    loaded=json.load(stream)
if not loaded.get('models') or any(model.get('size_vram',0) for model in loaded['models']):
    raise SystemExit('Expected a loaded model with zero GPU memory')
print('CPU inference verified:',result['eval_count'],'tokens; response:',repr(result['response']))
PY
        ;;
esac
