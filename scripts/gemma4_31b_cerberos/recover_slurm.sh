#!/usr/bin/env bash
# Narrow recovery of the observed stale Duplicate jobid drain on Cerberos.
set -euo pipefail
mode="${1:---check}"
case "$mode" in --check|--resume) ;; *) echo 'Usage: recover_slurm.sh [--check|--resume]' >&2; exit 2 ;; esac
[[ "$(hostname -s)" == cerberos ]]
node=$(scontrol show node cerberos -o)
daemon=$(scontrol show slurmd)
printf '%s\n%s\n' "$node" "$daemon"
scontrol ping
if [[ "$mode" == --check ]]; then
    exit 0
fi
if [[ "$node" != *'State=IDLE+DRAIN '* || "$node" != *'Reason=Duplicate jobid'* ]]; then
    echo 'Expected IDLE+DRAIN with reason Duplicate jobid; inspect current state before recovery.' >&2
    exit 1
fi
if [[ "$node" != *'CPUAlloc=0 '* || "$node" != *'AllocMem=0 '* ]]; then
    echo 'Resources are currently allocated; inspect active jobs before recovery.' >&2
    exit 1
fi
if ! printf '%s\n' "$daemon" | grep -Eq '^Active Steps[[:space:]]*=[[:space:]]*NONE[[:space:]]*$'; then
    echo 'Active Slurm steps exist; inspect them before recovery.' >&2
    exit 1
fi
# The Slurm controller authorizes this operation. Use an administrator account.
# Keep queued jobs, daemon state, credentials, and other users' processes intact.
scontrol update NodeName=cerberos State=RESUME
for attempt in {1..10}; do
    current=$(scontrol show node cerberos -o)
    if [[ "$current" != *'DRAIN'* && "$current" != *'NoResp'* && "$current" != *'State=DOWN'* ]]; then
        printf '%s\n' "$current"
        echo 'Cerberos has registered and is available to Slurm.'
        exit 0
    fi
    sleep 2
done
printf '%s\n' "$current"
echo 'Node has not returned to a healthy registered state; inspect slurmd and controller logs.' >&2
exit 1
