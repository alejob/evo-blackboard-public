#!/usr/bin/env bash
set -euo pipefail
deployment="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$deployment/.venv/bin:$PATH"
exec "$deployment/.venv/bin/python" "$deployment/source/scripts/a16_cerberos/runtime.py" --root "$deployment" "$@"
