#!/usr/bin/env bash
set -euo pipefail

task_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
share_dir=$(cd -- "$task_dir/../../.." && pwd)
condex_launcher="$(dirname -- "$share_dir")/Shmin_ConDexScale/condex-python"
if [[ -n ${CONDEX_PYTHON:-} ]]; then
    python_bin="$CONDEX_PYTHON"
elif [[ -x "$condex_launcher" ]]; then
    python_bin=$("$condex_launcher" -B -c 'import sys; print(sys.executable)')
else
    python_bin=python3
fi

exec "$python_bin" -B "$task_dir/run.py" --output-root "$share_dir/runs" "$@"
