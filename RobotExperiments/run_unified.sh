#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "$0")" && pwd)
share=$(cd -- "$here/.." && pwd)
work=${S2_WORKSPACE:-"$(dirname -- "$share")/Shmin_ConDexScale"}
reference=${S2_REFERENCE:-"$work/reference/scale-aware-contact-transfer"}
py=${S2_PYTHON:-/usr/bin/python3.12}
deps=${S2_DEPS:-"$work/tmp/s2_reference_py312"}
revision=9f42d939c031835cecb5735c0a935d27bb62f29f
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$work/tmp"
export TRANSFER_DEPS="${TRANSFER_DEPS:-$work/tmp/shared_transfer_py312}"
export S2_TORCH_PYTHON="${S2_TORCH_PYTHON:-$HOME/miniforge3/envs/lerobot-312/bin/python}"
command=${1:-}
if [[ "$command" == setup && ! -d "$reference" ]]; then
    mkdir -p -- "$(dirname -- "$reference")" "$TMPDIR"
    git clone --single-branch --branch feat/conic-contact-validation \
        https://github.com/overjs94/scale-aware-contact-transfer.git "$reference"
    git -C "$reference" checkout --detach "$revision"
fi
if [[ "$(git -C "$reference" rev-parse HEAD 2>/dev/null || true)" != "$revision" ]]; then
    echo "Expected reference $revision in $reference. Run 'bash RobotExperiments/run_unified.sh setup' for a new checkout." >&2
    exit 1
fi
"$py" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "S2_PYTHON must be Python 3.12 for these binary packages")'
if [[ "$command" == setup ]]; then
    mkdir -p -- "$TMPDIR"
    # exFAT cannot host symlink-based virtual environments.
    "$py" -m pip --disable-pip-version-check install --no-cache-dir --no-compile \
        --target "$deps" -r "$reference/requirements-validated.txt"
    "$py" "$reference/tools/fetch_panda_meshes.py"
    "$S2_TORCH_PYTHON" -m pip install --disable-pip-version-check --no-compile --no-cache-dir \
        --target "$TRANSFER_DEPS" --no-deps --only-binary=:all: \
        trimesh==4.12.2 rtree==1.4.1 python-fcl==0.7.0.11 fast-simplification==0.2.0
    exit 0
fi
export PYTHONPATH="$reference/src:$deps:$deps/cmeel.prefix/lib/python3.12/site-packages:$TRANSFER_DEPS${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$deps/cmeel.prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export S2_WORKSPACE="$work" S2_REFERENCE="$reference"
if [[ "$command" == video ]]; then
    shift
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
    exec "$py" "$here/transfer/anchor_video.py" "$@"
fi
exec "$py" "$here/transfer/unified.py" "$@"
