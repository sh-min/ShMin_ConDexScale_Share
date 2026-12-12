#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "$0")" && pwd)
share=$(cd -- "$here/../.." && pwd)
work=${S2_WORKSPACE:-"$(dirname -- "$share")/Shmin_ConDexScale"}
reference=${S2_REFERENCE:-"$work/reference/scale-aware-contact-transfer"}
py=${S2_PYTHON:-/usr/bin/python3.12}
deps=${S2_DEPS:-"$work/tmp/s2_reference_py312"}
revision=9f42d939c031835cecb5735c0a935d27bb62f29f
command=${1:-help}
if (( $# )); then shift; fi
if [[ "$command" == -h || "$command" == --help || "$command" == help ]]; then
    cat <<'EOF'
run.sh setup                     Install the reference requirements for Python 3.12
run.sh scene [--phase ...]       Inspect synchronized S2 observations
run.sh s2 [--phase open_start]   Run pretrained ConDex Net1/Net2 and check their exact robot contact sites
run.sh s2 --observed-groups       Evaluate supplied S2 hand/link groups
run.sh s2 --checkpoint PT        Evaluate learned shared PRN/CAN proposals
run.sh preview-opening RUN_DIR   Render a prescribed opening from a two-gripper run
run.sh probe-opening RUN_DIR     Try physically actuated opening with two grippers
run.sh teacher TRAIN_SCENE ...   Generate training labels from contact mechanics
run.sh train LABELS --output PT  Train the shared model on supplied supervision
run.sh reference-box            Run the reference repository's own box scenario
EOF
    exit 0
fi
if [[ "$command" == setup && ! -d "$reference" ]]; then
    mkdir -p -- "$(dirname -- "$reference")"
    git clone --single-branch --branch feat/conic-contact-validation \
        https://github.com/overjs94/scale-aware-contact-transfer.git "$reference"
    git -C "$reference" checkout --detach "$revision"
fi
if [[ "$(git -C "$reference" rev-parse HEAD 2>/dev/null || true)" != "$revision" ]]; then
    echo "Expected reference $revision in $reference. Run 'bash run.sh setup' for a new checkout." >&2
    exit 1
fi
"$py" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "S2_PYTHON must be Python 3.12 for these binary packages")'
if [[ "$command" == setup ]]; then
    # exFAT cannot host symlink-based virtual environments.
    "$py" -m pip --disable-pip-version-check install --no-cache-dir --no-compile \
        --target "$deps" -r "$reference/requirements-validated.txt"
    "$py" "$reference/tools/fetch_panda_meshes.py"
    exit 0
fi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$reference/src:$deps:$deps/cmeel.prefix/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$deps/cmeel.prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export S2_WORKSPACE="$work" S2_REFERENCE="$reference"
if [[ -z "${S2_TORCH_PYTHON:-}" && -x "$HOME/miniforge3/envs/lerobot-312/bin/python" ]]; then
    export S2_TORCH_PYTHON="$HOME/miniforge3/envs/lerobot-312/bin/python"
fi
case "$command" in
    scene|s2) exec "$py" "$here/run.py" "$command" "$@" ;;
    preview-opening) export MUJOCO_GL="${MUJOCO_GL:-egl}"; exec "$py" "$here/preview_opening.py" "$@" ;;
    probe-opening) exec "$py" "$here/probe_opening.py" "$@" ;;
    teacher) exec "$py" "$here/teacher.py" "$@" ;;
    train) exec "$py" "$here/train.py" "$@" ;;
    reference-box)
        # The reference uses paths relative to its own root for native assets.
        if (( $# )); then echo "reference-box takes no arguments" >&2; exit 2; fi
        mkdir -p -- "$share/runs/reference_box"
        out=$(mktemp -d "$share/runs/reference_box/run-XXXXXXXX")
        echo "Reference box output: $out"
        cd -- "$reference"
        "$py" tools/fetch_panda_meshes.py
        "$py" tools/fetch_robotiq_assets.py
        if [[ ! -s outputs/robotiq_2f85/report.json ]]; then
            "$py" tools/run_robotiq_clamp.py
        fi
        exec "$py" tools/run_full_scenarios.py --tasks box --variants full --output "$out" ;;
    *) echo "Unknown command: $command" >&2; exit 2 ;;
esac
