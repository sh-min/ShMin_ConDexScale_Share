#!/usr/bin/env bash
# Four original-model cases with the 2026-12-12 settings.
set -euo pipefail
base=$(cd -- "$(dirname -- "$0")" && pwd)
data="${DEMO_ROOT:-$base/../../../Shmin_ConDexScale/data/demo_share_261127}"
mkdir -p "$base/../../runs"
out=$(mktemp -d "$base/../../runs/original-XXXXXXXX")
echo "Output directory: $out"
for episode in 1_S1-A-2 2_S1-B-2 3_S1-C-2; do
    case_id=${episode#*_}
    bash "$base/table_assembly/run_case.sh" --case "${case_id%-2}" --stage physics \
        --episode-dir "$data/$episode" --net1 original --contact-policy latest-mesh-valid \
        --collision-dir "$data/$episode/collision" --output-root "$out/$episode"
done
bash "$base/../s2_contact_transfer/run.sh" s2 --episode "$data/4_S2" \
    --two-grippers --target-scale 1.25 --target-masses 1.0 0.1 --replay --output "$out/S2"
