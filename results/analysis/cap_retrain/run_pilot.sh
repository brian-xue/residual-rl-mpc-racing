#!/bin/bash
# Pilot of docs/fixed_cap_retrain_plan.md: arms 3 (scratch) and 4 (fine-tuned), seeds 0 and 2, 500k steps, one at a time
# (each run already uses 8 workers).
set -euo pipefail
cd "$(dirname "$0")/../../.."
O=results_st_pacejka/cap_retrain/pilot; R=results_st_pacejka/slip_rl/R
for s in 0 2; do
  for arm in ft scratch; do
    d=$O/$arm/s$s; mkdir -p "$d"
    [ -f "$d/final.zip" ] && continue
    init=(); [ $arm = ft ] && init=(--init-from "$R/s$s/$(cat $R/s$s/protocol_selected.txt)")
    .venv/bin/python -m pilot.train_residual --config configs/pilot_st_pacejka_slip_res_cap.yaml --seed $s \
      --steps 500000 --out "$d" ${init[@]+"${init[@]}"} > "$d/train_stdout.log" 2>&1
    echo "$(date +%T) $arm/s$s done"
  done
done
