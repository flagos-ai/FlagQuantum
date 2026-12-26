#!/usr/bin/env bash
set -euo pipefail

host0=jp-a800-171
host1=jp-a800-172
experiment=/nfs/lvyufeng/flagquantum_codex_16gpu/sv_pr_final_9dbba_20261226_formal_ab
results="$experiment/results_world16"
arms=(baseline candidate candidate baseline baseline candidate)
phases=${PHASES:-"1 2 3 4 5 6"}

for phase in $phases; do
  arm=${arms[$((phase - 1))]}
  label=$(printf '%02d_%s' "$phase" "$arm")
  port=$((29941 + phase))
  printf 'launch phase=%d arm=%s port=%d\n' "$phase" "$arm" "$port"
  set +e
  ssh "$host0" "cd '$experiment' && ./run_world16_arm.sh '$arm' 0 '$port' '$label'" &
  pid0=$!
  ssh "$host1" "cd '$experiment' && ./run_world16_arm.sh '$arm' 1 '$port' '$label'" &
  pid1=$!
  wait "$pid0"
  status0=$?
  wait "$pid1"
  status1=$?
  set -e
  printf 'finished phase=%d arm=%s status0=%d status1=%d\n' \
    "$phase" "$arm" "$status0" "$status1"
  if [[ $status0 -ne 0 || $status1 -ne 0 ]]; then
    ssh "$host0" "tail -80 '$results/${label}.node0.log' '$results/${label}.node1.log'"
    exit 1
  fi
done

if [[ $phases == "1 2 3 4 5 6" ]]; then
  ssh "$host0" "printf 'complete\\n' >'$results/COMPLETE'"
fi
