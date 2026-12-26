#!/usr/bin/env bash
set -euo pipefail

root=/nfs/lvyufeng/flagquantum_codex_16gpu
experiment="$root/sv_pr_final_9dbba_20261226_formal_ab"
results="${RESULTS_DIR:-$experiment/results_world8}"
probe_sha256=a84a1ae2abdf175a3217e5b374774117440610869019f5c449b9461407a5caaf
cases="hea-24-8,hea-28-8,islands-24-8,islands-28-8,dense-24-8,dense-28-8,fanout-24-8,fanout-28-8"
arms=(baseline candidate candidate baseline baseline candidate)
phases=${PHASES:-"1 2 3 4 5 6"}

mkdir -p "$results"

compute_count() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader |
    awk 'NF {n++} END {print n+0}'
}

wait_until_idle() {
  local deadline=$((SECONDS + 600))
  while [[ $(compute_count) -ne 0 ]]; do
    if ((SECONDS >= deadline)); then
      echo "timed out waiting for an idle GPU host" >&2
      return 1
    fi
    sleep 5
  done
}

for phase in $phases; do
  arm=${arms[$((phase - 1))]}
  label=$(printf '%02d_%s' "$phase" "$arm")
  port=$((29831 + phase))
  wait_until_idle
  nvidia-smi --query-compute-apps=pid,process_name,used_memory \
    --format=csv,noheader >"$results/${label}.pre.occupancy.csv"
  {
    date -u +'%Y-%m-%dT%H:%M:%SZ'
    sha256sum "$experiment/probe_final_vs_main.py" \
      "$experiment/suite-complex64-v1.json" \
      "$experiment/run_ab_remote.sh"
    printf 'phase=%d arm=%s port=%d cases=%s warmups=8 repetitions=30\n' \
      "$phase" "$arm" "$port" "$cases"
  } >"$results/${label}.launch.txt"
  set +e
  "$experiment/run_ab_remote.sh" "$arm" 0 "$port" "$cases" standard \
    "$probe_sha256" >"$results/${label}.log" 2>&1
  status=$?
  set -e
  printf '%d\n' "$status" >"$results/${label}.exit"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory \
    --format=csv,noheader >"$results/${label}.post.occupancy.csv"
  if [[ $status -ne 0 ]]; then
    exit "$status"
  fi
  [[ $(compute_count) -eq 0 ]]
done

printf 'complete\n' >"$results/COMPLETE"
