#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 ARM NODE_RANK MASTER_PORT LABEL" >&2
  exit 2
fi

arm=$1
node_rank=$2
port=$3
label=$4
root=/nfs/lvyufeng/flagquantum_codex_16gpu
experiment="$root/sv_pr_final_9dbba_20261226_formal_ab"
results="$experiment/results_world16"
probe_sha256=a84a1ae2abdf175a3217e5b374774117440610869019f5c449b9461407a5caaf
cases="hea-24-16,hea-28-16,islands-24-16,islands-28-16,dense-24-16,dense-28-16,fanout-24-16,fanout-28-16"

mkdir -p "$results"

compute_count() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader |
    awk 'NF {n++} END {print n+0}'
}

deadline=$((SECONDS + 600))
while [[ $(compute_count) -ne 0 ]]; do
  if ((SECONDS >= deadline)); then
    echo "timed out waiting for an idle GPU host" >&2
    exit 1
  fi
  sleep 5
done

nvidia-smi --query-compute-apps=pid,process_name,used_memory \
  --format=csv,noheader >"$results/${label}.pre.occupancy.node${node_rank}.csv"
{
  date -u +'%Y-%m-%dT%H:%M:%SZ'
  sha256sum "$experiment/probe_final_vs_main.py" \
    "$experiment/suite-complex64-v1.json" \
    "$experiment/run_ab_remote.sh"
  printf 'arm=%s node_rank=%d port=%d cases=%s warmups=8 repetitions=30\n' \
    "$arm" "$node_rank" "$port" "$cases"
} >"$results/${label}.launch.node${node_rank}.txt"

set +e
WORLD_SIZE_GPUS=16 timeout 300s \
  "$experiment/run_ab_remote.sh" "$arm" "$node_rank" "$port" "$cases" \
  standard "$probe_sha256" >"$results/${label}.node${node_rank}.log" 2>&1
status=$?
set -e
printf '%d\n' "$status" >"$results/${label}.exit.node${node_rank}"
nvidia-smi --query-compute-apps=pid,process_name,used_memory \
  --format=csv,noheader >"$results/${label}.post.occupancy.node${node_rank}.csv"
exit "$status"
