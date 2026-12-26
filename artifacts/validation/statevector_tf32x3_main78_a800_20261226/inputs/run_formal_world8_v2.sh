#!/usr/bin/env bash
set -euo pipefail

root=/nfs/lvyufeng/flagquantum_codex_16gpu/sv_tf32x3_main78_formal_20261226
out="$root/results/formal_world8_v2"
log="$out/run.log"

cases=(
  hea-24-8
  hea-28-8
  islands-24-8
  islands-28-8
  dense-24-8
  dense-28-8
  fanout-24-8
  fanout-28-8
)

if [[ -e "$log" ]]; then
  echo "refusing to overwrite existing formal result set: $log" >&2
  exit 73
fi
mkdir -p "$out"
printf 'START runner=formal_world8_v2 date=%s host=%s\n' \
  "$(date -Is)" "$(hostname)" >>"$log"
printf 'INVALIDATED formal_world8_v1 reason=master_port_EADDRINUSE port=35410 arm=hea-28-8_baseline_A3 date=%s\n' \
  "$(date -Is)" >>"$log"

choose_port() {
  python3 - <<'PY'
import socket

for port in range(25000, 32000):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        continue
    finally:
        sock.close()
    print(port)
    break
else:
    raise SystemExit("no free port in 25000-31999")
PY
}

if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then
  echo "node is not idle; refusing to launch" >&2
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory \
    --format=csv,noheader >&2
  exit 75
fi

variants=(
  baseline
  candidate
  candidate
  baseline
  baseline
  candidate
)
tags=(A1 B1 B2 A2 A3 B3)

for case_id in "${cases[@]}"; do
  for index in 0 1 2 3 4 5; do
    if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then
      echo "node became busy before case=$case_id index=$index" >&2
      nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory \
        --format=csv,noheader >&2
      exit 75
    fi
    variant=${variants[$index]}
    tag=${tags[$index]}
    arm_log="$out/${case_id}_${variant}_${tag}.log"
    if [[ -e "$arm_log" ]]; then
      echo "refusing to overwrite arm log: $arm_log" >&2
      exit 74
    fi
    port=$(choose_port)
    printf 'ARM_START case=%s variant=%s tag=%s port=%s date=%s\n' \
      "$case_id" "$variant" "$tag" "$port" "$(date -Is)" >>"$log"
    start=$(date +%s)
    bash "$root/run_arm_v2.sh" \
      "$variant" "$case_id" "$port" 8 30 "$tag" "$arm_log" "$root"
    elapsed=$(($(date +%s) - start))
    printf 'ARM_DONE case=%s variant=%s tag=%s port=%s seconds=%s date=%s\n' \
      "$case_id" "$variant" "$tag" "$port" "$elapsed" "$(date -Is)" >>"$log"
  done
done

printf 'DONE runner=formal_world8_v2 date=%s\n' "$(date -Is)" >>"$log"
