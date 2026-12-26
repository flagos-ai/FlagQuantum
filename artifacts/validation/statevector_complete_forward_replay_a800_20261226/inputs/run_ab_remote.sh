#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 6 ]]; then
  echo "usage: $0 {baseline|candidate} NODE_RANK MASTER_PORT CASES {smoke|standard} PROBE_SHA256" >&2
  exit 2
fi

arm=$1
node_rank=$2
master_port=$3
cases=$4
mode=$5
probe_sha256=$6

root=/nfs/lvyufeng/flagquantum_codex_16gpu
experiment="$root/sv_pr_final_9dbba_20261226_ab"
case "$arm" in
  baseline)
    src="$root/sv_pr_baseline_20261226_78d3b7/src"
    ;;
  candidate)
    src="$root/sv_pr_final_20261226_9dbba/src"
    ;;
  *)
    echo "unsupported arm: $arm" >&2
    exit 2
    ;;
esac

host_tools=/tmp/nfs/lvyufeng/flagquantum_codex_16gpu/host_path_1231
python="$root/cuquantum-venv/bin/python"
probe="$experiment/probe_final_vs_main.py"
actual_sha=$(sha256sum "$probe" | awk '{print $1}')
if [[ "$actual_sha" != "$probe_sha256" ]]; then
  echo "probe hash mismatch: $actual_sha != $probe_sha256" >&2
  exit 2
fi

if [[ "$mode" == "smoke" ]]; then
  warmups=2
  repetitions=3
elif [[ "$mode" == "standard" ]]; then
  warmups=8
  repetitions=30
else
  echo "unsupported mode: $mode" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CARDS=0,1,2,3,4,5,6,7
export NVIDIA_TF32_OVERRIDE=0
export NCCL_IB_HCA='^=mlx5_102'
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONPATH="$src:$host_tools:$experiment"
export ARM_VARIANT="$arm"
export CASES="$cases"
export WARMUPS="$warmups"
export REPETITIONS="$repetitions"
export CORRECTNESS=1
export FQ_STATEVECTOR_CUT_CACHE_FACTORS=1
export TRITON_CACHE_DIR="/tmp/fq_pr_final_9dbba_${arm}_triton_${node_rank}"
export TORCH_EXTENSIONS_DIR="/tmp/fq_pr_final_9dbba_${arm}_torch_ext_${node_rank}"
mkdir -p "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"

if [[ "${WORLD_SIZE_GPUS:-8}" == "16" ]]; then
  exec "$python" -m torch.distributed.run \
    --nnodes=2 \
    --nproc-per-node=8 \
    --node-rank="$node_rank" \
    --master-addr=10.1.15.171 \
    --master-port="$master_port" \
    "$probe"
fi

exec "$python" -m torch.distributed.run \
  --nnodes=1 \
  --nproc-per-node=8 \
  --node-rank=0 \
  --master-addr=127.0.0.1 \
  --master-port="$master_port" \
  "$probe"
