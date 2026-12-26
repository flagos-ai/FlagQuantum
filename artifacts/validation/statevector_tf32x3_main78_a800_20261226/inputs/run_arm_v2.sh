#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 8 ]]; then
  echo "usage: $0 VARIANT CASE PORT WARMUPS REPETITIONS RUN_TAG OUTPUT_LOG SRC_ROOT" >&2
  exit 2
fi

variant=$1
case_id=$2
port=$3
warmups=$4
repetitions=$5
run_tag=$6
output_log=$7
src_root=$8
probe="$src_root/probe_tf32x3_main78_v1.py"
probe_sha256=3e977f589692555a784aff3b25b24db8d7d72e9517407e124232d13adf817ae9
actual_sha=$(sha256sum "$probe" | awk '{print $1}')
[[ "$actual_sha" == "$probe_sha256" ]] || {
  echo "probe hash mismatch: $actual_sha != $probe_sha256" >&2
  exit 2
}

case "$variant" in
  baseline)
    src="$src_root/src/baseline"
    expected_chain=999d3db8fd119287a5eaa6e92d03e3d200972f1f9c19d81b1cce45d316e6b998
    ;;
  candidate)
    src="$src_root/src/candidate"
    expected_chain=4b5c1b3cb4dddbdd7dcecd5707022fa9140a95a4020071ab785a886901cf8bc4
    ;;
  *)
    echo "unsupported variant: $variant" >&2
    exit 2
    ;;
esac
actual_chain=$(sha256sum "$src/flagquantum/simulation/kernels/triton/statevector/sharding/chain_cut.py" | awk '{print $1}')
[[ "$actual_chain" == "$expected_chain" ]] || {
  echo "chain_cut hash mismatch: $actual_chain != $expected_chain" >&2
  exit 2
}

python=/nfs/lvyufeng/flagquantum_codex_16gpu/cuquantum-venv/bin/python
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CARDS=0,1,2,3,4,5,6,7
export NVIDIA_TF32_OVERRIDE=0
export NCCL_IB_HCA='^=mlx5_102'
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONPATH="$src:$src_root"
export ARM_VARIANT="$variant"
export CASES="$case_id"
export WARMUPS="$warmups"
export REPETITIONS="$repetitions"
export CORRECTNESS=1
export REQUIRE_WRITER_CONFIG=0
export REQUIRE_FAST_REPLAY=0
export FQ_STATEVECTOR_CUT_CACHE_FACTORS=1
export TRITON_CACHE_DIR="/tmp/fq_tf32x3_main78_v2_${variant}_${run_tag}_triton"
export TORCH_EXTENSIONS_DIR="/tmp/fq_tf32x3_main78_v2_${variant}_${run_tag}_torch_ext"
mkdir -p "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"

echo "START arm=$variant case=$case_id warmups=$warmups repetitions=$repetitions tag=$run_tag"
timeout "${TIMEOUT_S:-3600}" "$python" -m torch.distributed.run \
  --nnodes=1 \
  --nproc-per-node=8 \
  --node-rank=0 \
  --master-addr=127.0.0.1 \
  --master-port="$port" \
  "$probe" >"$output_log" 2>&1
echo "DONE arm=$variant case=$case_id tag=$run_tag"
