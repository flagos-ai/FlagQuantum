# FlagOS / TLE positive-validation environment blockers (2026-12-26)

This audit attempted to validate the positive FlagOS/TLE path through the
FlagQuantum Module call matrix. No positive completion is claimed. The two
vendor candidate hosts that remained reachable both failed before a FlagQuantum
kernel could be certified.

## Ascend Torch-FL host `jp-910c-169`

Environment: `/public-flash/lvyufeng/miniconda3/envs/torch-fl-ascend-py311`,
with `LD_LIBRARY_PATH` including the environment's `lib` directory;
`torch.__version__ == 2.10.0+cpu` (Torch-FL). `require_flagos_tle("flagos:0")`
had previously passed for the ascend target.

Reproduction: a raw FlagOS allocation/kernel without importing FlagQuantum:

```bash
LD_LIBRARY_PATH=/public-flash/lvyufeng/miniconda3/envs/torch-fl-ascend-py311/lib:$LD_LIBRARY_PATH \
  /public-flash/lvyufeng/miniconda3/envs/torch-fl-ascend-py311/bin/python -c \
  'import torch; torch.ones(4, dtype=torch.complex64, device="flagos:0")'
```

Result (2026-12-26): an `MLIRCompilationError` from the Ascend Triton compiler:

```text
[BytecodeToLinalgIRByBishengirOpt] encounters error:
...: error: dialect 'func' does not implement the bytecode interface,
but found a version entry
...: note: in bytecode version 6 produced by: MLIR22.0.0git
```

The failure is in the vendor compiler/toolchain before FlagQuantum's kernel
code is reached.

## MetaX host `jp-mc550-111`

Environment: `/root/tmp/fq-metax-4d5933a/.venv-4d5933a-v1`, with
`MACA_PATH=/opt/maca` and MACA library paths. Without `MACA_PATH`, the Triton
MetaX driver fails constructing header paths (`NoneType` instead of `str`).
With the path set, the previously recorded FlagGS tests reach a second blocker:

```text
flag_gems/ops/fill.py ... fill_scalar_func ...
triton/_utils.py:105: in canonicalize_dtype
KeyError: 'complex64'   # and 'complex128' in the second parametrised case
```

The failure is in the vendor Triton/FlagGems dtype canonicalisation for both
complex precisions (raw `torch.scalar_tensor(1, dtype=torch.complex64,
device="flagos:0")`). The MetaX environment also has overlapping `triton` and
`flagtree` distributions; the working triton 3.6 installation lacks
`triton.experimental.tle`. These are environment/toolchain blockers rather than
FlagQuantum evidence.

## Consequence

- No positive FlagOS/TLE result is recorded here; the existing provenance and
  admission checks were not weakened to obtain a pass.
- The CUDA A800 auto-selection evidence and Module call matrices remain the only
  accelerator development evidence from this audit.
- A future positive validation must use a working Torch-FL/TLE compiler install
  and rerun the unmodified FlagQuantum call path on that device.
