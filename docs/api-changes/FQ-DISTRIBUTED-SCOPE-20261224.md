# API change: explicit distributed execution scope (`fq.distributed`)

## Authorization and scope

Implementation is authorized by the user's 2026-12-24 request to make the
public `with fq.distributed(...)` usage real and to record the reviewed API
contract for it. The request explicitly showed the intended call shape:

```python
with fq.distributed(process_group=process_group):
    result = fq.run(circuit, method="mps", max_bond=32)
```

This document records that instruction and the implementation contract. Normal
API-owner review and merge approval remain required on the PR. Integration owns
the additive contract and root export. Runtime owns scope binding, collective
masking, and cleanup. No existing public export, signature, wire schema,
checkpoint schema, or execution-plan schema is changed. The historical public
API baseline is not regenerated.

## User journey and names

`fq.distributed` is a keyword-only context manager exported at the package root
and at `flagquantum.runtime.distributed`:

```python
(
    *,
    backend: str | None = None,
    process_group: Any | None = None,
    world_size: int | None = None,
    rank: int | None = None,
    local_rank: int | None = None,
    device: torch.device | str | None = None,
) -> Iterator[TorchDistributedContext]
```

The root and runtime exports must remain the same callable object:
`fq.distributed is fq.runtime.distributed.distributed`. The yielded
`TorchDistributedContext` is the existing runtime record, not a second
public type.

## Three-state lifecycle

1. Outside a scope, existing `torch.distributed` behavior is unchanged.
   Collectives resolve the default process group or an explicit group exactly
   as before.
2. A single-rank scope creates no process group, no transport, and no owned
   communication state. The scope masks any unrelated initialized default
   process group: `active_process_group()` is `None`, collectives are skipped,
   and statevector gradient reduction zeros gradients that the rank does not
   own. An unrelated default group installed by the caller remains intact
   after the scope exits.
3. A multi-rank scope binds a live process group for the enclosed block.
   Collectives use that group. Peer-to-peer ranks are translated from
   group-local indices to default-group global indices.

The same rules apply to `fq.run`, `fq.train`, planner execution, and
distributed backend-policy resolution: an active scope supplies the effective
world size, rank, and transport group.

## Group ownership and cleanup

- A caller-supplied `process_group` is attached without taking ownership. The
  scope validates rank, world size, and backend against the supplied group.
  The caller-owned group is never destroyed by the scope, and any pre-existing
  default group remains alive after the scope exits.
- With `process_group=None` and `world_size > 1`, the scope either validates a
  matching existing default process group or initializes one from the launcher
  environment. The scope creates an owned full-world group for the enclosed
  block, destroys that owned group on exit, and destroys the default group only
  when the scope initialized the default group itself.
- A scope that cannot finish setup cleans up any owned group or default group
  created before the failure.
- Scope state is bound per execution context. Nested scopes are rejected with
  `ValidationError`; the outer scope remains active after a rejected inner
  attempt.

## Validation and failure behavior

- `world_size` must be a positive integer and `rank`/`local_rank` must be
  non-negative integers. Explicit values conflicting with `WORLD_SIZE`, `RANK`,
  or `LOCAL_RANK`, or with a supplied process group, raise `ValidationError`.
  A partial launcher environment raises `ValidationError`.
- `backend` is normalized among `auto`, `flagos`, `nccl`, and `gloo`. Any other
  value raises `CapabilityError`. `nccl` requires a CUDA device, `gloo`
  requires a CPU device, and `flagos` requires a FlagOS logical device;
  incompatible pairs raise `CapabilityError` or `ValidationError`.
- Supplying `process_group` requires an initialized `torch.distributed`
  runtime. An invalid or non-group object raises `ValidationError`.
- Internal paths that create new groups with `torch.distributed.new_group` fail
  closed with `RuntimeError` when the active scope is a single-rank scope or a
  proper subgroup of the default world. `new_group` is collective over the
  default world group, so these paths cannot safely create subgroups from only
  the scope's members.
- Resident statevector execution rejects an active scope with `RuntimeError`.
  Statevector graph capture/replay and the 2x8 hierarchical statevector
  exchange are disabled inside an active scope because the retained
  implementations assume the default group.

## Compatibility and acceptance

Only `distributed` is added at the root. The change is additive: no root export
is removed and no existing signature or default changes. The candidate
contract is `contracts/distributed-scope-v1-candidate.json`. Consumer tests are
`tests/unit/test_distributed_scope.py`; snapshot protection is checked by
`tools/architecture/public_api_snapshot.py`.

`implementation_authorized` is `true` for this PR. `release_authorized` is
`false`: this approval records the implementation contract, not release
certification or a maturity claim.
