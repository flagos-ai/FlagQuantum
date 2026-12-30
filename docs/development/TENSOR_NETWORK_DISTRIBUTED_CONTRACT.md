# Tensor-network distributed surface contract

`flagquantum.experimental.distributed.train_distributed_tensor_network` is the
entry point for training one logical tensor-network workload across ranks. It is
a discoverable experimental export, added under an explicit product-owner
directive to bring distributed tensor-network execution to the same maturity as
the statevector and MPS distributed workflows.

The addition is confined to the `distributed` second-level namespace. The stable
root surface, the four low-level
`distributed_tensor_network_{amplitude,amplitudes,expectation,expectations}`
executors, and the slice, shard and evidence records remain non-discoverable
implementation detail.

## Why this is a user workflow and not an implementation step

The excluded categories of the experimental surface reject backend-specific
executors and workflow implementation steps such as export, routing and
deployment. This name is neither. It is the task-level operation a user invokes
to train a tensor-network circuit, and it is the direct analogue of the
`train_distributed_mps` and `train_distributed_statevector` names that the
namespace already publishes. The four amplitude and expectation executors stay
hidden precisely because they are the steps of that workflow rather than
workflows themselves.

## Contract

The function accepts a circuit or FlagQuantum IR, a sequence of parameter tensors,
a step count, an observable and optional slicing controls. It returns a
`ShardedTensorNetworkTrainingResult`. Its declared behaviour is:

1. partition the contraction over a slice plan whose task ownership is
   reported per rank;
2. reduce each rank's partial observable contribution to one expectation that
   every rank reports identically, refusing the reduction when the plan places
   every task on one rank;
3. produce gradients that agree with a single-device adjoint to the declared
   tolerance, with each rank's own contribution reported separately so a dropped
   rank is detectable;
4. distribute the optimizer step, and write one integrity-checked checkpoint per
   rank that a restarted run resumes from;
5. fail closed on an unsupported runtime, on a plan that cannot satisfy the
   declared memory budget, and on a checkpoint generation whose payload
   disagrees with its recorded digest.

`steps` is the absolute total target step count for the trajectory, including
steps already taken by an interrupted leg. A resumed leg reports
`completed_steps == steps` while its loss record holds only the steps that leg
ran.

## Automatic training cuts

Initialize the process group and bind the same circuit and differentiable
parameters on every rank. For a global Z observable, each rank calls

```python
from flagquantum.experimental.distributed import train_distributed_tensor_network

result = train_distributed_tensor_network(
    circuit, parameters, steps=6, observable=dict.fromkeys(range(n_qubits), "z")
)
```

With these defaults the training planner can choose internal bonds, add cuts
to cover all ranks and fit the replay budget, and reuse a plan across steps.
Supply `sliced_labels` to pin a partition. A checkpoint directory, an explicit
checkpoint memory budget or a slice batch size greater than one bypasses this
automatic grid search.

On two, four or eight ranks the planner can recognize a seven-layer 12 by 12 grid
of single-qubit rotations and alternating horizontal and vertical CX matchings.
The first and last matchings must be complete. Interior layers may omit links
while retaining their orientation and order. The planner checks the resulting
contraction tree against the same storage limits as the complete grid.

For complete six-layer square grids with odd side lengths from 7 through 17,
two, four or eight ranks can also use the folded global Z path. Each layer applies
one RX, RY or RZ rotation per wire in row-major order. CX matchings alternate
between horizontal and vertical lines. Start at offset zero for the first two
layers, one for the next two and zero for the last two. Each line leaves one
site unmatched. Its rotation remains independent of the fused CX pairs.

The planner can group more compatible contractions during single-slice CUDA
replay by dropping size-one axes internally. The public result retains its
original shape. For large single-use trees with binary axes, a single-row
replay can also batch independent pairs with different label orders when their
matrix dimensions agree. Ready pairs can wait for matching products from
other levels of the tree. The planner keeps this order only if it reduces
the number of batches. The reverse pass consumes the saved matrices in
reverse batch order. When two slices are assigned to a rank, both can reuse
the same single-row graph in sequence. This optimization requires a
double-precision payload and excludes staged reductions, simultaneous
multi-row capture and deterministic capture.

On shallow grids, adding ranks may leave most small products
on every rank, so compare synchronized step times at both rank counts.

## Scope of the recorded probe

The two-node probe below declares its cut explicitly. Its summaries retain
`scalability_claim_allowed = false` and `release_gate_allowed = false` with
their recorded blockers. On this circuit a cut chosen by peak memory alone
could select a label carried only by state-copy nodes, leaving some ranks with
zero contribution. The probe excludes those labels and checks rank ownership.

The recorded run took the RoCE fabric rather than the socket fallback, swept the
cut width across both labels of the declared cut, and measured five synchronized
amplitude samples after two warmups, so those are evidence rather than
assumptions. What remains outside this contract is cross-host behavior at a cut
wider than the declared one or at more nodes than the recorded pair; capacity and
congestion were not measured; the profiled measurement region contains host
transfers, which keeps a blocker of its own; and the recorded evidence still
covers one circuit with toy parameters.

## Verified implementation

The implementation provides:

1. the distributed contraction, gradient and optimizer legs described above;
2. a two-node probe that checks every leg against the exact complex128
   statevector and records its own scope and blockers;
3. a checked-in pair-level artifact whose run reports accelerator runtime
   evidence rather than a CPU collective;
4. team contract tests pinning the artifact's numbers, placement integrity and
   surviving blockers; and
5. a multinode verification tier that runs the probe alongside the statevector
   and MPS workloads.
