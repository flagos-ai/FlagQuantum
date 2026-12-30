# Additional interfaces in PR #1666

**Separate review approved · 2026-12-28 · revision 1b1f435**

The first three decisions cover construction, local spin components, output
order and versioned interchange. This supplement asks about the remaining
user-facing operations. No new root names are requested. Existing qubit
calls, argument validation, aliases, defaults and return types must remain
compatible. No deprecations or removals are planned. Release version pending.

## Circuit operations

Expose dimension-aware addressing and gates on Circuit. Resolve register
indices in the receiving circuit. Preserve target order, unitary checks and
control-level checks. Refuse unsupported dimensions instead of projecting
onto a qubit. The explicit alternative is an experimental builder, which
keeps the core smaller but separates gate construction by dimension.
Widen gate's qubits annotation from Iterable[int] | int to the register-aware
union below. Preserve all positional and keyword defaults and return the
same circuit instance. The previous return annotation was Circuit.

Append dimensions: tuple[int, ...] | None = None to KrausChannel. Preserve
existing constructor calls. Validate the product against operator size,
reject invalid dimensions and verify trace preservation. Review dataclass
introspection and serialization compatibility before release.

### Circuit

Signatures from the reviewed source, including implementation-local type aliases.

```text
@property
registers(self) -> tuple[Register, ...]
@property
dimensions(self) -> tuple[int, ...]
@property
state_space(self) -> ProductStateSpace
@property
n_subsystems(self) -> int
@property
dimension(self) -> int
@property
is_qubit(self) -> bool
index(self, operand: int | RegisterIndex) -> int
gate(self: _Builder, name: str, qubits: Iterable[int | RegisterIndex] | int | RegisterIndex, *, params: Mapping[str, Any] | None=None, matrix: Any | None=None, **kwargs: Any) -> _Builder
kraus(self: _Builder, *targets: int | RegisterIndex, operators: Sequence[torch.Tensor]) -> _Builder
dephasing(self: _Builder, target: int | RegisterIndex, probability: float | torch.Tensor) -> _Builder
givens(self: _Builder, target: int | RegisterIndex, *, levels: tuple[int, int], theta: float | torch.Tensor) -> _Builder
controlled_unitary(self: _Builder, control: int | RegisterIndex, target: int | RegisterIndex, *, matrix: torch.Tensor, control_level: int=1) -> _Builder
shift(self: _Builder, qudit: int | RegisterIndex) -> _Builder
clock(self: _Builder, qudit: int | RegisterIndex) -> _Builder
fourier(self: _Builder, qudit: int | RegisterIndex) -> _Builder
sum_gate(self: _Builder, control: int | RegisterIndex, target: int | RegisterIndex) -> _Builder
rxy(self: _Builder, qudit: int | RegisterIndex, *, levels: tuple[int, int], theta: float | torch.Tensor, phi: float | torch.Tensor=0.0) -> _Builder
```

## Observable factories

Add local projectors, number, Hermitian, Gell-Mann and Weyl operators to
Observable. Require dimension and index checks and reject non-Hermitian
expectations. Compare each with a dense reference, including complex inputs.
Existing Pauli operations must retain their qubit normalization.

### Observable

Signatures from the reviewed source, including implementation-local type aliases.

```text
terms: tuple[_PauliTerm, ...]
@staticmethod
projector(target: int | RegisterIndex, level: int) -> LocalObservable
@staticmethod
number(target: int | RegisterIndex) -> LocalObservable
@staticmethod
hermitian(target: int | RegisterIndex, matrix: Any) -> LocalObservable
@staticmethod
gell_mann(target: int | RegisterIndex, index: int) -> LocalObservable
@staticmethod
weyl(target: int | RegisterIndex, a: int, b: int, *, part: str='real') -> LocalObservable
```

## Experimental simulation and training

Keep QuditCircuit and QuditOptions under experimental.simulation only.
Expose the returned QuditResult through that circuit. Allow explicit
opt-in truncation bounds only for non-gradient MPS evolution. Preserve
ordinary ExecutionOptions and RuntimePolicy schemas. Test policy replay,
finite differences against live tensor bindings, exact dense comparisons,
channel trace preservation, seeded sampling and rejection of unsupported
engines. No production maturity upgrade is requested.

### QuditCircuit

Signatures from the reviewed source, including implementation-local type aliases.

```text
__init__(self, dimensions: Sequence[int], *, dtype: torch.dtype=torch.complex128, batch_size: int=1, device: str='cpu', initial_state: torch.Tensor | None=None)
@property
dimensions(self) -> tuple[int, ...]
@property
dtype(self) -> torch.dtype
copy(self) -> QuditCircuit
to_ir(self, registers: tuple[RegisterSpec, ...]=()) -> MixedCircuitIR
@classmethod
from_ir(cls, ir: MixedCircuitIR) -> QuditCircuit
shift(self, qudit: int) -> None
clock(self, qudit: int) -> None
fourier(self, qudit: int) -> None
sum_gate(self, control: int, target: int) -> None
rxy(self, qudit: int, *, levels: tuple[int, int], theta: float | torch.Tensor, phi: float | torch.Tensor=0.0) -> None
unitary(self, matrix: torch.Tensor, qudits: Sequence[int]) -> None
append_qubit_gate(self, instruction: Instruction) -> None
@property
requires_density(self) -> bool
execute(self) -> QuditResult
run(self) -> QuditResult
```

### QuditResult

Signatures from the reviewed source, including implementation-local type aliases.

```text
batched: bool = False
@property
dimensions(self) -> tuple[int, ...]
statevector(self) -> torch.Tensor
probabilities(self, qudits: Sequence[int] | None=None) -> torch.Tensor
@torch.no_grad()
sample(self, shots: int, *, seed: int) -> torch.Tensor
@torch.no_grad()
draw(self, shots: int, *, generator: torch.Generator | None, flat: bool=False) -> torch.Tensor
```

### QuditOptions

Signatures from the reviewed source, including implementation-local type aliases.

```text
method: str | None = 'auto'
max_bond: int | None = None
max_trace_distance: float | None = None
to_dict(self) -> dict[str, object]
@classmethod
from_dict(cls, payload: Mapping[str, Any]) -> QuditOptions
```

## Acceptance and decision

Run the mixed-register example and all mixed circuit integration suites,
then verify qubit-only fixtures, rejected arguments and public signatures
against main. Example use after approval is
`fq.Circuit(fq.Register(2, dim=3)).fourier(0).sum_gate(0, 1)`.
Its joint distribution must put probability 1/3 on each equal pair and
zero on unequal pairs. Document each supported method, return value and
exception before release. Approval excludes unrelated schema changes,
extra exports and changes to existing qubit semantics.

Review owner is the Stable Core API maintainer with simulation reviewers.
On 2026-12-28, the requester explicitly approved this supplement in the
Codex conversation for PR #1666, covering the listed Circuit operations
and addressing, optional KrausChannel dimensions, Observable factories
and experimental simulation interfaces. The original three decisions
remain in effect. Repository review and required checks still apply.
