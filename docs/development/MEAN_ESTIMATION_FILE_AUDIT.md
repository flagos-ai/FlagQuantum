# Mean estimation source audit

The reference is unchanged Qualtran v0.7.0 at
`bcb17bb25360ed68ce3bc084645db3e929799389`.

| Asset | Git blob | Ledger item |
| --- | --- | --- |
| `mean_estimation/__init__.py` | `ce76a8d10a5909daeb7b1113c8cc7f26cc31b410` | Q-0563 |
| `mean_estimation_operator.py` | `1e5b5d7db7b2c397fad8107d3c0e330958c2bb7e` | Q-0566 |
| `mean_estimation_operator_test.py` | `bbc6d9ff32f223237e9506892cb5cb9ed53176fe` | Q-0567 |

The source package initializer contains only its license header. The two
native operations live under the existing Algorithms primitives. No package
export is needed for the empty source surface.

## Binding and order

`CodeForRandomVariable` requires the synthesizer and encoder selection
registers to agree. The caller supplies both bound coherent circuits to
`MeanEstimationOperator.make_on`, then uses `circuit.append(op)`. Controls
and selection wires are live through ports. Encoded values, lookup data
and reflection work use one caller-owned clean pool and are returned to zero.
The phase step finishes cleanup before the reflection borrows that pool.
The native inverse runs the reflection first and then applies the inverse
phase. The locked `-1` in the reflection is emitted as a π phase on its set
temporary flag. The zero mark, feedback, temporary flag roles and primitive
operand order are compared with the locked source.

A single outer control uses either polarity. The native phase step computes
and erases the encoder and lookup unconditionally and controls only the phase
between them. One reusable And scratch wire and one slot combine the outer
control and the sign bit. The reflection is controlled through the shared
reflection emitter. For a power, each step reuses the same clean pool. The
logical call graph retains the original phase and reflection children,
positive-control wrappers, power multiplicity and the two source X calls
on the zero-control wrapper. Native physical zero controls are lowered
inside the two stages.

## Verification and resources

The unchanged source suite passes all 12 tests. The native audit checks
full unitary matrices for the eight original Bernoulli and three Grover
fixtures, and applies the original spectral-overlap criterion to the
native matrices. The Grover encoder uses the existing exact ancilla-free
Circuit control synthesis for wider opaque multi-controlled X calls.
For the two-bit Bernoulli witness, every one of the 32 measurement
histories is checked in each direction with a full complex input and zero
workspace output. The single-bit controlled witness checks both polarities,
positive and inverse powers, and every measurement history. It matches
the direct controlled source matrix and its labels and register order.

| Native fixture | Native wires | Emitted T/T† | Emitted CX | Emitted CCX | Emitted controlled phases | Emitted measurements |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bernoulli, two selection bits, two target bits, precision five | 11 | 20 | 56 | 4 | 10 | 5 |
| Bernoulli, one selection bit, one target bit, precision two, zero-controlled square | 7 | 32 | 60 | 0 | 8 | 8 |

For the first row the uncontrolled source model has peak width 22,
`400*_c0 + 1` T, four Toffoli, nine And, 25 Clifford, ten rotations and nine
measurements. Its opaque ArcTan declaration and controlled-power
denominations differ from native emission. The implemented source resource
method prices one forward uncontrolled step. Source zero power refuses
construction, and the native implementation also rejects zero power.

Q-0563 and Q-0567 are accepted. Q-0566 remains open for source resource estimates of controlled or powered
forms and the retained accuracy/ABI boundaries. The live typed context now
closes concrete multiple external controls through the actual positive source
child and shared predicate owner; see the dependency audit below.
The existing flat operation uses exact bounded integer encoding and coherent
children on the declared ports. The additional
[typed dependency context](MEAN_ESTIMATION_COMPONENT_AUDIT.md) owns explicit
encoder/PREPARE pairs, including measured encoder work and demonstrated clean
synthesizer junk. Explicit caller-owned signal junk preserves the full source
physical action when private cleanup is not valid; this is an expanded native
signature, not the smaller source ABI. The same audit retains a default-32
source SDK phase-decomposition accuracy failure. None of these context checks
closes the outstanding parent scope or fabricates source code serialization.

## Current complete-source disposition

This section supersedes the historical open statements above under the user's
approved faithful-migration closure rule. It does not certify ideal accuracy
of the original SDK decomposition.

| Complete original member | Native responsibility and evidence |
|---|---|
| CodeForRandomVariable fields and post-init | Algorithms descriptor validates identical selection metadata; Ecosystem receives explicitly owned PREPARE/encoder pairs instead of retaining source objects. |
| Mean fields | Existing operation, signature, signed repetitions and concrete precision; source code-object serialization remains unsupported in the original. |
| reflect | Existing prepared-reflection owner with original coefficient -1 and explicit clean-junk or caller-owned signal-junk contract. |
| select | Complex phase context, original encoder port order, exact pairs and signed phase recipe. |
| selection_registers and signature | Original encoder selection descriptors; missing source encoder controls retain the original smaller-ABI refusal. |
| decompose_from_registers | Exact phase-then-reflection typed root and reverse order through explicit child inverses. Actual positive/mixed/multiword controls and signed powers reuse shared Compiler ownership. |
| circuit diagram | Existing U_ko labels, order, controls and powers; original diagram and test assets already mapped. |
| Tests and direct dependencies | Original twelve-test evidence and accepted test parent; complete Bernoulli/Grover complex matrices, applicable raw histories, private/caller junk, source operands, independent SDK profiles and resource comparisons. |

The source-success wide lookup gap is now implemented through the same shared
QROM, including thirteen-bit encodings and 33/62-bit fractions. Every word of
the thirteen-bit tables matches at precisions 4, 32 and 62. Complete typed mean
fixtures retain the actual source-selected signed phase recipes in both
directions. The measured-And certificate proves every erasure branch is the
same channel with its raw scalar weight; public basis columns separately check
complex output and private cleanup, including arbitrary spectators by linearity.

At 63/64 bits the original scalar codec overflows. Native parent declarations
still retain the opaque ArcTan calls and exact inverse context; physical binding
refuses those missing bodies. No mathematical arithmetic algorithm is invented
for an unavailable original gate decomposition. Models remain independent.

Resource pricing now follows existing native ControlledZPower/controlled-S/T
call keys and the shared source classifier. This retains the original 1e-12
tiny-angle Clifford rule instead of extrapolating the old rotation formula.
All seven categories and peaks agree around precisions 38/39/40/41 and through
62/63 for positive and negative powers. These are explicit child-model queries,
not measured instructions or a default price for unknown user callbacks.

The retained upstream/default-32 SDK error, controlled C[And] model failure,
original code-object codec failure and absent control/junk source ports are
separate from missing native work. Expanded caller-junk contexts remain labeled
as expanded signatures. Unproven junk is never advertised as clean. Existing
exact flat arithmetic and literal SDK profiles remain distinct.

This closes the source responsibilities of Q-0566. Q-0564 remains open: actual
serialized ComplexPhaseOracle Adjoint, positive/negative and mixed wrappers
still need scoped constructor context. The mean's explicit live child owners
already cover its relevant direct calls; no nonexistent original code codec is
added to conceal that independent constructor gap.

### Controlled phase dependency correction

Follow-up constructor inspection found that the positive signed-one phase
used a raw SDK stream where the typed source provides three logical calls.
The [shared controlled phase dependency](CONTROLLED_PHASE_DEPENDENCY_AUDIT.md)
now retains that available parent and explicitly labels its native realization
of the opaque controlled And. The mean's forward/inverse, predicate controls,
signed powers, full complex columns, private cleanup and all-history erasure
obligations have been revalidated. This corrects a dependency of the existing
Q-0566 acceptance; it does not add another accepted item. The original generator
stream and its older primitive receipts remain a separate protocol.

### Current primitive and model receipts

| Encoder width / precision | Typed mean actual instructions | Actual measurements | Actual private peak | Original model measurements | Original model peak |
|---|---:|---:|---:|---:|---:|
| 13 / 4 | 985 | 38 | 30 | 6 | 20 |
| 1 / 33 | 813 | 33 | 36 | 64 | 133 |
| 2 / 62 | 1645 | 66 | 66 | 122 | 249 |

Counts include declared quantum matrix primitives. Full inventories, symbolic
T formulas and all seven model categories are retained in
`g2-wide-complex-resource-evidence-20261129.json`. Three explicit native child-model
queries match those source rows with SDK imports blocked. The fixture supplies
encoder/PREPARE model inputs; this is not a default oracle for unknown callbacks.

The concentrated affected regression and local integration pass 428 cases. After
source-exact compile-time saturation/wrap was added, the final 67-case word,
lookup and wide-consumer cohort passes independently in Cirq 1.7 and 1.6. Ten
complete earlier Programs and four full table profiles are identical, allowing
unchanged-body evidence reuse. Both model profiles pass all 73 category/peak
cases and the older SDK additionally passes the 37-case stage/binding cohort.
Strict typing of ten changed Python files and format, lint, architecture, IR/API,
required/Cirq contracts, ownership scopes and English/local links pass. Fifteen
frozen source/dependency blobs match the immutable inventory. Real Kickmix 0.1
Simulator is required by the fixtures; native execution is not silently skipped.
