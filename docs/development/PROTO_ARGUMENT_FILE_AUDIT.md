# Legacy argument wire format source audit

## Bessel, Hankel and Airy constructor dependency — 2026-12-01

The unchanged decoder successfully constructs all ten Bessel/Hankel/Airy
families that the native whitelist previously refused. The existing bounded
AST dispatch now admits besselj, bessely, besseli, besselk, hankel1, hankel2,
airyai, airybi, airyaiprime and airybiprime. No new parser, execution backend or
public entry is introduced. Existing text/integer/exponent budgets remain.

Symbolic arguments, exact expression classes, source bytes and a mixed
Piecewise case pass through the complete argument suite. Ten numeric inputs
also retain original values and types and roundtrip through actual component
library count fields with byte-identical serialization. The complete argument,
component, register, infrastructure and trigonometric consumer regression plus
unchanged source tests passes253cases with108retained source protobuf warnings.
Strict typing passes both complete changed Python files. Black/Ruff, scope,
architecture, IR and protected API checks pass. These format functions emit no
primitives and own no work registers. Existing measured Piecewise execution
evidence remains applicable. Q-0864 stays open for further source constructors
and standalone relational transport under the existing int-or-Expr contract.

The reference is Qualtran v0.7.0 at
`bcb17bb25360ed68ce3bc084645db3e929799389`. The frozen files are
verified by their Git blob hashes.

| Source file | Blob | Native owner |
| --- | --- | --- |
| `protos/args.proto` | `f967f4a41c47ba005fe82e8018f08a67e43d1303` | Three wire descriptors in `legacy_arguments.py` |
| `protos/args_pb2.py` | `65f741b5a144f58b8914479cd609be3be1cc60b2` | Private runtime descriptors with matching fields and tags |
| `protos/args_pb2.pyi` | `5ea037cbb4d22a74df33f76f14ac1708726e44dc` | Typed native byte and value contracts |
| `serialization/__init__.py` | `a79cdd57a577d220fc8fa47a94186302dfda6aa0` | The existing Compiler formats namespace has the same docstring-only initialization |
| `serialization/args.py` | `68c2b3136d36287d07c2814ed520eaecd98d2425` | Six native encode/decode functions and an explicit symbolic text grammar |
| `serialization/args_test.py` | `d099ec8fde0a01f3443218c362556bd4f8a85b15` | Five tests run unchanged, with separate native wire comparisons |

The signed int64 and expression string arms retain their proto3 oneof,
including the distinct presence of explicitly encoded integer zero.
Arrays carry a NumPy .npy byte stream with pickle disabled. The source
complex wire carries two float32 fields, so roundtrips preserve precisely
that precision. The source complex decoder's type hint names
`IntOrSympy` while its implementation reads the actual `Complex` fields.
The native decoder binds the dedicated complex descriptor.

The symbolic decoder builds SymPy nodes from a bounded AST. It admits
scalar numbers, named symbols, selected constants, arithmetic, and
selected arithmetic functions such as `floor`, `sqrt`, and `log`.
Piecewise values may use comparison, equality, inequality and Boolean
predicates, with nested branches. The arithmetic grammar also admits
`Mod`, `KroneckerDelta`, `binomial`, and `factorial`.
Unknown calls, attribute access and subscripts raise a serialization error
inside branches as well as at the root. Integer, exponent and combinatorial
checks bound eager evaluation. Missing oneof arms, object arrays and archive
containers also report explicit errors.

The source numeric encoder rejects standalone relations, while the generic
source decoder accepts standalone relational text supplied directly in the
wire message. Native numeric decoding rejects Boolean-valued roots. The
source grammar also accepts additional numeric constructors, and the text
format loses symbol assumptions when only the name is printed. These
boundaries remain tracked in Q-0864.

A piecewise dimension roundtrips through register declarations and a
library count map with source bytes intact. At the two selected parameter
values, the decoded shape binds three and four controls through normal
append. The tests compare the forward and erase gates, operands and
feedback. Each of the four and eight respective erasure histories restores
the input complex amplitudes with the expected branch factor and clears the
work bits.

| Controls | Observed instructions | Source QEC model |
| --- | --- | --- |
| 3 | 8 T/Tdg and 2 measurements | 2 AND and 2 measurements, logical width 5 |
| 4 | 12 T/Tdg and 3 measurements | 3 AND and 3 measurements, logical width 7 |

Wire tests cover signed int64 endpoints, exact float32 bytes, structured
and endian-specific dtypes, scalars, empty arrays and Fortran order.
The shared protobuf factory uses the optional runtime on demand and
serves both arguments and standalone resource annotations. The format
layer carries values and emits zero quantum operations. Compiled program
formats and execution admission are owned by their existing contracts.

## Generated count symbols and product grouping — 2026-11-20

Actual ArcTan depth-one libraries contain the source allocator's `_c0` atom.
The shared bounded parser now accepts single-underscore symbol names, including
inside Piecewise predicates. Double-underscore names, attribute access, indexed
values and arbitrary calls retain their refusal. The AST builds symbolic nodes
without resolving names to Python objects.

The actual symbolic ArcSin cost also exposes a structural codec defect. Binary
left-associated multiplication distributed a scalar into an intermediate sum,
changing the original printed expression despite equal mathematics. The parser
now collects factors into one SymPy product. The unchanged source model then
roundtrips with exact wire bytes at depths zero, one and two. The trigonometric
foreign tests protect that real library. Existing integer/exponent/combinatorial
budgets and unsupported-code cases remain active.

## Euler constant text decoding correction — 2026-11-30

The original text decoder resolves EulerGamma to the SymPy Euler constant.
The native bounded parser previously created an ordinary symbol with that
name, silently changing the value while preserving its printed spelling.
Text decoding now uses the same constant already owned by the structured
symbolic-term codec. Both the standalone constant and a sum with a free symbol
compare exact bytes, decoded values and types against unchanged source.
The source itself loses assumptions on a printed positive symbol; native
decoding retains that original limitation.

Fresh source-success probes also confirm missing gamma, sinh, cosh, atan2 and
erf text constructors. Those remain actual native gaps on Q-0864. This
constant correction does not close the complete argument source file.

Current joint argument/trigonometric regression passes 74 cases with eight
original protobuf deprecation warnings. Strict typing covers the parser and
argument tests; Black, Ruff and Compiler ownership checks pass. The joint
regression exposed two obsolete refusal fixtures for already accepted 13-bit
inputs and 33-bit targets. Their rejection assertions were removed to match
the published wide-domain implementation and existing execution certificates.
Negative widths, Boolean width, signature and symbolic binding refusals remain.

## Numeric constructor follow-up — 2026-11-30

The existing bounded AST decoder now admits gamma, sinh, cosh, atan2 and erf
through the same explicit SymPy constructor dispatch as its existing numeric
functions. No external callable lookup is introduced. Standalone expressions
and a Piecewise containing gamma and erf compare exact source wire bytes,
decoded expression types and values. Positive-symbol assumption loss remains
the original text-format behavior. Gamma shares the existing factorial
integer-argument budget before eager evaluation. Unknown calls, attributes,
subscripts and root relations keep their existing refusal assertions.

The concentrated argument/trigonometric regression passes 80 cases with eight
original protobuf warnings. Strict typing covers both changed Python files;
Black, Ruff, Compiler scope and whitespace checks pass. The direct eight-value
source/native intake now matches every decoded result, including EulerGamma.
Complete Q-0864 stays open for broader source numeric constructors and root
relational transport. This follow-up does not claim arbitrary parse_expr
compatibility. These format operations emit no quantum primitives and own no
work bits. Existing Piecewise width/count consumers retain their exact gate,
feedback, full-complex-branch and work-zero certificates.

## Complete elementary-function families — 2026-11-30

The original argument text codec successfully roundtrips tanh, coth, sech,
csch, asinh, acosh, atanh, acoth, asech, acsch, cot, sec, csc, acot, asec and
acsc. A fresh sixteen-value unchanged-source intake found that the native
explicit constructor table rejected every one. The existing bounded AST owner
now dispatches these constructors through the same SymPy path as sin/cos and
sinh/cosh. No callable discovery or reference-source modification is involved.
The original source bytes, expression types and values match for each family,
including inverse-hyperbolic and reciprocal functions inside Piecewise.

The complete argument-file regression passes 71 cases. Its existing code,
attribute, subscript, unknown-call, root-relation and eager-integer budget
refusals remain active. Ten trigonometric library consumers and 84 register
integration cases pass together. Strict typing passes both changed Python
files; Black, Ruff, Compiler scope and architecture pass. This format-only
change emits zero primitives, owns no quantum workspace and reuses the exact
existing Piecewise consumer amplitude, feedback and cleanup evidence.

Complete Q-0864 remains open for further source constructors and standalone
relational decoding. A bounded explicit grammar does not establish arbitrary
parse_expr compatibility. Intake and regression receipts use the
 g2-phase-nondefault-elementary-family prefix in the external reference folder.

## Special-function constructor closure — 2026-11-30

A fresh unchanged-source intake verifies successful symbolic round trips for
all eighteen missing error, gamma/zeta and integral constructors. The bounded
Compiler parser now owns erfc, erfi, erfinv, erfcinv, loggamma, polygamma, beta,
zeta, dirichlet_eta, lowergamma, uppergamma, sinc, Si, Ci, Shi, Chi, Ei and
expint through its existing explicit dispatch. Source wire bytes, decoded
values and expression classes match, including mixed Piecewise expressions.
Unknown callables and all existing syntax restrictions retain their checks.
Large eager integer arguments for the added gamma/zeta/integral constructors
are rejected before evaluation using the existing decode budget.

The concentrated argument, trigonometric-library and component-infrastructure
regression passes 115 cases with four existing source protobuf warnings.
Strict typing passes both changed Python files. This format-only dependency
emits zero primitives and owns zero workspace. Existing measured predicate
consumer evidence covers full complex branches, feedback and work cleanup.
The initial command used an incorrect test filename and collected no cases.
Only the corrected 115-case run supplies acceptance evidence.

Complete Q-0864 remains open for standalone relational transport and additional
source expression constructors. Source parse_expr accepts a larger language
than the deliberately bounded native AST. This batch establishes the listed
constructor families, without claiming unrestricted expression equivalence.

## Factorial product constructor dependency — 2026-11-30

Fresh unchanged-source intake identifies eleven successful combinatorial
constructors rejected by native decoding. This implementation closes factorial2,
subfactorial, RisingFactorial and FallingFactorial through the existing explicit
numeric dispatch. Symbolic roots, mixed Piecewise values and finite positive and
negative numeric cases retain source bytes, exact classes and values. Large
integer evaluation is bounded before construction, including negative odd double
factorials and both signs of factorial-product length. The other seven probed
constructors remain actual gaps. No reference code is changed.

The unchanged five-test source suite passes. The initial two native commands
referenced incorrect filenames and collected no cases. Only the corrected full
file regression is acceptance evidence. This format dependency emits zero
primitives and owns zero work bits. Existing measured Piecewise consumers retain
their exact complex-history, feedback and workspace checks. Standalone relations
remain outside the existing int-or-Expr contract, and the complete Q-0864 parent
stays open. Architecture, IR and public API baseline checks pass.

The final concentrated regression passes 134 cases in 4.23 seconds with four
retained source protobuf warnings. Strict typing passes both complete Python
files. Black, Ruff, Compiler scope and whitespace checks pass.

## Complete probed combinatorial sequence family — 2026-11-30

The seven remaining successful constructors from the eleven-value intake are
implemented in the same explicit numeric owner: catalan, harmonic, fibonacci,
lucas, bernoulli, euler and bell. Source-printed symbolic roots and polynomial
variants retain exact bytes, expression classes and values. Numeric wire probes
also cover finite negative Fibonacci/Lucas indices, generalized harmonic values
and Bernoulli/Euler/Bell polynomials. Mixed Piecewise consumers use the existing
predicate grammar. All integer constructor arguments obey the existing decode
budget before eager evaluation. No reference file or public type is changed.

The complete native argument file, direct trigonometric and component consumers,
and five unchanged source tests pass together: 171 cases in 3.95 seconds with
four retained original protobuf warnings. Strict typing passes both complete
changed Python files. Black, Ruff, Compiler scope and whitespace checks pass.
This closes all eleven concrete combinatorial gaps from the recorded intake.
Format conversion has zero primitive instructions and zero quantum workspace;
existing complex measured Piecewise consumer evidence is retained unchanged.

The whole argument parent remains open. The source decoder accepts arbitrary
SymPy parse_expr inputs, including Boolean-valued roots outside the existing
int-or-Expr contract and further numeric constructors. Passing these concrete
families does not prove unrestricted grammar equivalence. Symbol assumption
loss remains the original text wire limitation. Further intake must identify a
source-success path and its native owner before extending this grammar.

## Named mathematical constants — 2026-11-30

Independent unchanged-source intake shows Catalan, GoldenRatio and
TribonacciConstant decode as their respective SymPy NumberSymbol constants.
Native decoding previously returned ordinary Symbol objects with the same
printed names but different meanings. The explicit constant table now preserves
all three original types and values, including sums and Piecewise branches.
This corrects silent semantic differences without changing the symbolic type
contract or resolving arbitrary names. The complete argument/consumer/original
regression passes 176 cases in 3.88 seconds with four retained source warnings.
Strict typing covers both complete Python files; Black, Ruff, scope and whitespace
checks pass. This pure format correction emits zero primitives and owns no work
bits. Complete-parent grammar and relational boundaries remain open.

## Complex projection constructor dependency — 2026-11-30

Unchanged-source intake identifies seven successful Expr-valued constructors
that the bounded native decoder rejected. The existing explicit dispatch now
admits re, im, conjugate, arg, polar_lift, periodic_argument and principal_branch.
Symbolic expressions retain source bytes, exact classes and values, including
mixed Piecewise branches. Direct numeric wire values also match the unchanged
source. The existing expression length, integer and exponent bounds apply
before construction. No Boolean root contract is widened.

The complete argument file, direct component/trigonometric consumers and five
unchanged source cases pass together, 207 cases with eight retained source
protobuf warnings. Strict typing passes both complete changed Python files.
Black, Ruff, Compiler scope and whitespace checks pass. Architecture, IR and
protected API checks from the same batch are reused. This format dependency
emits zero primitives and owns zero workspace. Existing complex measured
Piecewise consumer evidence remains applicable. Further expression constructors
and standalone relations keep the complete Q-0864 parent open.

## Elliptic integral constructor dependency — 2026-12-01

The existing bounded expression dispatcher now admits elliptic_k, elliptic_f,
elliptic_e and elliptic_pi, including both complete and incomplete signatures.
Seven symbolic/Piecewise expressions and six concrete wire inputs compare
against the unchanged locked source. Native component-library count transport
retains source bytes, exact expression types and numeric values. These format
operations emit no quantum primitives and own no work registers.

Complete argument/component files and original args_test.py pass 224 cases with
100 existing protobuf warnings and no skips. Both changed Python files pass
strict typing, Black and Ruff. The bounded AST and existing input budgets remain
authoritative. Q-0864 remains open for other source constructors and standalone
relational roots. The first consumer run exposed a missing source notebook marker;
final execution registers that marker before collection and preserves strictness.

## Orthogonal polynomial constructor dependency — 2026-12-01

All ten standard Jacobi, Gegenbauer, Chebyshev T/U, Legendre/associated Legendre,
Hermite/probabilist Hermite and Laguerre/associated Laguerre constructors now use
the existing bounded dispatcher. Symbolic degrees retain their original expression
classes. Concrete degrees produce the original exact polynomials and source
bytes, including component-library count transport. An associated Legendre
numeric case retains its radical. Piecewise transport uses the existing predicate
owner. Degree limits are checked before eager polynomial expansion, using the
existing integer budget; ten oversized-degree cases explicitly fail.

Complete argument/component and unchanged original argument tests pass 255 cases
without skips, with 100 existing protobuf warnings. Both complete changed Python
files pass strict typing. This format work emits zero primitives and allocates
no work. Existing execution evidence for decoded Piecewise dimensions remains
applicable. Q-0864 stays open for remaining constructors and root relations.

## Fresnel and spherical Bessel dependency closure — 2026-12-01

The existing bounded AST dispatcher now admits fresnels, fresnelc, jn and yn.
Four symbolic constructors preserve unchanged-source expression types and wire
bytes. Four numerical inputs retain exact source values and component-library
count-map bytes. The complete argument, component and register files, direct
trigonometric consumer and five unchanged args_test.py cases pass together,
317cases without skips. Locked Qualtran0.7.0 and real Kickmix0.1 Simulator are
asserted before collection. Earlier collection attempts exposed marker override
and missing native extension search paths; the final receipt uses all original
markers plus the notebook marker and the existing extension directory.

Strict mypy passes both complete changed files. Black/Ruff, Compiler scope,
architecture, IR/API and diff checks pass. No upstream source is modified.
No quantum primitives or workspace are emitted by these format constructors;
existing measured Piecewise complex-state/work receipts remain applicable.
Q0864 remains open for its broader constructor and relational-root boundaries.

## Distribution constructor dependency — 2026-12-01

Heaviside, DiracDelta and SingularityFunction now use the existing bounded Expr
constructor dispatcher. The complete argument file compares symbolic nodes,
derivative orders, alternate zero values and mixed Piecewise expressions with
the unchanged source. Seven numeric inputs preserve exact source result types
and values, including zero-valued distribution evaluations. Actual component
count-map serialization remains byte-identical. No foreign parser or numerical
kernel enters Compiler. Existing expression/integer/exponent bounds remain.

Complete argument/component/register files, the direct trigonometric consumer
and five unchanged source argument tests pass330cases without skips in2.14s.
Locked Qualtran0.7.0 and Kickmix0.1 Simulator are verified before collection.
Strict mypy passes both modified files. Black/Ruff, Compiler scope,
architecture, IR/API and diff checks pass. This format implementation emits
zero quantum primitives and owns no work registers. Prior measured Piecewise
complex-branch and cleanup evidence is reused. Frozen sources are unchanged.
Q0864 remains open for complete grammar and relational-root disposition.

## Complete component/register dependency boundary — 2026-12-01

The complete component-library and register wire tests now use the existing
shared optional-reference boundary for NumPy and SymPy. Optional collection
explicitly skips if either is missing. Mandatory reference execution preserves
the actual missing-module error. Eight fresh subprocess probes cover both
libraries, both complete files and both execution modes. No successful test
execution is replaced with a skip in the mandatory run.

The complete argument/component/register files, direct trigonometric consumer
and unchanged original argument tests pass 330 cases without skips in 2.16s.
Strict typing covers all three modified test files. Black/Ruff, Compiler scope,
architecture, IR/API and whitespace checks pass. The global dependency scan
reduces 510 findings to 508 and still fails. An initial version assertion used
a nonexistent qualtran.__version__; the final run verifies installed distribution
metadata 0.7.0 and the real Kickmix 0.1 Simulator before collection. Source blobs
remain checked by the existing complete suites. Existing gate/complex-state/work
and model receipts are reused. Q0864/Q0866 remain open for their separate full
source boundaries.

## Bound-variable expression dependency — 2026-12-01

Sum, Product, Integral and Derivative now retain bound-variable tuples through
the existing bounded AST dispatcher. Construction remains unevaluated, matching
the unchanged source expression, including multiple limits, derivative orders
and Piecewise nesting. Only these four constructors admit tuple arguments;
all tuple elements use the existing scalar evaluator. Calls, attributes and
subscripts hidden inside limits retain explicit refusal. No general Python
parser, callable discovery or symbolic evaluation operation is introduced.

Complete argument/component/register files, direct trigonometric consumer and
unchanged original argument tests pass 338 cases without skips in 2.16s.
After adding three nested-code refusal inputs, the complete argument file
passes 262 cases in 1.76s. Strict typing covers both changed Python files.
Black/Ruff, Compiler scope, architecture, IR/API and whitespace checks pass.
The formatter changed layout only. This format dependency emits zero quantum
primitives and allocates no work registers. Existing measured Piecewise
amplitude/cleanup and separate resource receipts are reused. Q0864 remains
open for remaining source grammar and standalone relational-root disposition.

## Hypergeometric constructor dependency — 2026-12-01

A fresh unchanged-source intake successfully roundtrips hyper, meijerg and
appellf1, including empty parameter tuples. The native bounded dispatcher now
preserves these constructors. A recursive, precisely typed argument walker
shares existing bound-variable tuple handling with the nested parameter groups
of meijerg. Scalar leaves still use the same expression evaluator. No attribute,
subscript, unknown callable or general Python evaluation is admitted inside
parameter groups. This replaces the previous single-level tuple comprehension.

Complete argument/component/register files, direct trigonometric consumer and
unchanged original argument tests pass 344 cases without skips in 2.21s. Cases
compare exact source expression types and bytes, symbolic and empty groups,
nested Meijer parameters and Piecewise composition. Nested-code refusals are
retained. Locked distribution metadata and the real Kickmix Simulator are
checked before collection. Strict typing of both complete modified Python
files, Black/Ruff, Compiler scope, architecture, IR/API and whitespace pass.
The format dependency emits zero primitives and allocates no work registers;
measured Piecewise execution and separate source resource receipts are reused.
Q0864 remains open for its remaining grammar and root-relation disposition.

## Limit, substitution and binding constructor dependency — 2026-12-01

The unchanged argument source also successfully preserves Limit, Subs, Order
and Lambda. These now use the same owned argument evaluator. Limit admits only
three positional expressions and the original printed dir keyword with a
literal +, - or +- value. Unknown keywords, executable direction expressions,
attributes inside substitutions and calls inside Lambda bodies remain refused.
Subs and multivariate Lambda share existing recursive tuple handling; O retains
the printed Order constructor. No expression is explicitly evaluated or called.

Complete argument/component/register files, direct trigonometric consumer and
unchanged original argument tests pass 354 cases without skips in 2.17s. After
five nested-code/keyword refusal inputs, the complete argument file passes 278
cases in 1.77s. Both modified Python files pass strict typing, Black/Ruff,
Compiler scope, architecture, IR/API and whitespace checks. Source distribution
metadata and the real Kickmix Simulator are checked before the joint run.
No quantum primitives or work registers are emitted by this format dependency.
Existing measured complex-state/work and separate analytical model evidence is
reused. Q0864 remains open for remaining grammar and root-relation disposition.

## Complete remaining wire dependency boundary — 2026-12-01

The complete control-specification, structured-symbolic, register-type and
elliptic-point tests now share the existing optional/mandatory dependency
boundary. Ten fresh subprocess probes cover the five module/dependency pairs
in both modes. Required reference execution raises the original missing-module
error. Optional collection explicitly skips those unavailable reference files.

The expanded batch exposed an obsolete QROM injection site in the register-type
consumer test. Type factories are now owned by qrom_declaration, so the existing
roundtrip replacements target that actual owner. The signature and packed
binding equivalence assertions are preserved, restoring real execution of the
replacement path after the earlier module split.

All eight complete native wire files and seven unchanged original serialization
test files pass 419 cases without skips in 3.30s. The initial run had one failure
and 349 passes at the obsolete injection site. Strict typing of all five changed
Python files, Black/Ruff, Compiler scope, architecture, IR/API and whitespace pass.
The global dependency scan decreases 508 findings to 507 and still fails.
Locked Qualtran metadata and the real Kickmix Simulator are checked before the
joint run. Existing source-byte/blob, complex-state, gate-stream, feedback and
work-zero assertions remain in the full files. Format dependencies emit zero
primitives and own no work; independent analytical models remain separate.
No incomplete serialization parent is accepted from dependency repairs alone.

## Lambert and logarithmic special-function dependency — 2026-12-01

The existing bounded constructor dispatcher now preserves LambertW, polylog,
lerchphi, Li and li. Fresh unchanged-source probes confirm all five constructor
families, including Lambert branch selection. Complete symbolic fixtures retain
exact types and source wire bytes, with Piecewise nesting; six numeric wire
inputs retain source values and component-library count-map transport. No new
parser or execution owner is introduced. Existing syntax and numeric budgets
remain in force.

All eight complete native wire files and seven unchanged original serialization
test files pass 432 cases without skips in 3.58s. Locked distribution metadata
and the real Kickmix Simulator are asserted before collection. Strict typing of
both modified Python files, Black/Ruff, Compiler scope, architecture, IR/API and
whitespace checks pass. These format constructors emit zero primitives and own
no work registers. Existing measured complex-state/work and separate analytical
resource receipts are reused. Q0864 remains open for remaining grammar and
standalone relational-root disposition. No upstream source is modified.

## Complete component execution dependency consumers — 2026-12-01

The complete Chebyshev block-encoding, Bell tensor workflow and controlled
bookkeeping verification files now use the shared optional/mandatory reference
import boundary. Eight real subprocess probes cover the four module/dependency
pairs in both modes. The bookkeeping file declares its existing Cirq dependency
at the same boundary as NumPy, preserving original LineQubit operand checks.
Its missing return annotation is repaired without changing assertions.

All three complete files pass 190 cases without skips in 4.11s, including their
source call, complex operator/history and work ownership assertions. Eight real
missing-dependency probes pass in 4.89s. Strict typing of all four modified
Python files, Black/Ruff, Compiler scope, architecture, IR/API and whitespace
checks pass. The initial strict intake exposed one missing test return type.
Locked Qualtran metadata and the real Kickmix Simulator are asserted before
collection. Global dependency findings decrease 500 to 496 and still fail.
This dependency delivery changes no emitted quantum primitives or independent
model formulas. Existing complete source acceptance remains authoritative;
incomplete parents are not accepted from these verification repairs.

## Incomplete beta constructor closure — 2026-12-01

An unchanged-source probe reproduces successful betainc and
betainc_regularized wire decoding while the native decoder rejects the Call.
Both constructors now use the existing bounded symbolic-function dispatcher.
The full argument fixtures cover symbolic parameters, Piecewise nesting and
exact source bytes. Numeric examples cover zero and nonzero lower integration
limits, matching expression types, numerical complex evaluations and deterministic
component-library reserialization.

Eight complete native consumer files and seven unchanged original serialization
test files pass 446 cases in 21.70s, with 43 original collection/call-graph and
syntax warnings retained. Strict typing covers both changed Python files.
Black/Ruff, Compiler scope, architecture, IR/API and whitespace checks pass.
The first regression command named a nonexistent library fixture and collected
nothing; the corrected command uses the actual complete library call-graph file.
These constructors emit zero quantum primitives and own no analytical gate model.
Existing execution and resource receipts are reused. Q0864 remains open for
broader source grammar and standalone relational-root disposition.

## Polar, spherical harmonic and Mathieu constructor closure — 2026-12-01

Fresh unchanged-source probes identify seven supported constructors rejected by
the native decoder: exp_polar, Ynm, Znm, mathieuc, mathieus, mathieucprime and
mathieusprime. They now share the existing explicit symbolic-function dispatcher.
Symbolic argument fixtures retain original bytes, expression classes and nested
Piecewise behavior. Numeric fixtures verify complex evaluation and deterministic
component-library transport, including concrete spherical indices and the
Mathieu zero-parameter limit.

Eight complete native consumer files and seven unchanged original serialization
test files pass 461 cases in 14.54s, retaining 41 original collection/call-graph
warnings. Strict typing covers both changed Python files. Black/Ruff, Compiler
scope, architecture, IR/API and whitespace checks pass. No source file is edited.
This format dependency emits zero primitive gates and owns no analytical gate
model; existing execution, measurement and workspace evidence is reused. Q0864
remains open for the complete source grammar and relational-root disposition.

## Number-theoretic and integer-sequence argument closure — 2026-12-01

A fresh unchanged-source constructor survey identifies supported frac, marcumq,
stieltjes, riemann_xi, mobius, totient, reduced_totient, divisor_sigma, primeomega,
primenu, primepi, partition, tribonacci, genocchi, andre and carmichael values
that native text decoding previously refused. The existing explicit dispatcher
now retains these constructors. Symbolic parameters, second-argument sequence
polynomials and Piecewise values retain source bytes and exact expression types.
Numeric fixtures retain source values and complex evaluation; special-function
values also roundtrip through deterministic component-library count fields.

The existing eager-evaluation budget covers the added integer sequence and
number-theory constructors plus stieltjes, with both signs of excessive integer
arguments checked before construction. This preserves bounded native decoding
while retaining original values inside its admitted budget. No arbitrary callable
lookup or reference edit is introduced.

Eight complete native consumers and seven unchanged original serialization files
pass 515 cases in 14.80s, with 41 original warnings retained. Strict typing covers
both changed Python files. Black/Ruff, Compiler scope, architecture, IR/API and
whitespace checks pass. These wire functions emit zero quantum primitives and
own no analytical gate model. Existing full complex, measured-history and
workspace certificates remain authoritative. Q0864 remains open for further
source grammar and relational-root disposition.

## Public scalar-function inventory and remaining grammar — 2026-12-01

A concentrated survey of the installed locked reference's public symbolic
function constructors identifies nine genuinely missing source-encoded forms:
legendre_symbol, jacobi_symbol, kronecker_symbol, Rem, erf2, erf2inv, LeviCivita,
hn1 and hn2. They now reuse the explicit bounded symbolic dispatcher. Symbolic
values and a mixed Piecewise value retain exact source bytes and expression
classes. Eleven numerical wire inputs retain values, classes, complex evaluation
and deterministic component-library count transport.

The same survey distinguishes canonical aliases from missing implementation.
Scalar transpose(x) becomes x, adjoint(x) becomes conjugate(x), digamma/trigamma
become polygamma and multigamma(x,2) becomes a gamma product. Numeric motzkin(5)
becomes Integer(9); its symbolic domain fails in the source. Symbolic-index
Chebyshev-root construction also fails in the unchanged source. These observations
are not additional native factories or exemptions. General undefined functions,
standalone Boolean roots and constructor syntax remain separate open grammar
boundaries. The public-function inventory does not prove arbitrary parse_expr
compatibility.

All eight complete native consumers and seven unchanged original serialization
files pass 536 cases without skips in 14.91s, retaining 41 original warnings.
The complete argument file independently passes 388 cases in 2.05s. Strict two
files, Black/Ruff, Compiler scope, architecture, IR/API and whitespace pass.
Source files remain unchanged. The wire layer emits zero quantum primitives and
owns no analytical gate model or work registers. Existing executable Piecewise,
measurement-history and cleanup evidence is reused. Q0864 remains open for the
explicit remaining grammar obligations rather than being inferred complete from
this constructor inventory.


## Exact algebraic-root argument transport — 2026-12-01

A fresh unchanged-source probe identifies CRootOf as a source-encoded exact algebraic value refused by the native text decoder. The existing bounded AST dispatcher now constructs that explicit SymPy node from a univariate rational polynomial and concrete integer root index. Cubic and quintic real/complex roots, negative indices, arithmetic and Piecewise retain exact source node types and canonical bytes. Numerical complex values and deterministic component-library count transport match the unchanged source.

The decoder checks the polynomial variable, rational domain, index range and a degree-64 construction budget before root isolation. That native budget is an explicit remaining source-compatibility limit, selected to bound algebraic isolation work. Higher degrees remain refused and Q0864 stays open. Standalone Boolean roots, undefined functions and general constructor grammar retain their separate obligations. Proposal135 remains pending. The initial focused run exposed leaked source PolynomialError and IndexError for invalid roots. Explicit validation and the shared polynomial exception translation now retain SerializationError at the native boundary.

The complete argument file passes 402 cases. Eight complete native wire consumers and seven unchanged original serialization test files pass 532 cases with 105 existing descriptor, collection and source warnings. Strict typing covers both changed Python files. Black/Ruff, Compiler scope, architecture, IR/API and whitespace pass. Frozen source identity fixtures remain mandatory. Receipts are g2-algebraic-root-arguments-20261201.log, g2-algebraic-root-full-20261201.log and g2-algebraic-root-quality-20261201.json. This format dependency emits zero quantum primitives, owns no work registers and introduces no resource estimate. Existing full complex execution, measured-history and cleanup evidence is reused.


## Algebraic root sums and shared polynomial validation — 2026-12-01

Unchanged-source RootSum cubic/exponential and quintic/sine values successfully encode and decode while the native parser previously refused them. The dispatcher now retains RootSum through the existing Lambda parser. CRootOf and RootSum share one rational univariate polynomial validator and the recorded degree64 budget. Original exact node type, canonical bytes, complex evaluation and component count transport agree. Invalid Lambda, multivariate polynomials and excessive degree retain explicit refusals. The first numerical fixture reused a substitution variable as the bound Lambda variable, triggering a SymPy substitution error. The final fixture uses an independent bound variable and preserves both original and native values.

The complete argument file passes409cases, and eight complete native consumers plus seven unchanged original serialization files pass539cases with105existing warnings. Strict2, Black/Ruff, Compiler scope, architecture, IR/API and whitespace pass. Receipts are g2-root-sum-arguments-20261201.log, g2-root-sum-full-20261201.log and g2-root-sum-quality-20261201.json. Reference files remain unchanged. No primitive gates, work or analytical resources are introduced. Broader grammar, standalone Boolean roots pending135 and the explicit algebraic degree budget keep Q0864 open.

## Tuple-valued Bell and Kronecker constructor arguments, 2026-12-01

A fresh unchanged-source probe confirms that bounded KroneckerDelta intervals and partial Bell-polynomial symbol tuples serialize and restore successfully. The native scalar-function path previously rejected their tuple arguments. The existing bounded dispatcher now constructs a SymPy Tuple only for these two already admitted constructors. Each tuple member uses the existing scalar expression evaluator. Root tuples, nested tuples, attributes, subscripts and arbitrary calls retain their refusals.

Six source/native cases preserve exact canonical bytes, expression types and values, including arithmetic and Piecewise composition. Concrete substitutions retain the original values. Five negative cases retain SerializationError. Eight complete native consumers and seven unchanged original serialization files pass561cases with100existing warnings. Strict two-file typing, Black/Ruff, Compiler scope, architecture, IR/API and whitespace pass. Receipts are g2-tuple-full-20261201.log and g2-tuple-quality-20261201.log. The initial negative fixture incorrectly called a protobuf message instance and was corrected before acceptance. No quantum primitive, work register or analytical estimate is introduced. Existing execution/feedback/cleanup evidence is reused. General constructor grammar, undefined functions, algebraic budgets and pending135 remain separate open obligations. Q0864 stays open.

## Accumulation-bound constructor transport, 2026-12-01

The unchanged source successfully restores AccumBounds as AccumulationBounds.
The bounded native scalar dispatcher now admits that explicit constructor.
Finite/rational/transcendental and infinite endpoints, arithmetic, sine and
Piecewise compositions preserve source-decoded classes, canonical wire bytes,
substitutions and deterministic component-library count transport. Invalid
endpoint order, nonreal endpoints, wrong arity and forbidden AST forms preserve
SerializationError. The complete argument file passes 435 cases. Eight complete
native consumers and seven unchanged source serialization files pass 576 cases
with 100 existing warnings. The initial strict run found missing type narrowing
in the new source-value fixture, which was corrected before acceptance.

The intake also distinguishes successful source text decoding from object
restoration. Original FourierSeries and FiniteFourierSeries values decode as
AppliedUndef expressions because those constructors are absent from the source
parser namespace. They do not recover the original series class or its methods.
Their nested SeqFormula syntax belongs to the still-open general undefined
function/constructor grammar. No native series constructor was substituted for
that actual source behavior. The first intake fixtures used an unsupported
nonreal-symbol bounds value and a nonexistent top-level FourierSeries export.
Corrected probes use valid values and inspect the actual restored node types.

The receipts are g2-accumulation-arguments-20261201.log,
g2-accumulation-full-20261201.log and g2-accumulation-quality-20261201.log.
This format change adds no quantum gate, resource formula or work register.
Existing executable complex-state, feedback and cleanup evidence is reused.
Q-0864 remains open for its complete grammar and pending Proposal 135.

## Integral-transform constructor dependency, 2026-12-01

The unchanged argument decoder constructs all twelve forward/inverse Laplace,
Fourier, sine, cosine, Mellin and Hankel expression families. The existing
bounded AST dispatcher now admits those named constructors through its existing
constructor-argument owner. No arbitrary function lookup or Python evaluation
is introduced. Fourteen original-wire cases preserve exact expression classes,
canonical bytes, nested arithmetic/Piecewise and component-library counts.
Six malformed or forbidden-syntax inputs retain SerializationError. An initial
negative test incorrectly assumed a two-argument LaplaceTransform must fail.
The source permits that lazy expression, so that assumption was removed.

The complete argument file passes 455 cases. Eight complete native serialization
consumers and seven unchanged source files pass 585 cases with 105 existing
warnings. Both changed Python files pass strict typing, Black/Ruff, Compiler
scope, architecture, IR/API and whitespace checks. Source args.py remains frozen
and its existing blob assertion passes. Receipts use g2-transforms-{regression,
full,strict,black,ruff,architecture,ir,api}-20261201.log. The initial source
constructor survey is g2-transform-constructor-intake-20261201.json.

These format operations emit zero quantum primitives, own no work registers
and introduce no analytical resource model. Existing executable Piecewise
complex-state, measurement-history and cleanup evidence remains in the complete
argument consumer. Q-0864 remains open for pending Proposal 135, undefined
functions, remaining constructor grammar and the explicit algebraic-root budget.
