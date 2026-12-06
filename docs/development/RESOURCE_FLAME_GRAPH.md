# Resource flame graph data

Drawer owns folded-stack formatting in `flame_graph.iter_flame_graph_data`.
Compiler retains graph construction, terminal identities and cost evaluation.
The formatter consumes the existing hashable node keys, ordered direct-call map
and full-subtree T-cost map. It introduces no graph representation or dependency.
This is a single_device_fast_path presentation workflow.

## Executable native workflow

```python
from flagquantum.compiler.resource_analysis.call_graph import modeled_call_graph
from flagquantum.compiler.resource_analysis.cost_query import GATE_COST, query_component_cost
from flagquantum.compiler.resource_analysis.resource_model import ComponentCost, CostCall, GateCost
from flagquantum.drawer.resources.flame_graph import iter_flame_graph_data

leaf = ComponentCost("And", 3, GateCost(and_bloq=1))
branch = ComponentCost("Branch", 3, calls=(CostCall(leaf, 2),))
root = ComponentCost("Root", 3, calls=(CostCall(branch, 3), CostCall(leaf, 5)))
costs = {}
query_component_cost(root, GATE_COST, cache=costs)
totals = {node: cost.total_t_count(ts_per_cswap=7) for node, cost in costs.items()}
visible = modeled_call_graph(root, max_depth=1)
rows = list(iter_flame_graph_data(
    root, visible.direct_calls, totals, title=lambda node: node.name,
))
assert rows == ["Root(T:44);Branch(T:8)\t8"] * 3 + ["Root(T:44);And(T:4)\t4"] * 5
assert sum(int(row.split("\t")[1]) for row in rows) == 44
```

For large exports, iterate directly and write each row to a caller-owned stream.
The generator retains the graph and current path independently of emitted row
count. Each row excludes a trailing newline. Callers own file creation and
newline policy. Existing `estimate_terminal_t_cost` supplies precision-sensitive
costs for resource-key graphs. The test uses native Fredkin, Rz with precision
1e-4 and T-adjoint keys to obtain 7, 25 and 1 per call, totaling 94.
The title callback supplies stable native names. `is_t_gate` explicitly identifies
T and T-adjoint terminal keys when their single-child frames should collapse.

## Locked source call chain

Reference version is Qualtran v0.7.0 at
`bcb17bb25360ed68ce3bc084645db3e929799389`. The immutable inventory verifies
these four source blobs before comparisons.

| Source | Git blob |
| --- | --- |
| drawing/flame_graph.py | 33e09396e60d1775d7da5d825a6bed040a5ab55e |
| drawing/flame_graph_test.py | b5dde880fc545b244cb3bd3f15fb648d5c50239d |
| resource_counting/_call_graph.py | 8c1a6debd8c8a2e06d3a082dc6b6cd6656e4f522 |
| resource_counting/t_counts_from_sigma.py | eb4578e362849eb3e7719944bb7c01b2dc9adbc4 |

| Source definition | Native ownership and current disposition |
| --- | --- |
| _pretty_arg | Native argument formatting matches source tuple length, ndarray shape, nested records, two-significant-digit floats and the 1e-8 near-zero threshold. |
| _pretty_name | Native dataclass constructor fields provide automatic compact labels. Component names and explicit custom strings retain precedence. Foreign custom gate spellings remain caller-supplied titles. |
| _t_counts_for_bloq | Compiler query_terminal_t_cost traverses existing resource declarations and caches full-subtree precision-sensitive terminal costs. Visibility cutoffs are independent. Exclusive T-bearing aggregate costs require explicit calls. |
| _keep_if_small | Native default keep recognizes binary ConjunctionCall, FixedTCall and ControlledZPowerCall. Existing keep=None and max_depth retain their source visibility semantics. |
| _is_leaf_node | A node with no positive-cost successors emits one row, including a zero-cost root. A single positive T/T-adjoint child collapses through is_t_gate. |
| _populate_flame_graph_data | iter_flame_graph_data preserves successor insertion order, positive-cost filtering, DFS path titles, tab-separated cost and repeated complete subtrees. Streaming replaces list multiplication. |
| get_flame_graph_data | iter_resource_flame_graph_data composes existing graph construction, Compiler full costs, native titles and T-terminal recognition for ordered multiple roots. Streaming and caller-owned files are explicit adaptations. |
| get_flame_graph_svg_data | render_flame_graph_svg streams rows to a temporary directory and invokes an explicit executable with --countname TCounts. Input closes before execution. Cleanup, timeout and diagnostic handling are native lifecycle adaptations. The resulting SVG controls run in Chromium. Packaged asset distribution is a separate integration boundary. |

Validation completes before the first yielded row. Native admission requires
concrete nonnegative Python integers for multiplicities and costs, with an entry
for every visible node. Existing topological validation detects cycles. Titles
containing semicolon, tab or line-break separators are rejected. These explicit
portable-format boundaries are native adaptations. Source helpers accept broader
Python values and can produce ambiguous frame text.

The formatter follows source behavior when full costs and visible edge weights
differ. The source's parent/child sum assertion is disabled. Both T-child collapse
and an ordinary child have direct mismatch comparisons. A parent labeled T14 can
therefore yield a child row weighted 7 when the supplied graphs disagree. Cost
map provenance and any such mismatch must remain visible in reports.

## Verification and resource accounting

The new test file covers CSwap widths 1, 2, 3 and 10 across four visible depths,
MultiAnd sizes 3, 4, 6 and 12 in both directions with full and retained leaves,
three state preparations containing precision-sensitive rotations, shared DAG
paths, native component and terminal-cost owners, trillion-repetition partial
consumption, invalid input and retry. Exact comparisons retain row order.
Reference graphs are translated to integer keys only in tests. Source metadata
fixtures exercise the supplied-graph helper without claiming a decomposition of
those fixture graphs.

All four original test functions retain their assertions. CSwap, MultiAnd and
uniform preparation run through source and native producers. The QFT data agrees
with actual source output, while the original QFT assertion fails for both
producers. The original file independently reports three passes and one xfail.
Its known expectation remains recorded by the source issue 1474. Reference
imports initially required Protobuf, restored as 5.29.5 in the isolated reference
environment. The initial MultiAnd fixture used an unsupported constructor keyword
and was corrected to call adjoint(). Missing type annotations and an incorrect
regression filename were corrected before final acceptance. Logs retain these
failures under g2-flame-data-.

The exact Fredkin execution regression checks all eight basis columns, complete
complex amplitudes with an entangled spectator, involution and ordinary
circuit.append(op). Existing measured MultiAnd/adjoint and clean-work regressions
continue through their owners. Folded-stack generation adds zero primitive gates,
work wires or measurement branches.

| Accounting layer | Verified values |
| --- | --- |
| Actual exact Fredkin primitives per bit | CX8, H2, T4, Tdg3, work0, measurement0 |
| Historical terminal T model per Fredkin | 7 |
| QEC model default T-equivalent per Fredkin | 4 |
| Native precision-sensitive mixture | Fredkin2 at 7, Rz3 at 25, T-adjoint5 at 1, total94 |
| Component display example | Full declared T44 with depth-one visible leaves |

The folded T costs are model estimates. Physical instruction scans and model
conventions retain separate accounting. Exact local run counts and timing are
recorded in the batch acceptance section below. Q-0739 and Q-0740 remain open for
the pending source facade, reflection, rendering and QFT expectation disposition.
The Q-0747 foreign graph and serialized-symbol boundaries retain their own work.

## Batch acceptance

Implementation `b7111c18` passes 69 focused cases in 1.80 seconds, 857 concentrated
cases in 28.79 seconds, 51 model/cost/Fredkin cases in 9.53 seconds and 86
independent kernel/CPU/TN integration cases in 35.67 seconds. These runs have
zero skips. Focused and concentrated runs expose 370 source deprecation warnings
and 378 total warnings respectively. Integration retains two existing warnings.
The original test file independently reports three passes and one xfail in
0.95 seconds with 38 source deprecation warnings. Running its QFT assertion with
xfail disabled confirms an actual T190 root against its historical T496
expectation. Native actual QFT data agrees line-for-line with source and retains
the same original assertion failure.

Strict typing of the two changed Python files, Black, Ruff, Compiler scope,
architecture, internal IR and protected API checks pass. The new owner covers
all 28 statements and 16 branches. The documented native example runs with
modeled T44. Evidence uses g2-flame-data-. The primary ledger records the accepted
slices as Q-0739.01 and Q-0740.01, while both parents retain their remaining scope.
Counts are 30 accepted parents, 1250 open, 388 active and 1189 capability records.


## Native convenience and SVG workflow

Compiler `terminal_t_cost.query_terminal_t_cost` uses the existing recursive
cost-query cache and resource callee rules. Terminal costs reuse the locked
precision-sensitive model. Explicit declaration rows replace component calls
and exclusive categories. Without a row, exclusive T, Toffoli, Fredkin, And and
rotation costs require child declarations. This prevents aggregate rotation
counts from losing their synthesis precision. Symbolic queries remain available,
while folded-data rendering admits concrete nonnegative Python integers.
Raw numeric multiplicities are validated before graph aggregation can coerce
booleans. Arithmetic and unsupported compound keys require explicit callee rows. Known
compound resource families now reuse the shared Compiler decomposition owner,
as recorded below.

```python
from flagquantum.compiler.resource_analysis.resource_generalization import (
    FixedTCall, PhaseCall, RotationCall,
)
from flagquantum.compiler.resource_analysis.resource_model import ComponentCost
from flagquantum.drawer.resources.flame_graph import (
    iter_resource_flame_graph_data, render_flame_graph_svg,
)

root = ComponentCost("THC lookup", 3)
fredkin = FixedTCall("fredkin")
rz = RotationCall("rz", 0.17, precision=1e-4)
tdg = PhaseCall("t", adjoint=True)
calls = {root: {fredkin: 2, rz: 3, tdg: 5}}
rows = list(iter_resource_flame_graph_data(root, declared_calls=calls, max_depth=0))
assert rows == ["THC lookup(T:94)\t94"]

# Supply an installed FlameGraph script that accepts the source CLI arguments.
# svg = render_flame_graph_svg(iter(rows), executable="/path/to/flamegraph.pl")
```

Component names supply default native titles. Other resource keys use compact
native constructor-field labels. A title callback controls application-specific
presentation. Default visible leaves match the source's
And, Toffoli, TwoBitCSwap and CZPow class policy through native resource keys.
The renderer returns SVG bytes and callers own persistent output paths.
The executable remains explicit. The frozen Perl asset, original metadata and
CDDL license are now package data. The native example resolves that asset and
passes it to the existing renderer.
UTF-8 input is streamed with source-compatible inter-row newlines. Temporary
files and directories are removed on success, subprocess failure, timeout and
input-generator failure. Error diagnostics retain the final 4000 stderr bytes.
The timeout bounds subprocess execution. Input generation remains caller-owned.

### Acceptance and retained boundaries

There are 45 new workflow cases and eight SVG/lifecycle cases. Four untouched
source examples, CSwap, MultiAnd, PrepareUniformSuperposition and QFTTextBook,
match ordered rows under both keep policies and four depth settings. Tests
translate source identities and declarations at the reference boundary. Full
T costs are computed by the native Compiler query. No source cost map is copied.
Shared DAGs, caller caches, multiple roots, wrapped counts, symbolic costs,
exclusive-cost rejection and cycles hidden by display cutoffs are covered.

The actual native CSwap SVG equals untouched source get_flame_graph_svg_data
output after sorting the children of the SVG frames group. The Perl renderer
uses hash iteration, so nonoverlapping frame element order varies across runs.
No geometry, color, title, count or JavaScript is normalized. The original
source module's asset lookup is redirected to the verified script only at the
test boundary. Script, license and metadata match frozen blobs
8c917ecf323e13c1ab3c1107c1963f33dec0123e,
2230598ebad9e470736e12119db740007c1a764b and
8c6696d1a9b9c36c929d0a01a00dfe46f4de1cbb respectively.
Installed package copies are byte-for-byte identical. The frozen source remains
unchanged.

Local acceptance reports 53 focused cases, 961 concentrated cases and 86
independent integration cases, with zero skips. Strict typing covers four changed
Python files. Black, Ruff, Compiler scope, architecture, internal IR and protected
API checks pass. The complete Drawer flame owner covers 73 statements and 24
branches at 100 percent. Together with the existing terminal-cost owner,
coverage is 98 percent over 125 statements and 54 branches. Two uncovered
statements belong to existing terminal error paths. A native 94-T SVG example
executes successfully. Evidence uses the g2-flame-composed- and
g2-flame-workflow- prefixes in the external reference environment.

The browser evidence is recorded under Whole-file disposition below. XML
comparison includes the original script bodies. Foreign name reflection,
historical QFT T190 versus T496 assertions and general
foreign/serialized-symbol admission remain explicit gaps. Actual Fredkin emission
remains CX8/H2/T4/Tdg3, zero work and zero measurements. Terminal-model Fredkin7T
and QEC default Fredkin4T remain separately reported. The native mixture model
is 2*7 + 3*25 + 5 = 94T. Drawing adds zero gates, work qubits or measurements.
Existing complex-amplitude, measurement-branch, work-zero and circuit.append
regressions pass. The historical full-default 600-second timeout stays open.


## Compound-resource integration contract

Compiler resource_decomposition now owns the existing typed QEC recipes. QEC category evaluation keeps its existing terminal
boundary, override priority and diagnostics. Full terminal-T costing and Drawer
visibility consume the same compound callees with their own terminal boundary. The explicit-only resource generalization and selected-call owners
retain their established declaration semantics.

The supported automatic compound families are register swaps, approximate
swaps, merged and register-controlled Fredkins, multi-control conjunctions,
controlled Z powers/rotations, predicate controls, partitions and repeated calls.
Their keys, parameters, control polarities and adjoint flags remain unchanged.
These are model declarations with no qubit allocation or execution. Existing
primitive/work/measurement owners retain physical ownership. Explicit rows
replace automatic recipes, including an explicit empty row. Unsupported
compound calls must raise through the existing decomposition admission path.
Full costs are independent of displayed keep/depth cutoffs. Tests compare native roots directly with source roots, without copying source
declaration rows or costs into the native producer. Native display names remain an explicit
presentation adaptation.


### Automatic compound acceptance

Implementation ef820936 extracts the existing QEC callee recipes into
Compiler resource_decomposition.decomposed_resource_callees. QEC category
costing consumes that owner directly, and terminal_t_cost selects its own
terminal boundary before invoking the same recipes. Drawer uses that terminal
traversal for visibility as well as full costs. The former private
_qec_callees implementation is removed and its test consumer is migrated.
Explicit-only selected-call/generalization traversals retain their behavior.

```python
from flagquantum.compiler.resource_analysis.resource_generalization import (
    ConjunctionCall, ControlledSwapCall, ControlledZPowerCall,
)
from flagquantum.compiler.resource_analysis.terminal_t_cost import query_terminal_t_cost
from flagquantum.drawer.resources.flame_graph import iter_resource_flame_graph_data

roots = (
    ControlledSwapCall(10),
    ControlledZPowerCall(0.125, precision=1e-4),
    ConjunctionCall((0, 1, 0, 1)),
)
assert [query_terminal_t_cost(root) for root in roots] == [70, 29, 12]
rows = list(iter_resource_flame_graph_data(*roots, max_depth=0))
assert [int(row.split("\t")[1]) for row in rows] == [70, 29, 12]
```

The previous commit 7f8eda94 returned zero for these three undeclared compound
roots. A retained negative-baseline diagnostic executes that exact previous
module and proves zero versus native/source 70, 29 and 12. This corrects an
integration omission in the native precision query. The locked source remains
unchanged. Controlled Z precision1e-8 produces 44T for exponent0.125, while
precision1e-4 produces 29T. Controlled Rz angle0.3 and precision1e-4 gives 52T.
Exact register CSwap and approximate CSwap retain distinct 7n and 4n models.

Acceptance adds 148 cases, including 17 native/source root pairs under four
depth cutoffs and both default/full keep policies, for 136 ordered-row
comparisons. Native roots require no copied source callee rows or cost maps.
Tests cover exact/approximate and adjoint swaps, multi-And directions and
polarities, CZ powers, controlled Rz precision splitting, merged and controlled
register Fredkins, predicates, partitions, symbolic expressions, explicit
replacement/empty rows, cycle detection and unsupported compounds. Invalid
control values and widths preserve the shared recipe errors. Seven original
source blobs match the immutable inventory.

Final local checks pass 148 focused cases in 1.73 seconds with 484 source
deprecation warnings, 1151 concentrated cases in 40.16 seconds with 1084 warnings
and 86 independent integration cases in 36.86 seconds with two existing warnings.
All runs have zero skips. Strict typing covers six changed Python files. Black,
Ruff, Compiler scope, architecture, internal IR and API checks pass. The shared
recipe owner covers 68 statements and 46 branches at 100 percent. QEC costing
and Drawer flame owners also cover 100 percent. Combined coverage across those
three owners and terminal costs is 99 percent over 256 statements and 126
branches, retaining two existing terminal error paths as uncovered. Focused
test-only annotation/import errors were corrected before acceptance, with logs
retained under g2-flame-auto-.

Physical emission remains separately measured by existing Fredkin, merged
control, adjoint and measurement tests. A merged Fredkin emits 11T and one
measurement, matching the locked terminal model's 4+7+0. Both measured branches
retain complete complex amplitudes and clean work. The exact bitwise Fredkin
still emits CX8/H2/T4/Tdg3 with no work or measurements. QEC default Fredkin4T,
terminal Fredkin7T and approximate swap4n remain distinct estimates. This batch
changes graph/cost composition and adds zero physical gates/work/measurements.
The ordinary circuit.append path remains covered by existing regressions.

Foreign naming reflection, browser interaction,
the historical QFT expectation and general foreign/serialized-symbol admission
remain open. Complete CDDL asset distribution and package/license declarations
are tracked independently as Q-0939/Q-0940/Q-0941. Evidence uses g2-flame-auto-.


## Native concise label ownership

Drawer formats the existing resource dataclasses at the default title boundary.
ComponentCost keeps its declared name. Other native keys retain their native
class name and append constructor-field arguments in declaration order. Fields
with init=False are excluded. Explicit custom string methods retain precedence.
Tuples display their length, arrays their shape, nested resource keys recurse,
and floating arguments use two significant digits with the source near-zero
threshold of 1e-8. Symbolic arguments retain their expression text.

This is presentation data with no register allocation, bit ordering, quantum
outputs or work-wire ownership. Compiler resource identities remain the graph
keys. Compact labels can collide, as in the source tuple-length convention.
They never replace graph identity. Explicit title callbacks retain ownership of
application labels. Native class names and constructor fields intentionally
follow FlagQuantum records, so foreign custom gate spellings require a title
callback. Foreign objects are outside the native convenience entry boundary.


### Concise label acceptance

The default native workflow requires no title callback.

```python
from flagquantum.compiler.resource_analysis.resource_generalization import ControlledSwapCall
from flagquantum.drawer.resources.flame_graph import iter_resource_flame_graph_data

rows = list(iter_resource_flame_graph_data(ControlledSwapCall(3)))
assert rows == [
    "ControlledSwapCall[3][False][False](T:21);FixedTCall[fredkin](T:7)\t7"
] * 3
```

There are 61 new cases. Twenty-six argument cases call the unmodified source
_pretty_arg, including both nextafter neighbors of the near-zero threshold,
NaN, infinities, ndarray shapes and symbolic expressions. Thirteen display-only
metadata fixtures call source _pretty_name with native field names. These
fixtures exercise naming reflection and declare no gate decomposition. Sixteen
actual CSwap root/depth pairs compare complete ordered rows after explicit
source/native name substitution at the test boundary. Native costs and rows are
computed independently. Custom strings, component names, nested wrappers,
excluded generated arithmetic fields, label collisions and frame-separator
rejection are covered. Both source naming modules retain their frozen Git blobs.

The accepted run passes 106 focused cases in 1.89 seconds, 1212 concentrated
cases in 32.38 seconds and 86 independent notebook/CPU/TN integration cases in
11.22 seconds. There are zero skips. Focused and concentrated runs expose 248
and 1112 warnings respectively, predominantly source deprecations. Integration
retains two existing warnings. Strict typing of three files, Black, Ruff, team
scope, architecture, IR and protected API checks pass. The Drawer owner covers
all 93 statements and 38 branches. Combined resource owners retain 99 percent
coverage with two existing terminal-cost error paths uncovered.

The retained baseline executes the exact previous Drawer module and confirms
verbose repr versus automatic compact output, with the same model cost21.
The naming example and existing documented resource examples execute locally.
Initial test metadata fixtures needed a concrete source signature and keyword
fields because Bloq.adjoint is inherited. Ruff also caught a missing strict zip
argument. Each failure log is retained under g2-flame-label-.

This display layer adds zero primitive gates, work wires or measurements.
Existing exact Fredkin execution and measured merged-Fredkin branch regressions
remain in the concentrated suite. Their measured primitive counts and terminal
or QEC estimates remain separate in the preceding accounting sections.
The native class/constructor naming adaptation is explicit.

## Whole-file disposition

Q-0739 covers all eight source definitions in the map above. The existing
ordered rows, full-subtree model, visible DFS, explicit rendering and native
title adapters are used directly. Program callers supply declarations or
already evaluated counts for resource identities outside the automatic recipe
set. Foreign object conversion and serialized symbol reflection remain outside
that interface. Callers may select the packaged CDDL renderer through the
native example, or provide an external executable explicitly.

`test_drawer_flame_graph_browser.py` renders two native DFS stacks with weights
7 and 3 through the unchanged frozen executable. Chrome 157 loaded the SVG
and ran its click handlers. Zoom hid the sibling and expanded the selected
frame. Reset restored geometry. Regex search highlighted 70.0 percent of
samples. Clicking search again restored the fill and hid the match total.
The test supplies the prompt text and dispatches clicks without editing the
renderer JavaScript. The browser case and 332 concentrated cases passed.

Q-0740 still tracks the original QFT expectation. The three other original
functions pass with both producers. Native and unchanged source produce the
same ordered rows for `QFTTextBook(5)`, totaling T190 at the root, and the
unchanged T496 assertion fails with either producer. No analytic model or
historical source assertion is altered by the drawing acceptance.


## Complete original test-file disposition — 2026-11-28

The full frozen `flame_graph_test.py` was reread. All four test functions
retain their original assertions. CSwap's ten repeated seven-T rows,
MultiAnd's eleven repeated four-T rows and uniform preparation's seven
ordered rows are exercised against both unchanged source and native producers.
The source's explicitly skipped floating-angle string comparison remains
limited to the same Rz rows; no numerical resource tolerance is added.

The fourth function is already marked xfail upstream for issue 1474. Both
producers return exactly the same QFTTextBook(5) rows, with root T190. Calling
the original assertion directly bypasses pytest's xfail handling and raises
AssertionError for both producers against its historical T496 rows. This
reproduction remains in `test_qft_data_matches_actual_source_with_original_failure_retained`.
The source test and model are not rewritten to make the expectation pass.

Under the explicitly approved faithful-migration rule, Q-0740 now accepts
this complete original-test responsibility. The T496 historical expectation
remains a source-test defect, with its input, actual rows and upstream issue
recorded. It is not a claim of resource-model correctness, a new physical
implementation or a performance equivalence. Q-0739's earlier complete
implementation/rendering/browser acceptance remains separate and unchanged.

Fresh validation reports 69 native/source cases with 370 existing original
protocol warnings. The original complete test file independently reports
three passes and one xfail. Its four frozen source/dependency blobs remain
unchanged. Current Integration scope, English, local links and whitespace
checks pass; unchanged Python owners retain prior strict and architecture
evidence. Folded-stack generation emits no quantum primitives, measurements
or work wires. Its T values are modeled graph weights, not measured gates.
Receipts use `g2-flame-source-test-closure-*20261128`.

The independent Cirq 1.6 lane also passes all 69 cases with the same 370
source protocol warnings. No SDK gate conversion, Compiler model or renderer
implementation is changed by this test-source disposition.
