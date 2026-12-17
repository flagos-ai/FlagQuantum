# Circuit and hybrid-model drawing

The drawer owns presentation, source export and optional image rendering. It
never executes a model, compiles quantum gates, chooses devices or submits jobs.
Circuit semantics come from Core IR and its operator schema. Existing legacy
operation-history adaptation stays in `circuits/ir_adapter.py` for text/Matplotlib.

Typed component graphs can also be inspected as generation-delimited text.
This view lists every incoming and outgoing register connection and retains
instance labels returned by selective expansion.

```python
from examples.algorithms.register_graphs import parallel_program
from flagquantum.drawer.components.component_debug_text import format_component_debug_text

print(format_component_debug_text(parallel_program()))
```

## Existing workflows

```python
import flagquantum as fq

circuit = fq.Circuit(2).h(0).cx(0, 1)
print(circuit.draw())
fig, ax = circuit.draw(format="mpl")  # pip install "flagquantum[viz]"
fig.savefig("circuit.pdf", bbox_inches="tight")
```

## LaTeX source and Notebook display

```python
figure = circuit.draw(format="latex")
source = figure.source                    # no external tools needed
figure.save_source("circuit.tex")
figure.export_bundle("overleaf-circuit")  # runtime and component licenses included
figure                                   # final Notebook expression displays image
```

`str(figure)` is the source. `standalone=False` returns an embeddable source
fragment; rendering and bundle export wrap it in a standalone document.
`display=True` explicitly invokes IPython display and returns the same object.
In a Python script use `figure.display()` for an IPython display call.

```python
figure.save("circuit.pdf")
figure.save("circuit.svg")
figure.save("circuit.png")
pdf_bytes = figure.render("pdf")
```

| Capability | Dependencies | Support boundary |
| --- | --- | --- |
| Text circuit | Default FlagQuantum install | Existing Circuit/IR/qdev adaptation |
| Matplotlib circuit | `flagquantum[viz]` | Existing figure/axes result |
| LaTeX source / portable project | Default FlagQuantum install | Native Circuit/IR/serialized IR, scalar and symbolic unitary gates |
| PDF compilation | Tectonic or TeX Live on PATH | Temporary isolated build, shell escape disabled |
| SVG display/export | PDF compiler + Poppler `pdftocairo` | Preferred Notebook MIME when available |
| PNG display/export | PDF compiler + Poppler `pdftoppm` or `pdftocairo` | Notebook MIME when SVG converter is absent |
| Explicit hybrid view | Same source/render dependencies | Encoder -> circuit -> head, optional training paths |

Install a compiler and Poppler using the platform's package manager (for example,
`brew install tectonic poppler` on macOS). A preinstalled TeX Live engine
`pdflatex`, `xelatex` or `lualatex` also works. The kernel process must see tools
on PATH; installing them on a different Jupyter frontend machine is insufficient.
`engine="/path/to/tectonic"` selects a compiler explicitly; `timeout=120.0`
bounds each external command. First-use Tectonic resource downloads are owned by
Tectonic. FlagQuantum does not download or install executables.

The `LatexFigure` MIME protocol does not require importing IPython at source
export time. Only explicit `.display()` / `display=True` imports IPython.
The `viz` extra includes IPython for explicit display; an existing Notebook
kernel already provides it. LaTeX source and bundle export need no extra.
Compiled PDF and converted images are cached on that immutable figure instance;
there is no global persistent cache. A new figure captures changed model
parameters. Missing tools and failed compilation raise actionable errors and
never substitute another renderer or circuit. Bundle export refuses to overwrite
existing files with different contents.

## Inspect a controlled SELECT at three levels

```python
from flagquantum.algorithms.chemistry.sparse.controlled_select import ControlledSelect
from flagquantum.dynamic import DynamicCircuit

circuit = DynamicCircuit(12)
op = ControlledSelect(
    control=0, sign=1, p=(2,), q=(3,), spin=4, target=(5, 6, 7, 8),
    workspace=(9, 10, 11), classical_bits=(0, 1),
)
circuit.append(op)
for level in ("component", "register", "primitive"):
    figure = circuit.draw(format="latex", level=level, gates_per_panel=38)
    figure.save_source(f"select-{level}.tex")
```

The component view shows the six logical ports. The register view expands
each call into Majorana Y, S, Z and Majorana X. The sign qubit receives Z
even when the control is zero. The primitive view draws the stored 148
instructions, including all six feedback links. Only that view wraps by
instruction count. Drawing does not execute the circuit or repeat lowering.

This operation models Lee et al., arXiv:2011.03494, Fig. 13. Use equal
positive orbital widths n, a shared low spin bit, 2^(n+1) targets, n+2 clean
work qubits and n+1 disposable classical slots. The traversals reuse these
slots and leave the work qubits clean.

The first two views require complete recorded ControlledSelect calls.
Each invocation gets its own panel. Label a logical port with the first
qubit in its word using `inputs`. The source comments give half-open
instruction ranges in the full circuit. Composition remaps ports, and
CircuitIR JSON preserves the records. For mixed or unrecorded circuits,
use the default view. Explicit register geometry and output overrides are
separate from recorded views.

## Wrap long LaTeX circuits

```python
from flagquantum.dynamic import DynamicCircuit

circuit = DynamicCircuit(2)
for _ in range(4):
    circuit.h(0).measure(0, classical_bit=0)
    circuit.conditional("z", 1, classical_bit=0).reset(0)

figure = circuit.draw(format="latex", gates_per_panel=8)
figure.save_source("feedback.tex")  # two panels, read from top to bottom
```

Use a positive instruction count for `gates_per_panel`. Omit it to keep
the original single picture. Panel widths depend on gate and label sizes.
A measurement stays with its dependent feedback and the reset ending its
measured interval. Overlapping groups stay together and can exceed the
target. The circuit itself runs unchanged.

Paper drawings repeat input row labels and show outputs only at the end.
Their gate and feedback anchors use zero-based panel numbers and the original
circuit instruction indices. Ordinary unitary drawings keep observables and
readout on the last panel. Manual register layouts already specify absolute
coordinates and cannot be combined with automatic wrapping.

## Register layouts for paper figures

Import `GateSymbol` and `RegisterLayout` from
`flagquantum.drawer.registers.register_tex` and pass the layout to
`circuit.draw(format="latex", layout=layout)`. The layout uses millimetres.
`grouped_qubits` places disjoint groups on their first qubit's row. Label
that row and include it in `buses` to show a bus mark. `bus_labels` adds
text beside the mark. `gap_before=(qubit, millimetres)` adds clearance
above a row. `GateSymbol.ports` labels operands between the leading controls
and trailing targets. A symbol keyed by `(instruction_name, target_gate)`
takes precedence over a symbol keyed by the instruction name alone.

The Controlled SELECT, Qubitized Walk, and Unary Iteration examples in
`examples/circuits/` check their circuit amplitudes before writing TeX.

## Explicit hybrid architecture

```python
from flagquantum.drawer import ClassicalLayer, draw_hybrid

encoder = (
    ClassicalLayer("Conv2d", (1, 8, 8), (3, 8, 8), trainable=True),
    ClassicalLayer("Pool", (3, 8, 8), (3, 1, 1)),
    ClassicalLayer("Flatten", (3, 1, 1), (3,)),
)
head = (ClassicalLayer("Linear", (3,), (2,), trainable=True),)
hybrid_circuit = fq.Circuit(3).ry(0, fq.Parameter("theta_0"))
figure = draw_hybrid(
    hybrid_circuit,
    encoder=encoder,
    head=head,
    readout="Z expectations",
    readout_features=3,
    training=True,
    quantum_view="detail",
)
figure
```

ClassicalLayer is immutable presentation data, with shapes excluding the batch
axis. Adjacent layer shapes must agree. The encoder's final vector determines
encoder_features, and the head's final vector determines head_outputs; conflicting
explicit counts raise ValueError. A detailed head requires a declared readout and
readout_features matching its input vector. These checks validate declarations,
not operation formulas or actual model outputs. The Notebook checks both.

String encoder/head labels remain supported. Omitted counts now display
unspecified values instead of the former example defaults of 32 and 10. Pass
those counts explicitly when they describe your model. Readout is never guessed
from the number of qubits or encoded features; unspecified readout uses a normal
data arrow. An explicit readout label uses a double line, as a caller declaration.

With training=True, parameter feedback is drawn only for trainable stages.
Detailed classical stages must contain a trainable layer. encoder_trainable=False
and head_trainable=False freeze entire stages and override per-layer labels.
quantum_trainable=False freezes the circuit; circuits without gate parameters
receive no quantum update. Fixed transformations still propagate input gradients:
their label does not imply detachment. Drawing never executes a training step.

The default hybrid renderer composes a horizontal journal-style schematic:
representative tensor planes/vectors, the actual short quantum circuit, declared
readout and classical output. Layer labels and numeric shapes carry the model
meaning; glyph geometry is schematic and never depicts measured activations.
Names and black text preserve meaning in grayscale. There are no nested stage
cards. Trainable components carry stars; the paper caption defines that notation.
Use training=False for forward-model artwork; training=True adds the optional
optimizer and update paths. Unstarred transformations still propagate gradients.

The typography/size reference is Nature's
[official research figure guide](https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/):
183 mm double-column width, a maximum 170 mm figure height, compact arrangements
and standard sans-serif labels. The content canvas is 181.5 mm plus 2 pt crop
margins (182.9 mm overall). Text uses 7 pt Helvetica-compatible Nimbus Sans via
standard TeX fonts. Mathematical notation retains its normal smaller scripts.
This is a design reference, not journal endorsement or guaranteed acceptance.

quantum_view="auto" integrates at most eight instructions on at most four qubits
at natural size. Larger circuits use a unitary summary and ordered detail panels.
"detail" forces panels; "overview" omits them. gates_per_panel controls the
instruction count (default eight). TeX measures each panel: two panels share a
row when both fit half-width, otherwise they stack at unchanged font size.
Registers continue between panels without resets; explain this in the caption.
Terminal IR annotations appear once. All modes validate every circuit operation.
The double line denotes declared classical readout values after the readout.

Rendering rejects panels wider than the canvas and complete figures higher than
170 mm rather than shrinking text. Reduce gates_per_panel, shorten labels, use
summary strings for long classical chains, choose overview or split circuit
detail into separate figures. This is a linear encoder/circuit/head description,
not arbitrary PyTorch tracing or branching-graph execution.

Save the PDF and include it in a 183 mm double-column article using `figure*`
and `\includegraphics[width=\textwidth]{hybrid.pdf}`. Do not shrink the wide
asset to a single column. The Notebook contains a matching caption and inclusion
snippet. Long unrolled circuits normally belong in supplementary material;
source remains editable for venue-specific composition.

Run the fully executed [Notebook example](../../examples/notebooks/hybrid_latex_drawing.ipynb)
for a real CPU CNN -> parameterized three-qubit circuit -> two-output head,
actual shape checks, joint and frozen-encoder training, five inline figures,
ordered long-circuit panels and portable export. The
[layout validation record](../../docs/development/HYBRID_LAYOUT_VALIDATION.md)
records test scope and PDF visual review.

## Limits, licenses and contributor checks

Noise channels, explicit matrices, dynamic control, and non-scalar batched gate
parameters are rejected until dedicated rendering rules exist. Observable and
terminal measurement requests are annotated without inventing state collapse.
Labels and symbolic names are escaped rather than treated as arbitrary TeX.
User-provided `LatexFigure(source)` source must be trusted by its caller.

The default wheel/sdist contains yquant (LPPL-1.3c), PlotNeuralNet (MIT) and the
composition layer (MIT), with licenses/provenance under `tex/`. Python integration
is Apache-2.0. There are no new required Python dependencies. The
[API proposal](../../docs/api-changes/FQ-DRAWER-LATEX-20261021.md) records ownership,
compatibility, replacement and exit criteria for these presentation resources.

Run `tests/unit/test_drawer_latex.py`, `tests/test_drawer_ir.py` and
`tests/unit/test_drawer_input_ownership.py` after drawer changes. Optional real
compiler/image conformance is in `tests/integration/test_drawer_latex_rendering.py`.
Use Matplotlib's Agg backend for headless tests and close caller-owned figures.


The private `circuits/_hybrid_layout.py` owns tensor glyphs, aligned stage geometry,
measured circuit rows and font/width handling. `circuits/hybrid_drawer.py` owns input
validation and composes that renderer. The owned flaghybrid.sty supplies separate
TeX box registers. Font selection stays local to the generated hybrid figure,
preserving the enclosing paper's sans-serif default; upstream
yquant/PlotNeuralNet sources and licenses remain unmodified.

## Declared resource call graphs

Use the existing resource model to export a weighted call graph as Markdown
or Graphviz DOT. A display depth limit still uses the full declared costs
for the visible annotations.

```python
from pathlib import Path

from flagquantum.algorithms.primitives.multiplexers.thc_resource_model import (
    select_thc_cost,
)
from flagquantum.compiler._component_trace.call_graph import modeled_call_graph
from flagquantum.drawer.resources.call_graph import (
    export_modeled_call_graph_dot,
    format_call_graph_markdown,
    render_call_graph_svg,
)

model = select_thc_cost(2, 4, 8, 1)
graph = modeled_call_graph(model)
print(format_call_graph_markdown(
    graph.root, graph.direct_calls, graph.leaf_counts, title=lambda node: node.name
))
source = export_modeled_call_graph_dot(model, max_depth=1, aggregation="t_and_ccz")
Path("thc.dot").write_text(source, encoding="utf-8")
Path("thc.svg").write_bytes(render_call_graph_svg(source))
```

SVG rendering requires a local Graphviz `dot` executable. Supply an explicit
path with `executable=` when it is outside PATH. The DOT and Markdown exports
work independently of Graphviz. Symbolic resource graphs use the same
formatting functions and preserve their expressions.

## Register musical score layout

Use a verified register construction to obtain logical register lifetimes and
dependency columns. Each horizontal lane represents a register, including
registers wider than one qubit. A local register starts at its declaration and
ends at its release. The lowest free lane is reused for later allocations.

```python
from pathlib import Path

from tools.synthesis_compiler_examples.local_registers.main import local_composition
from flagquantum.drawer.registers.register_score import register_program_score
from flagquantum.drawer.registers.register_score_data import (
    export_register_score_json,
    register_score_data,
)
from flagquantum.drawer.registers.register_score_html import export_register_score_html
from flagquantum.drawer.registers.register_score_mpl import draw_register_score

program, helpers = local_composition(overlapping=False, helpers=False)
score = register_program_score(program, helpers)
for column in score.columns:
    print(column.sequence, column.generation, column.step.name, column.lanes)
data = register_score_data(score)
Path("register-score.json").write_text(export_register_score_json(data), encoding="utf-8")
Path("register-score.html").write_text(export_register_score_html(data), encoding="utf-8")
figure, axes = draw_register_score(data, unit_to_inches=1.1, max_width=18)
figure.savefig("register-score.svg")
```

The sequence is the drawing order. Independent operations can share a
dependency generation. This placement describes register connectivity and
lifetimes, while the compiler still uses the verified effect order for
execution. The JSON contains port symbols, vertical connectors, and
horizontal lifetimes. Quantum registers are the default for plain layouts.
Typed metadata automatically preserves classical lifetimes. The explicit
`classical={...}` option marks additional display identities. With
`flagquantum[viz]` installed, Matplotlib renders the sequential view from the
same records and returns a caller-owned figure. Increase the figure width for
dense scores or long register names.

Open the HTML file directly in a browser to switch between sequential and
dependency columns. Dependency view repacks lanes whose lifetimes overlap
after projection. The HTML embeds its data and renderer and works offline.

The locked musical-score notebook uses a four-control MultiAnd with one
negative control. The native score uses the same ladder stages as the
compiler. The prefix results appear as named output lanes. The instance graph
shows which operation produced and consumed each register value.

```python
from pathlib import Path

from flagquantum.drawer.resources.call_graph import render_call_graph_svg
from flagquantum.drawer.registers.register_graph import export_register_graph_dot
from flagquantum.drawer.registers.register_score import multi_and_register_score
from flagquantum.drawer.registers.register_score_data import (
    export_register_score_json,
    register_score_data,
)
from flagquantum.drawer.registers.register_score_html import export_register_score_html
from flagquantum.drawer.registers.register_score_mpl import draw_register_score

score = multi_and_register_score((1, 1, 0, 1))
source = export_register_graph_dot(score)
Path("multi-and-graph.dot").write_text(source, encoding="utf-8")
Path("multi-and-graph.svg").write_bytes(render_call_graph_svg(source))
data = register_score_data(score)
Path("multi-and.json").write_text(export_register_score_json(data), encoding="utf-8")
Path("multi-and.html").write_text(export_register_score_html(data), encoding="utf-8")
figure, _ = draw_register_score(data)
figure.savefig("multi-and.svg")
```

Custom Matplotlib port presentation uses `draw_register_score(data,
port_drawer=paint)`. The callback receives an Axes and the existing ScorePort
record for every port. Delegate ordinary glyphs to `draw_register_score_port`.
Records keep positive row y coordinates, with Matplotlib using their negation.
The caller supplies the painter again after loading portable JSON. A runnable
example and source pixel comparisons are in
[REGISTER_SCORE_SYMBOL_ADJOINT.md](../../docs/development/REGISTER_SCORE_SYMBOL_ADJOINT.md).

Connector label presentation uses `label_drawer(ax, connector)` on the same
renderer. Delegate ordinary Text labels to `draw_register_score_label`. Nonempty
labels run after their connector line and before every port. The Matplotlib
label position is `(connector["x"], 0.5 - connector["bottom_y"])`. The linked
symbol guide includes an executable label-painter example and source comparisons.

## Typed component scores

`component_score.component_register_score` projects existing Core typed calls into
the register-score layout without executing or decomposing them. Optional step
styles and wire-symbol suppliers belong to presentation. See the executable
[component score workflow](../../docs/development/COMPONENT_REGISTER_SCORE.md)
for ordering, lifetime ownership, locked-source comparisons and current limits.

## Tensor-network incidence inspection

`tensor_network.tensor_index_occurrences`, `export_tensor_network_dot` and
`draw_tensor_network` consume existing Simulation tensor nodes and optional
register-index names. They preserve each tensor axis, including trace axes,
hyperedges and scalar vertices, without reading numerical data or contracting.
See the [executable workflow and source comparisons](../../docs/development/TENSOR_NETWORK_INSPECTION.md).
DOT export needs no external tool; plotting returns a caller-owned Matplotlib
figure. This is topology inspection, with no Quimb layout/performance claim.


The original browser example is checked in at
`tests/fixtures/register_score/example.json`, with source attribution alongside.
Its byte identity, pre-flavor horizontal lines and string connector labels are
accepted through native JSON/HTML export and the browser HTTP form. Run
`python -m pytest tests/unit/test_drawer_score_asset.py -q` for the offline check.
REGISTER_SCORE_ANIMATION.md records frozen HTML/browser comparison and the
separate structured Matplotlib boundary.


Mixed component scores accept Core-owned CBit and quantum words, including
zero-width quantum scalars. Empty arrays have no lanes. Completed lifetimes retain
the storage flavor selected at allocation, including quantum-to-classical lane
reuse. Classical integer metadata is supported by direct layout and remains
outside Core executable admission. COMPONENT_REGISTER_SCORE.md contains a runnable
measurement example, source comparisons and separate resource accounts.
Source adjacency order and long-label overdraw now pass direct ordered/pixel
comparisons, with only owned boundary text adapted. General foreign graph and
arbitrary serialized-symbol admission remain open. Run `python -m pytest tests/unit/test_drawer_mixed_score.py -q`
in the locked reference environment.


Metadata-backed component scores now use declaration names and row-major indices
in the default symbol path, including comma-space formatting for multidimensional
indices. Long default titles follow the source eight-characters-plus-two-periods
rule. Titles use native function names. Existing explicit styles and both symbol
callbacks retain precedence. Run
`python -m pytest tests/unit/test_drawer_default_symbols.py -q` in the locked
reference environment. COMPONENT_REGISTER_SCORE.md records native naming
adaptations and remaining foreign graph/serialized-symbol boundaries.


Independent allocation roots now follow first connection encounter order.
The same helper orders geometry and portable glyph traversal, including idle
input boundaries at their source topological position. Run
`python -m pytest tests/unit/test_drawer_root_order.py -q` in the locked reference
environment for 130 cases. COMPONENT_REGISTER_SCORE.md records the native naming
and isolated zero-port insertion adaptations plus remaining admission gaps.


## Resource flame graph data

`flame_graph.iter_flame_graph_data` streams ordered folded T-cost paths from the
existing call graph and a full-subtree cost map. Repeated edges repeat entire
subtrees, while visible depth cutoffs preserve full cost annotations. Compiler
retains model evaluation and synthesis precision. The executable workflow,
source definition table and separate primitive/model counts are in
[RESOURCE_FLAME_GRAPH.md](../../docs/development/RESOURCE_FLAME_GRAPH.md).
Run `python -m pytest tests/unit/test_drawer_flame_graph.py -q` with the locked
reference environment for exact source row-order comparisons. Caller-supplied
native names and explicit T-terminal recognition replace source class reflection.


`iter_resource_flame_graph_data` now composes native declarations with full
precision-sensitive terminal costs and source-equivalent default visible leaves.
`render_flame_graph_svg` streams those rows into an explicit local FlameGraph
executable, with a timeout and cleanup on every exit path. Callers own persistent
files. Run `python -m pytest tests/unit/test_resource_flame_workflow.py tests/unit/test_drawer_flame_svg.py -q` in the locked reference environment.
RESOURCE_FLAME_GRAPH.md records the native naming/executable adaptations,
reference asset identities and pending interactive browser inspection.


Automatic compound roots now use the same Compiler decomposition recipes as
QEC costing. Exact/approximate register swaps, conjunctions, controlled phases,
controlled rotations and predicate wrappers retain full precision costs under
visible cutoffs. Run `python -m pytest
tests/unit/test_resource_flame_decomposition.py -q` for 148 source-backed cases.
RESOURCE_FLAME_GRAPH.md records the corrected previous zero-cost witnesses and
separate physical/terminal/QEC resource conventions.


Default resource flame titles now use compact native constructor fields,
recursing through existing resource wrappers. Component names and custom string
methods retain precedence. Tuple lengths, array shapes and two-digit float
formatting follow the frozen source rules. The explicit title callback controls
application labels. Run `python -m pytest tests/unit/test_resource_flame_labels.py -q`
for naming, default-path row parity and collision/format validation.

## Resource call-graph notebook

`examples/notebooks/resource_call_graphs.ipynb` demonstrates the complete native
symbolic graph, SVG-byte export and per-node annotation workflow. The standalone
entry is `python -m examples.algorithms.resource_call_graphs`. Compiler supplies
declarations and recursive costs. Drawer supplies DOT, title/annotation hooks
and SVG rendering. The synthetic atomic declaration costs 100T and the root
costs 100*n + 600T. Physical instruction counts are separate.
[CALL_GRAPH_NOTEBOOK.md](../../docs/development/CALL_GRAPH_NOTEBOOK.md) records
all seven source cells, native layout/name adaptations and real-kernel evidence.

The full locked call-graph test file runs original assertions through native
producers in `tests/unit/test_call_graph_source_tests.py`, alongside independent
source-only executions. Test-boundary HTML presentation and declared-width
fixture adaptations are documented in
[CALL_GRAPH_SOURCE_TESTS.md](../../docs/development/CALL_GRAPH_SOURCE_TESTS.md).
Generic production factory admission retains its separate scope.

Existing concrete modeled call graphs and caller-supplied symbolic cost tables
share `format_call_graph_cost_data`. It accepts existing Compiler metric keys,
preserves annotation order and warns for unknown metrics. The source definition
map, runnable example, native adaptations and acceptance evidence are recorded
in [CALL_GRAPH_COST_DATA.md](../../docs/development/CALL_GRAPH_COST_DATA.md).

`export_resource_call_graph_dot` composes typed Compiler resource recipes and
QEC queries with an explicit peak-width provider. Display cutoffs retain full
costs, and `None` preserves a sparse width query. Source-asset tests use this
production entry for their cost annotations. The runnable workflow and source
comparison are in
[RESOURCE_CALL_GRAPH_FACTORY.md](../../docs/development/RESOURCE_CALL_GRAPH_FACTORY.md).

Call-graph exporters accept `details` and `node_properties` callbacks. Details
select the source rectangular title/detail label. Complete properties replace
default labels and styles. Only visible nodes receive presentation callbacks.
[CALL_GRAPH_NODE_PROPERTIES.md](../../docs/development/CALL_GRAPH_NODE_PROPERTIES.md)
contains the runnable example and unchanged-source comparisons.

Approximate exchange and fanout now use native automatic connection widths.
The shared Compiler projection preserves idle-wire liveness, split/join views
and direction-specific fanout identities. Width and QEC caches retain their
independent visitation. See
[APPROXIMATE_SWAP_WIDTH.md](../../docs/development/APPROXIMATE_SWAP_WIDTH.md)
for the modern/legacy Fanout accounting difference, source fallback and
`python -m pytest tests/unit/test_approximate_swap_width.py -q`.

Addition presentation is owned by `addition_symbols.py`. Its callback plugs into
`register_score_data` with explicit `add`, `out_of_place_add` and `constant_add`
display steps. It preserves source port directions and sum labels. The catalog
in `examples/algorithms/addition_catalog.py` and the register-addition notebook
compose existing Core metadata, Compiler declarations and Drawer rendering.
Execution continues through the existing addition append examples.

Component summaries use `format_component_summary` from
`flagquantum.drawer.components.component_debug_text`. For `parallel_program()` the result
is `ComponentProgram([5 components...])`. The count describes the selected
function body before expansion and counts repeated calls separately.

`arithmetic_symbols.py` supplies multiplication formula labels to the existing
register-score layout. It owns labels and lifetime arrows while Compiler owns
the arithmetic. The complete eight-class source geometry comparisons are in
`tests/unit/test_multiplication_foreign_file.py`.

`subtraction_symbols.py` supplies typed `subtract` and `subtract_from` display
labels to the register symbol supplier of `register_score_data`. It retains a/b
formulas and directional glyphs. Compiler owns subtraction semantics and
workspace. Run `python -m pytest tests/unit/test_subtraction_symbols.py -q` for
original symbol and complete register-score geometry comparisons.

## Symbolic register presentation

Internal component scores preserve symbolic word widths as Core metadata.
`component_register_score` lays out finite-shape logical calls, and the existing
JSON, HTML and DOT exporters display those widths without allocating physical
wires. `tests/unit/test_lifetime_symbols.py` compares actual pinned Allocate and
Free factory geometry, width labels and closed lifetimes. Physical Program
binding keeps its separate concrete descriptor validation.
