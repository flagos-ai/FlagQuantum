# Compiler resource analysis

This package owns component call graphs, declared logical costs, logical width,
gate budgets, and `reporting.py`. A model-derived cost and a syntactic count of
emitted instructions are distinct evidence. Reporting labels each separately.

[Register resource formulas](../registers/resources/README.md) describe particular
register operations. [Physical plans](../artifacts/README.md) own target routing
and allocation evidence. The published `compiler.resource_reporting` import
forwards the report function.
