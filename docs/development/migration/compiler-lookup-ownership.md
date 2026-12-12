Register lookup and phase ownership

Before implementation: move QROM, QROAM and unary iteration into registers/lookup; move phase gradient into registers/phase. Preserve non-import AST and attribution, update all consumers and source identities, delete old files without forwarding. Verify complete Compiler/THC tests, frozen vocabulary, relocation and packaging. Incoming algorithms remain independently integrated.

Validation: complete Compiler, multiplexer and required Qualtran reference suites pass 1983 cases in 43.58 seconds, zero skips. Non-import AST guards, full frozen vocabulary, relocation and retired-import checks pass. Black checks all ten Python files; Ruff corrects one import layout. Three guide link checks pass. Final integrated installation and remote CI timing remain pending.
