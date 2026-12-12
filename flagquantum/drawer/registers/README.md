# Registers rendering

Owns rendering implementations; depends on FlagQuantum Core representations and sibling Drawer helpers. Numerical execution and program transformation belong to their existing owners. Public entry points remain in flagquantum.drawer.

Golden path: run python -m pytest tests/test_drawer_ir.py tests/unit/test_drawer_input_ownership.py -q. Modify a renderer and check the same circuit through the public draw entry point. Runtime TeX assets remain in drawer/tex.
