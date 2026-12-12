# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Shared execution adapted from Qualtran v0.7.0 notebook_execution.py and
# cirq_interop/jupyter_tools.py.

"""Execute documentation notebooks through the existing optional Jupyter tools."""

import traceback
from importlib import import_module
from pathlib import Path

from nbformat import NotebookNode

from flagquantum.ecosystem._notebook_execution import (
    execute_notebook_node as execute_notebook_node,
)


def execute_notebook(name: str) -> None:
    """Execute a notebook beside the calling source file with source defaults."""
    path = Path(traceback.extract_stack()[-2].filename).parent / f"{name}.ipynb"
    with path.open() as stream:
        notebook = import_module("nbformat").read(stream, as_version=4)
    if not isinstance(notebook, NotebookNode):
        raise TypeError("notebook reader must return a NotebookNode")
    execute_notebook_node(notebook, timeout=600, kernel_name="python3")
