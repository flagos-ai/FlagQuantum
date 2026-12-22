"""
Derived from ``cotengra/pathfinders/treedecomp.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: typed elimination and validated PACE parsing.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.

The following functions are adapted from the repository:

    https://github.com/TheoryInPractice/ConSequences

associated with the paper:

    https://arxiv.org/abs/1807.04599

under the following license:


BSD 3-Clause License

Copyright (c) 2018,  Allison L. Fisher, Timothy D. Goodrich, Blair D. Sullivan,
Andrew L. Wright
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

from __future__ import annotations

import copy


class TreeDecomposition:
    """
    A named struct for convenience.
    """

    def __init__(self) -> None:
        """
        A tree decomposition consisting of a tree of nodes and a lookup table
        mapping decomposition nodes to vertices in the original graph.
        """
        import networkx as nx

        self.tree = nx.Graph()
        self.bags: dict[int, set[int]] = {}


class EliminationOrdering:
    """
    A named struct for convenience.
    """

    def __init__(self) -> None:
        """
        A elimination ordering is an ordered list of vertices.
        """
        self.ordering: list[int] = []


def _increment_eo(
    td: TreeDecomposition, eo: EliminationOrdering
) -> EliminationOrdering:
    """
    Given a TreeDecomposition and a (partial) PerfectEliminationOrdering, add
    one more vertex to the eo or recognize that we're
    already done.
    Input:
        td (TreeDecomposition): A tree decomposition.
        eo (PerfectEliminationOrdering): The perfect elimination ordering
        currently being constructed.
    Output:
        The final eo
    """
    while True:
        # Base case: If one node left, add its vertices to the eo
        if td.tree.order() == 1:
            (only_vertex,) = td.tree.nodes()
            eo.ordering.extend(sorted(td.bags[only_vertex]))
            return eo

        # Otherwise we can identify a leaf and its parent
        leaf = next(node for node in td.tree.nodes() if td.tree.degree[node] == 1)
        parent = min(td.tree.neighbors(leaf))

        # See if there are any vertices in leaf's bag that are not in
        # parent's bag
        vertex_diff = td.bags[leaf] - td.bags[parent]

        # If there's a vertex in the leaf and not in the parent,
        # then remove it from the graph and add it to the eo.
        if vertex_diff:
            next_vertex = min(vertex_diff)
            eo.ordering.append(next_vertex)
            for key in td.bags:
                td.bags[key].discard(next_vertex)

        # Else remove the leaf from the graph
        else:
            td.tree.remove_node(leaf)
            td.bags.pop(leaf)


def td_to_eo(td: TreeDecomposition) -> EliminationOrdering:
    """
    Generates a perfect elimination ordering from a tree decomposition. The
    algorithm is taken from Markov and Shi Proof of Prop 4.2
    (https://arxiv.org/pdf/quant-ph/0511069.pdf).
    Input:
        td (TreeDecomposition): A tree decomposition for a graph.
    Output:
        eo (PerfectEliminationOrdering): A perfect elimination ordering
        corresponding to the tree decomposition (Note: There may be multiple
        valid eo for a given td).
    """

    # Copy the tree decomposition, my_td will be modified
    my_td = copy.deepcopy(td)

    # Construct the eo
    eo = _increment_eo(my_td, EliminationOrdering())
    return eo


def td_str_to_tree_decomposition(td_str: str) -> TreeDecomposition:
    """Parse PACE bags, including a single bag with no tree edges."""
    import networkx as nx

    td = TreeDecomposition()
    lines = [
        line.split()
        for line in td_str.splitlines()
        if line.strip() and not line.lstrip().startswith("c")
    ]
    if not lines or lines[0][:2] != ["s", "td"]:
        raise ValueError("Missing PACE decomposition header")
    count, width, vertices = map(int, lines[0][2:])
    for fields in lines[1:]:
        if fields[0] == "b":
            key = int(fields[1])
            bag = set(map(int, fields[2:]))
            if (
                key in td.bags
                or len(bag) > width
                or not all(1 <= v <= vertices for v in bag)
            ):
                raise ValueError("Invalid PACE bag")
            td.bags[key] = bag
            td.tree.add_node(key)
        else:
            u, v = map(int, fields)
            td.tree.add_edge(u, v)
    if (
        not count
        or len(td.bags) != count
        or set(td.tree) != set(td.bags)
        or not nx.is_tree(td.tree)
    ):
        raise ValueError("Invalid PACE decomposition tree")
    return td
