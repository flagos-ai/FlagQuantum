"""TreeRefinement mixin compatible with cotengra 0.8.3.

Derived from ``cotengra/core.py`` in cotengra 0.8.3, Copyright
(c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: separate construction, node accounting, path ordering and
refinement into native planning modules.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import Any

from .anneal import parallel_temper_tree, simulated_anneal_tree
from .cost import get_score_fn
from .tree_meta import SliceInfo, TreeState, legs_without
from .utils import (
    get_rng,
)


class TreeRefinement:
    def get_subtree(
        self: TreeState, node: Any, size: Any, search: Any = "bfs", seed: Any = None
    ) -> Any:
        """Get a subtree spanning down from ``node`` which will have ``size``
        leaves (themselves not necessarily leaves of the actual tree).

        Parameters
        ----------
        node : node_type
            The node of the tree to start with.
        size : int
            How many subtree leaves to aim for.
        search : {'bfs', 'dfs', 'random'}, optional
            How to build the tree:

            - 'bfs': breadth first expansion
            - 'dfs': depth first expansion (largest nodes first)
            - 'random': random expansion

        seed : None, int or random.Random, optional
            Random number generator seed, if ``search`` is 'random'.

        Returns
        -------
        sub_leaves : tuple[node_type]
            Nodes which are subtree leaves.
        branches : tuple[node_type]
            Nodes which are between the subtree leaves and root.
        """
        # nodes which are subtree leaves
        branches = []

        # actual tree leaves - can't expand
        real_leaves: list[Any] = []

        # nodes to expand
        queue = [node]

        if search == "random":
            rng = get_rng(seed)
        else:
            rng = None
            if search == "bfs":
                i = 0
            elif search == "dfs":
                i = -1

        while (len(queue) + len(real_leaves) < size) and queue:
            if rng is not None:
                i = rng.randint(0, len(queue) - 1)

            p = queue.pop(i)
            if self.is_leaf(p):
                real_leaves.append(p)
                continue

            # the left child is always >= in weight that right child
            #     if we append it last then ``.pop(-1)`` above perform the
            #     depth first search sorting by node subgraph size
            left_child, r = self.children[p]

            queue.append(r)
            queue.append(left_child)
            branches.append(p)

        # nodes at the bottom of the subtree
        sub_leaves = queue + real_leaves

        return tuple(sub_leaves), tuple(branches)

    def remove_ind(
        self: TreeState, ind: Any, project: Any = None, inplace: bool = False
    ) -> Any:
        """Remove (i.e. by default slice) index ``ind`` from this contraction
        tree, taking care to update all relevant information about each node.
        """
        tree = self if inplace else self.copy()

        if ind in tree.sliced_inds:
            raise ValueError(f"Index {ind} already sliced.")

        # make sure all flops and size information has been populated
        tree.contract_stats()

        d = tree.size_dict[ind]
        if project is None:
            # we are slicing the index
            si = SliceInfo(ind not in tree.output, ind, d, None)
            tree.multiplicity = tree.multiplicity * d
        else:
            si = SliceInfo(ind not in tree.output, ind, 1, project)

        # update the ordered slice information dictionary, but maintain the
        # order such that output sliced indices always appear first ->
        # enforced by the dataclass SliceInfo ordering
        tree.sliced_inds = {
            si.ind: si for si in sorted((*tree.sliced_inds.values(), si))
        }

        for node, node_info in tree.info.items():
            if self.is_leaf(node):
                # handle leaves separately
                i = self.nodeops.node_get_single_el(node)
                term = tree.inputs[i]
                if ind in term:
                    # n.b. leaves don't contribute to size, flops or write
                    # simply recalculate all information, incl. preprocessing
                    tree._remove_node(node)
                    tree.sliced_inputs = tree.sliced_inputs | frozenset([i])
            else:
                involved = tree.get_involved(node)
                if ind not in involved:
                    # if ind doesn't feature in this node (contraction)
                    # -> nothing to do
                    continue

                # else update all the relevant information about this node
                # -> flops changes for all involved indices
                node_info["involved"] = legs_without(involved, ind)
                old_flops = tree.get_flops(node)
                new_flops = old_flops // d
                node_info["flops"] = new_flops
                tree._flops += new_flops - old_flops

                # -> size and write only changes for node legs (output) indices
                legs = tree.get_legs(node)
                if ind in legs:
                    node_info["legs"] = legs_without(legs, ind)
                    old_size = tree.get_size(node)
                    tree._sizes.discard(old_size)
                    new_size = old_size // d
                    tree._sizes.add(new_size)
                    node_info["size"] = new_size
                    tree._write += new_size - old_size

                # delete info we can't change
                for k in (
                    "inds",
                    "einsum_eq",
                    "can_dot",
                    "tensordot_axes",
                    "tensordot_perm",
                ):
                    tree.info[node].pop(k, None)

        tree.already_optimized.clear()
        tree.contraction_cores.clear()

        return tree

    remove_ind_ = functools.partialmethod(remove_ind, inplace=True)

    def restore_ind(self: TreeState, ind: Any, inplace: bool = False) -> Any:
        """Restore (unslice or un-project) index ``ind`` to this contraction
        tree, taking care to update all relevant information about each node.

        Parameters
        ----------
        ind : str
            The index to restore.
        inplace : bool, optional
            Whether to perform the restoration inplace or not.

        Returns
        -------
        ContractionTree
        """
        tree = self if inplace else self.copy()

        # pop sliced index info
        si = tree.sliced_inds.pop(ind)

        # make sure all flops and size information has been populated
        tree.contract_stats()
        tree.multiplicity //= si.size

        # handle inputs
        for i, term in enumerate(tree.inputs):
            # this is the original term with all indices
            if ind in term:
                tree._remove_node(self.input_to_node(i))
                if all(ix not in tree.sliced_inds for ix in term):
                    # mark this input as not sliced
                    tree.sliced_inputs = tree.sliced_inputs - frozenset([i])

        # delete and re-add dependent intermediates
        for p, left_child, r in tree.traverse():
            if ind in tree.get_legs(left_child) or ind in tree.get_legs(r):
                tree._remove_node(p)
                tree.contract_nodes_pair(left_child, r, parent=p)

        # reset caches
        tree.already_optimized.clear()
        tree.contraction_cores.clear()

        return tree

    restore_ind_ = functools.partialmethod(restore_ind, inplace=True)

    def unslice_rand(self: TreeState, seed: Any = None, inplace: bool = False) -> Any:
        """Unslice (restore) a random index from this contraction tree.

        Parameters
        ----------
        seed : None, int or random.Random, optional
            Random number generator seed.
        inplace : bool, optional
            Whether to perform the unslicing inplace or not.

        Returns
        -------
        ContractionTree
        """
        rng = get_rng(seed)
        ix = rng.choice(tuple(self.sliced_inds))
        return self.restore_ind(ix, inplace=inplace)

    unslice_rand_ = functools.partialmethod(unslice_rand, inplace=True)

    def unslice_all(self: TreeState, inplace: bool = False) -> Any:
        """Unslice (restore) all sliced indices from this contraction tree.

        Parameters
        ----------
        inplace : bool, optional
            Whether to perform the unslicing inplace or not.

        Returns
        -------
        ContractionTree
        """
        tree = self if inplace else self.copy()

        for ind in tuple(tree.sliced_inds):
            tree.restore_ind_(ind)

        return tree

    unslice_all_ = functools.partialmethod(unslice_all, inplace=True)

    def calc_subtree_candidates(
        self: TreeState, pwr: Any = 2, what: Any = "flops"
    ) -> Any:
        # get all intermediate nodes
        candidates = list(self.children)

        weights: list[float]
        if what == "size":
            weights = [self.get_size(x) for x in candidates]

        elif what == "flops":
            weights = [self.get_flops(x) for x in candidates]

        if pwr == "log":
            weights = [math.log2(max(2, w)) for w in weights]
        else:
            max_weight = max(weights)
            # can be bigger than numpy int/float allows
            weights = [float(w / max_weight) ** (1 / pwr) for w in weights]

        # sort by descending score
        sorted_candidates, sorted_weights = zip(
            *sorted(zip(candidates, weights, strict=False), key=lambda x: -x[1]),
            strict=False,
        )

        return list(sorted_candidates), list(sorted_weights)

    def _subtree_remove_and_optimize(
        self: TreeState,
        sub_root: Any,
        sub_leaves: Any,
        sub_branches: Any,
        already_optimized: Any,
        node_cost: Any,
        minimize: Any,
        opt: Any,
        pbar: Any,
    ) -> Any:
        current_cost = node_cost(self, sub_root)
        for node in sub_branches:
            # these are the intermediates *between* leaves and sub-root
            if minimize == "size":
                current_cost = max(current_cost, node_cost(self, node))
            else:
                current_cost += node_cost(self, node)
            self._remove_node(node)

        # make the optimizer more efficient by supplying accurate cap
        opt.cost_cap = max(2, current_cost)

        # and reoptimize the leaves
        self.contract_nodes(sub_leaves, optimize=opt, grandparent=sub_root)
        already_optimized.add(sub_leaves)

        if pbar is not None:
            pbar.update()
            pbar.set_description(self.describe(), refresh=False)

    def _subtree_reconfigure_descend(
        self: TreeState,
        subtree_size: int,
        subtree_search: Any,
        maxiter: Any,
        seed: Any,
        minimize: Any,
        opt: Any,
        already_optimized: Any,
        node_cost: Any,
        pbar: Any,
    ) -> Any:
        candidates = [self.root]
        any_modified = False

        def _possibly_add_children(sub_root: Any, any_modified: bool) -> bool:
            if self.get_extent(sub_root) > subtree_size:
                # possibly extend with node children, if not close to bottom
                lnode, rnode = self.children[sub_root]
                if self.get_extent(lnode) >= 2:
                    candidates.append(lnode)
                if self.get_extent(rnode) >= 2:
                    candidates.append(rnode)

            if len(candidates) == 0 and any_modified:
                # exhausted queue but have made *any* changes -> go again
                candidates.append(self.root)
                any_modified = False

            return any_modified

        r = 0
        while candidates and r < maxiter:
            sub_root = candidates.pop(0)

            # get a subtree to possibly reconfigure
            sub_leaves, sub_branches = self.get_subtree(
                sub_root, size=subtree_size, search=subtree_search, seed=seed
            )

            # check if its already been optimized
            sub_leaves = frozenset(sub_leaves)
            if sub_leaves in already_optimized:
                any_modified = _possibly_add_children(sub_root, any_modified)
                continue

            # else remove the branches, keeping track of current cost
            self._subtree_remove_and_optimize(
                sub_root,
                sub_leaves,
                sub_branches,
                already_optimized,
                node_cost,
                minimize,
                opt,
                pbar,
            )
            any_modified = _possibly_add_children(sub_root, True)
            r += 1

    def _subtree_reconfigure_rand_select(
        self: TreeState,
        subtree_size: int,
        subtree_search: Any,
        weight_what: Any,
        weight_pwr: Any,
        select: Any,
        maxiter: Any,
        seed: Any,
        minimize: Any,
        opt: Any,
        already_optimized: Any,
        node_cost: Any,
        pbar: Any,
    ) -> Any:
        if select == "random":
            rng = get_rng(seed)
        else:
            rng = None
            if select == "max":
                i = 0
            elif select == "min":
                i = -1

        candidates, weights = self.calc_subtree_candidates(
            pwr=weight_pwr, what=weight_what
        )

        r = 0
        while candidates and r < maxiter:
            if rng is not None:
                (i,) = rng.choices(range(len(candidates)), weights=weights)

            weights.pop(i)
            sub_root = candidates.pop(i)

            # get a subtree to possibly reconfigure
            sub_leaves, sub_branches = self.get_subtree(
                sub_root, size=subtree_size, search=subtree_search, seed=seed
            )

            # check if its already been optimized
            sub_leaves = frozenset(sub_leaves)
            if sub_leaves in already_optimized:
                continue

            # else remove the branches, keeping track of current cost
            self._subtree_remove_and_optimize(
                sub_root,
                sub_leaves,
                sub_branches,
                already_optimized,
                node_cost,
                minimize,
                opt,
                pbar,
            )

            # if we have reconfigured simply re-add all candidates
            candidates, weights = self.calc_subtree_candidates(
                pwr=weight_pwr, what=weight_what
            )

            r += 1

    def subtree_reconfigure(
        self: TreeState,
        subtree_size: int = 8,
        subtree_search: Any = "bfs",
        weight_what: Any = "flops",
        weight_pwr: Any = 2,
        select: Any = "max",
        maxiter: Any = "auto",
        maxiter_auto_cap: Any = 1024,
        seed: Any = None,
        minimize: Any = None,
        optimize: Any = None,
        inplace: bool = False,
        progbar: bool = False,
    ) -> Any:
        """Reconfigure subtrees of this tree with locally optimal paths.

        Parameters
        ----------
        subtree_size : int, optional
            The size of subtree to consider. Cost is exponential in this.
        subtree_search : {'bfs', 'dfs', 'random'}, optional
            How to build the subtrees:

            - 'bfs': breadth-first-search creating balanced subtrees
            - 'dfs': depth-first-search creating imbalanced subtrees
            - 'random': random subtree building

        weight_what : {'flops', 'size'}, optional
            When assessing nodes to build and optimize subtrees from whether to
            score them by the (local) contraction cost, or tensor size.
        weight_pwr : int, optional
            When assessing nodes to build and optimize subtrees from, how to
            scale their score into a probability: ``score**(1 / weight_pwr)``.
            The larger this is the more explorative the algorithm is when
            ``select='random'``.
        select : {'descend', 'max', 'min', 'random'}, optional
            What order to select node subtrees to optimize:

            - 'descend': start from the root and then descend into children. In
              this case the weights and weight_pwr are ignored since this is a
              deterministic order.
            - 'max': choose the highest score first
            - 'min': choose the lowest score first
            - 'random': choose randomly weighted on score - see ``weight_pwr``.

        maxiter : int, optional
            How many subtree optimizations to perform, the algorithm can
            terminate before this if all subtrees have been optimized.
            If 'auto', defaults to ``min(tree.N, maxiter_auto_cap)``
        maxiter_auto_cap : int, optional
            The maximum cap to apply to the default value of maxiter when
            ``maxiter='auto'``.
        seed : int, optional
            A random seed (seeds python system random module).
        minimize : {'flops', 'size'}, optional
            Whether to minimize with respect to contraction flops or size.
        inplace : bool, optional
            Whether to perform the reconfiguration inplace or not.
        progbar : bool, optional
            Whether to show live progress of the reconfiguration.

        Returns
        -------
        ContractionTree
        """

        tree = self if inplace else self.copy()
        tree.reset_contraction_indices()

        # ensure these have been computed and thus are being tracked
        tree.contract_stats()

        if tree.N <= 2:
            # nothing to reconfigure
            return tree

        if maxiter == "auto":
            maxiter = min(tree.N, maxiter_auto_cap)

        if minimize is None:
            minimize = self.get_default_objective()
        scorer = get_score_fn(minimize)
        node_cost = getattr(scorer, "cost_local_tree_node", lambda _: 2)

        if optimize is None:
            from .greedy import OptimalOptimizer

            minimize = scorer.get_dynamic_programming_minimize()
            factory: Callable[..., OptimalOptimizer] = OptimalOptimizer
            opt = factory(minimize=minimize)
        else:
            opt = optimize

        # different caches as we might want to reconfigure one before other
        tree.already_optimized.setdefault(minimize, set())
        already_optimized = tree.already_optimized[minimize]

        if progbar:
            import tqdm

            pbar = tqdm.tqdm()
            pbar.set_description(tree.describe(), refresh=False)
        else:
            pbar = None

        try:
            reconf_kwargs = {
                "subtree_size": subtree_size,
                "subtree_search": subtree_search,
                "maxiter": maxiter,
                "seed": seed,
                "minimize": minimize,
                "opt": opt,
                "already_optimized": already_optimized,
                "node_cost": node_cost,
                "pbar": pbar,
            }

            if select == "descend":
                tree._subtree_reconfigure_descend(**reconf_kwargs)
            else:
                reconf_kwargs["weight_what"] = weight_what
                reconf_kwargs["weight_pwr"] = weight_pwr
                reconf_kwargs["select"] = select
                tree._subtree_reconfigure_rand_select(**reconf_kwargs)

        finally:
            if progbar:
                pbar.close()

        return tree

    subtree_reconfigure_ = functools.partialmethod(subtree_reconfigure, inplace=True)

    simulated_anneal: Callable[..., Any] = simulated_anneal_tree
    simulated_anneal_ = functools.partialmethod(simulated_anneal, inplace=True)
    parallel_temper = parallel_temper_tree
    parallel_temper_ = functools.partialmethod(parallel_temper, inplace=True)

    def slice(
        self: TreeState,
        target_size: Any = None,
        target_overhead: Any = None,
        target_slices: Any = None,
        temperature: float = 0.01,
        minimize: Any = None,
        allow_outer: bool = True,
        max_repeats: int = 16,
        reslice: bool = False,
        seed: Any = None,
        inplace: bool = False,
    ) -> Any:
        """Slice this tree (turn some indices into indices which are explicitly
        summed over rather than being part of contractions). The indices are
        stored in ``tree.sliced_inds``, and the contraction width updated to
        take account of the slicing. Calling ``tree.contract(arrays)`` moreover
        which automatically perform the slicing and summation.

        Parameters
        ----------
        target_size : int, optional
            The target number of entries in the largest tensor of the sliced
            contraction. The search algorithm will terminate after this is
            reached.
        target_slices : int, optional
            The target or minimum number of 'slices' to consider - individual
            contractions after slicing indices. The search algorithm will
            terminate after this is breached. This is on top of the current
            number of slices.
        target_overhead : float, optional
            The target increase in total number of floating point operations.
            For example, a value of ``2.0`` will terminate the search just
            before the cost of computing all the slices individually breaches
            twice that of computing the original contraction all at once.
        temperature : float, optional
            How much to randomize the repeated search.
        minimize : {'flops', 'size', ..., Objective}, optional
            Which metric to score the overhead increase against.
        allow_outer : bool, optional
            Whether to allow slicing of outer indices.
        max_repeats : int, optional
            How many times to repeat the search with a slight randomization.
        reslice : bool, optional
            Whether to reslice the tree, i.e. first remove all currently
            sliced indices and start the search again. Generally any 'good'
            sliced indices will be easily found again.
        seed : None, int or random.Random, optional
            A random seed or generator to use for the search.
        inplace : bool, optional
            Whether the remove the indices from this tree inplace or not.

        Returns
        -------
        ContractionTree

        See Also
        --------
        SliceFinder, ContractionTree.slice_and_reconfigure
        """
        from .slicing import SliceFinder

        if minimize is None:
            minimize = self.get_default_objective()

        tree = self if inplace else self.copy()

        if reslice:
            if target_slices is not None:
                target_slices *= tree.nslices
            tree.unslice_all_()

        sf = SliceFinder(
            tree,
            target_size=target_size,
            target_overhead=target_overhead,
            target_slices=target_slices,
            temperature=temperature,
            minimize=minimize,
            allow_outer=allow_outer,
            seed=seed,
        )

        ix_sl, _ = sf.search(max_repeats)
        for ix in ix_sl:
            tree.remove_ind_(ix)

        return tree

    slice_ = functools.partialmethod(slice, inplace=True)

    def slice_and_reconfigure(
        self: TreeState,
        target_size: Any,
        step_size: Any = 2,
        temperature: float = 0.01,
        minimize: Any = None,
        allow_outer: bool = True,
        max_repeats: int = 16,
        reslice: bool = False,
        reconf_opts: Any = None,
        progbar: bool = False,
        inplace: bool = False,
    ) -> Any:
        """Interleave slicing (removing indices into an exterior sum) with
        subtree reconfiguration to minimize the overhead induced by this
        slicing.

        Parameters
        ----------
        target_size : int
            Slice the tree until the maximum intermediate size is this or
            smaller.
        step_size : int, optional
            The minimum size reduction to try and achieve before switching to a
            round of subtree reconfiguration.
        temperature : float, optional
            The temperature to supply to ``SliceFinder`` for searching for
            indices.
        minimize : {'flops', 'size', ..., Objective}, optional
            The metric to minimize when slicing and reconfiguring subtrees.
        max_repeats : int, optional
            The number of slicing attempts to perform per search.
        progbar : bool, optional
            Whether to show live progress.
        inplace : bool, optional
            Whether to perform the slicing and reconfiguration inplace.
        reconf_opts : None or dict, optional
            Supplied to
            :meth:`ContractionTree.subtree_reconfigure` or
            :meth:`ContractionTree.subtree_reconfigure_forest`, depending on
            `'forested'` key value.
        """

        tree = self if inplace else self.copy()

        reconf_opts = {} if reconf_opts is None else dict(reconf_opts)
        if minimize is None:
            minimize = self.get_default_objective()
        minimize = get_score_fn(minimize)

        reconf_opts.setdefault("minimize", minimize)
        forested_reconf = reconf_opts.pop("forested", False)

        if progbar:
            import tqdm

            pbar = tqdm.tqdm()
            pbar.set_description(tree.describe(), refresh=False)

        try:
            while tree.max_size() > target_size:
                tree.slice_(
                    temperature=temperature,
                    target_slices=step_size,
                    minimize=minimize,
                    allow_outer=allow_outer,
                    max_repeats=max_repeats,
                    reslice=reslice,
                )
                if forested_reconf:
                    tree.subtree_reconfigure_forest_(**reconf_opts)
                else:
                    tree.subtree_reconfigure_(**reconf_opts)

                if progbar:
                    pbar.update()
                    pbar.set_description(tree.describe(), refresh=False)
        finally:
            if progbar:
                pbar.close()

        return tree

    slice_and_reconfigure_ = functools.partialmethod(
        slice_and_reconfigure, inplace=True
    )
