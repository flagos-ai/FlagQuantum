"""Public interface for Torch-free tensor-network planning.

Search drivers live in pathfinders, trial parameter selection in samplers,
and optional plotting in visualization. Compressed trees model costs and
path ordering without allocating tensors. See README.md for supported
cotengra 0.8.3 features and optional dependencies.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .compressed_tree import ContractionTreeCompressed as ContractionTreeCompressed
    from .cost import ComboObjective as ComboObjective
    from .cost import ContractionCosts as ContractionCosts
    from .cost import ExactObjective as ExactObjective
    from .cost import FlopsObjective as FlopsObjective
    from .cost import LimitObjective as LimitObjective
    from .cost import Objective as Objective
    from .cost import SizeObjective as SizeObjective
    from .cost import WriteObjective as WriteObjective
    from .cost import get_score_fn as get_score_fn
    from .graph import ContractionProblem as ContractionProblem
    from .greedy import ContractionProcessor as ContractionProcessor
    from .greedy import GreedyOptimizer as GreedyOptimizer
    from .greedy import OptimalOptimizer as OptimalOptimizer
    from .greedy import get_optimize_optimal as get_optimize_optimal
    from .greedy import greedy_ssa_path as greedy_ssa_path
    from .greedy import optimize_greedy as optimize_greedy
    from .greedy import optimize_optimal as optimize_optimal
    from .greedy import parse_minimize_for_optimal as parse_minimize_for_optimal
    from .hashing import hash_contraction as hash_contraction
    from .hyper import BadTrial as BadTrial
    from .hyper import ComputeScore as ComputeScore
    from .hyper import HyperCompressedOptimizer as HyperCompressedOptimizer
    from .hyper import HyperOptimizer as HyperOptimizer
    from .hyper import HyperOptLib as HyperOptLib
    from .hyper import LHSRandomSpace as LHSRandomSpace
    from .hyper import RandomOptLib as RandomOptLib
    from .hyper import RandomSampler as RandomSampler
    from .hyper import RandomSpace as RandomSpace
    from .hyper import UniformOptimizer as UniformOptimizer
    from .hyper import get_hyper_constants as get_hyper_constants
    from .hyper import get_hyper_space as get_hyper_space
    from .hyper import list_hyper_functions as list_hyper_functions
    from .hyper import register_hyper_function as register_hyper_function
    from .hyper import register_hyper_optlib as register_hyper_optlib
    from .hyper import trial_greedy as trial_greedy
    from .hypergraph import HyperGraph as HyperGraph
    from .hypergraph import LineGraph as LineGraph
    from .hypergraph import calc_edge_weight as calc_edge_weight
    from .hypergraph import calc_edge_weight_float as calc_edge_weight_float
    from .hypergraph import calc_node_weight as calc_node_weight
    from .hypergraph import calc_node_weight_float as calc_node_weight_float
    from .hypergraph import dict_affine_renorm as dict_affine_renorm
    from .hypergraph import get_hypergraph as get_hypergraph
    from .interface import array_contract_path as array_contract_path
    from .interface import array_contract_tree as array_contract_tree
    from .interface import einsum_tree as einsum_tree
    from .interface import find_tree as find_tree
    from .multi import ContractionTreeMulti as ContractionTreeMulti
    from .multi_cost import MultiObjective as MultiObjective
    from .multi_cost import MultiObjectiveDense as MultiObjectiveDense
    from .multi_cost import MultiObjectiveLinear as MultiObjectiveLinear
    from .multi_cost import MultiObjectiveUniform as MultiObjectiveUniform
    from .multi_optimizer import HyperMultiOptimizer as HyperMultiOptimizer
    from .nodeops import BitSetInt as BitSetInt
    from .nodeops import NodeOpsBitSetInt as NodeOpsBitSetInt
    from .nodeops import NodeOpsFrozenset as NodeOpsFrozenset
    from .nodeops import NodeOpsSSA as NodeOpsSSA
    from .nodeops import get_nodeops as get_nodeops
    from .partition import PartitionTreeBuilder as PartitionTreeBuilder
    from .pathfinders.basic import PathOptimizer as PathOptimizer
    from .pathfinders.basic import edge_path_to_linear as edge_path_to_linear
    from .pathfinders.basic import edge_path_to_ssa as edge_path_to_ssa
    from .pathfinders.basic import linear_to_ssa as linear_to_ssa
    from .pathfinders.basic import optimize_simplify as optimize_simplify
    from .pathfinders.basic import ssa_to_linear as ssa_to_linear
    from .pathfinders.compressed_greedy import GreedyCompressed as GreedyCompressed
    from .pathfinders.compressed_greedy import GreedySpan as GreedySpan
    from .pathfinders.edgesort import EdgeSortOptimizer as EdgeSortOptimizer
    from .pathfinders.igraph import (
        igraph_subgraph_find_membership as igraph_subgraph_find_membership,
    )
    from .pathfinders.kahypar import (
        kahypar_subgraph_find_membership as kahypar_subgraph_find_membership,
    )
    from .pathfinders.random import RandomOptimizer as RandomOptimizer
    from .pathfinders.solvers import FlowCutterOptimizer as FlowCutterOptimizer
    from .pathfinders.solvers import QuickBBOptimizer as QuickBBOptimizer
    from .pathfinders.solvers import optimize_flowcutter as optimize_flowcutter
    from .pathfinders.solvers import optimize_quickbb as optimize_quickbb
    from .planner import ContractionPlan as ContractionPlan
    from .planner import SlicingConfig as SlicingConfig
    from .planner import plan_greedy as plan_greedy
    from .reconfigure import AutoHQOptimizer as AutoHQOptimizer
    from .reconfigure import AutoOptimizer as AutoOptimizer
    from .reconfigure import auto_hq_optimize as auto_hq_optimize
    from .reconfigure import auto_optimize as auto_optimize
    from .reconfigure import estimate_optimal_hardness as estimate_optimal_hardness
    from .reconfigure import find_path as find_path
    from .reconfigure import greedy_optimize as greedy_optimize
    from .reconfigure import hyper_compressed_optimize as hyper_compressed_optimize
    from .reconfigure import hyper_optimize as hyper_optimize
    from .reconfigure import optimal_optimize as optimal_optimize
    from .reconfigure import optimal_outer_optimize as optimal_outer_optimize
    from .reconfigure import preset_to_optimizer as preset_to_optimizer
    from .reconfigure import random_greedy_optimize as random_greedy_optimize
    from .reconfigure import register_preset as register_preset
    from .reusable import (
        ReusableHyperCompressedOptimizer as ReusableHyperCompressedOptimizer,
    )
    from .reusable import ReusableHyperMultiOptimizer as ReusableHyperMultiOptimizer
    from .reusable import ReusableHyperOptimizer as ReusableHyperOptimizer
    from .reusable import ReusableRandomGreedyOptimizer as ReusableRandomGreedyOptimizer
    from .search import RandomGreedyOptimizer as RandomGreedyOptimizer
    from .search import (
        optimize_random_greedy_track_flops as optimize_random_greedy_track_flops,
    )
    from .slicing import SliceFinder as SliceFinder
    from .tree import ContractionTree as ContractionTree
    from .tree import SliceInfo as SliceInfo
    from .tree import TreeStats as TreeStats
    from .tree import get_slice_strides as get_slice_strides
    from .utils import get_symbol as get_symbol
    from .utils import get_symbol_map as get_symbol_map
    from .visualization.plot import plot_contractions as plot_contractions
    from .visualization.plot import plot_contractions_alt as plot_contractions_alt
    from .visualization.plot import plot_hypergraph as plot_hypergraph
    from .visualization.plot import plot_parameters_parallel as plot_parameters_parallel
    from .visualization.plot import plot_scatter as plot_scatter
    from .visualization.plot import plot_scatter_alt as plot_scatter_alt
    from .visualization.plot import plot_slicings as plot_slicings
    from .visualization.plot import plot_slicings_alt as plot_slicings_alt
    from .visualization.plot import plot_tree as plot_tree
    from .visualization.plot import plot_tree_circuit as plot_tree_circuit
    from .visualization.plot import plot_tree_flat as plot_tree_flat
    from .visualization.plot import plot_tree_ring as plot_tree_ring
    from .visualization.plot import plot_tree_rubberband as plot_tree_rubberband
    from .visualization.plot import plot_tree_span as plot_tree_span
    from .visualization.plot import plot_tree_tent as plot_tree_tent
    from .visualization.plot import plot_trials as plot_trials
    from .visualization.plot import plot_trials_alt as plot_trials_alt

# Optimizer bases may import opt_einsum, which loads NumPy.
_EXPORT_MODULES = {
    "AutoOptimizer": ".reconfigure",
    "AutoHQOptimizer": ".reconfigure",
    "auto_optimize": ".reconfigure",
    "auto_hq_optimize": ".reconfigure",
    "BadTrial": ".hyper",
    "BitSetInt": ".nodeops",
    "ComboObjective": ".cost",
    "ComputeScore": ".hyper",
    "ContractionCosts": ".cost",
    "ContractionPlan": ".planner",
    "ContractionProblem": ".graph",
    "ContractionProcessor": ".greedy",
    "ContractionTree": ".tree",
    "ContractionTreeMulti": ".multi",
    "HyperMultiOptimizer": ".multi_optimizer",
    "MultiObjective": ".multi_cost",
    "MultiObjectiveDense": ".multi_cost",
    "MultiObjectiveLinear": ".multi_cost",
    "MultiObjectiveUniform": ".multi_cost",
    "ExactObjective": ".cost",
    "FlopsObjective": ".cost",
    "GreedyOptimizer": ".greedy",
    "HyperGraph": ".hypergraph",
    "HyperOptimizer": ".hyper",
    "HyperCompressedOptimizer": ".hyper",
    "ContractionTreeCompressed": ".compressed_tree",
    "GreedyCompressed": ".pathfinders.compressed_greedy",
    "GreedySpan": ".pathfinders.compressed_greedy",
    "ReusableHyperOptimizer": ".reusable",
    "ReusableHyperMultiOptimizer": ".reusable",
    "ReusableRandomGreedyOptimizer": ".reusable",
    "ReusableHyperCompressedOptimizer": ".reusable",
    "hash_contraction": ".hashing",
    "LHSRandomSpace": ".hyper",
    "LineGraph": ".hypergraph",
    "LimitObjective": ".cost",
    "NodeOpsBitSetInt": ".nodeops",
    "NodeOpsFrozenset": ".nodeops",
    "NodeOpsSSA": ".nodeops",
    "Objective": ".cost",
    "OptimalOptimizer": ".greedy",
    "RandomOptLib": ".hyper",
    "HyperOptLib": ".hyper",
    "register_hyper_optlib": ".hyper",
    "RandomGreedyOptimizer": ".search",
    "RandomSampler": ".hyper",
    "RandomSpace": ".hyper",
    "SizeObjective": ".cost",
    "SliceFinder": ".slicing",
    "SliceInfo": ".tree",
    "SlicingConfig": ".planner",
    "TreeStats": ".tree",
    "WriteObjective": ".cost",
    "calc_edge_weight": ".hypergraph",
    "calc_edge_weight_float": ".hypergraph",
    "calc_node_weight": ".hypergraph",
    "calc_node_weight_float": ".hypergraph",
    "dict_affine_renorm": ".hypergraph",
    "estimate_optimal_hardness": ".reconfigure",
    "find_path": ".reconfigure",
    "plot_tree": ".visualization.plot",
    "plot_tree_ring": ".visualization.plot",
    "plot_tree_tent": ".visualization.plot",
    "plot_tree_span": ".visualization.plot",
    "plot_hypergraph": ".visualization.plot",
    "plot_tree_rubberband": ".visualization.plot",
    "plot_tree_flat": ".visualization.plot",
    "plot_tree_circuit": ".visualization.plot",
    "plot_trials_alt": ".visualization.plot",
    "plot_scatter": ".visualization.plot",
    "plot_trials": ".visualization.plot",
    "plot_scatter_alt": ".visualization.plot",
    "plot_parameters_parallel": ".visualization.plot",
    "plot_contractions": ".visualization.plot",
    "plot_contractions_alt": ".visualization.plot",
    "plot_slicings": ".visualization.plot",
    "plot_slicings_alt": ".visualization.plot",
    "edge_path_to_linear": ".pathfinders.basic",
    "edge_path_to_ssa": ".pathfinders.basic",
    "linear_to_ssa": ".pathfinders.basic",
    "ssa_to_linear": ".pathfinders.basic",
    "PathOptimizer": ".pathfinders.basic",
    "optimize_simplify": ".pathfinders.basic",
    "get_symbol": ".utils",
    "get_symbol_map": ".utils",
    "greedy_optimize": ".reconfigure",
    "optimal_optimize": ".reconfigure",
    "optimal_outer_optimize": ".reconfigure",
    "optimize_flowcutter": ".pathfinders.solvers",
    "optimize_quickbb": ".pathfinders.solvers",
    "UniformOptimizer": ".hyper",
    "hyper_optimize": ".reconfigure",
    "hyper_compressed_optimize": ".reconfigure",
    "array_contract_path": ".interface",
    "array_contract_tree": ".interface",
    "einsum_tree": ".interface",
    "find_tree": ".interface",
    "register_preset": ".reconfigure",
    "preset_to_optimizer": ".reconfigure",
    "random_greedy_optimize": ".reconfigure",
    "get_hypergraph": ".hypergraph",
    "get_hyper_constants": ".hyper",
    "get_hyper_space": ".hyper",
    "get_nodeops": ".nodeops",
    "get_optimize_optimal": ".greedy",
    "get_score_fn": ".cost",
    "get_slice_strides": ".tree",
    "greedy_ssa_path": ".greedy",
    "optimize_greedy": ".greedy",
    "optimize_optimal": ".greedy",
    "optimize_random_greedy_track_flops": ".search",
    "parse_minimize_for_optimal": ".greedy",
    "plan_greedy": ".planner",
    "trial_greedy": ".hyper",
    "igraph_subgraph_find_membership": ".pathfinders.igraph",
    "kahypar_subgraph_find_membership": ".pathfinders.kahypar",
    "list_hyper_functions": ".hyper",
    "register_hyper_function": ".hyper",
    "FlowCutterOptimizer": ".pathfinders.solvers",
    "QuickBBOptimizer": ".pathfinders.solvers",
    "PartitionTreeBuilder": ".partition",
    "RandomOptimizer": ".pathfinders.random",
    "EdgeSortOptimizer": ".pathfinders.edgesort",
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
