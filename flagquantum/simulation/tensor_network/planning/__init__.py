"""Native, Torch-free tensor-network planning core.

Phases 1, 2A, 2B, and 3 mirror cotengra 0.8.3 for pure-Python greedy,
random-greedy, serial greedy hyper-optimization, optimal dynamic programming,
tree accounting, slicing, subtree reconfiguration, and slice-and-reconfigure.
Compressed trees model costs and path ordering without allocating tensors.
"""

from .compressed_tree import ContractionTreeCompressed
from .cost import (
    ComboObjective,
    ContractionCosts,
    ExactObjective,
    FlopsObjective,
    LimitObjective,
    Objective,
    SizeObjective,
    WriteObjective,
    get_score_fn,
)
from .graph import ContractionProblem
from .greedy import (
    ContractionProcessor,
    GreedyOptimizer,
    OptimalOptimizer,
    get_optimize_optimal,
    greedy_ssa_path,
    optimize_greedy,
    optimize_optimal,
    parse_minimize_for_optimal,
)
from .hashing import hash_contraction
from .hyper import (
    BadTrial,
    ComputeScore,
    HyperCompressedOptimizer,
    HyperOptimizer,
    HyperOptLib,
    LHSRandomSpace,
    RandomOptLib,
    RandomSampler,
    RandomSpace,
    UniformOptimizer,
    get_hyper_constants,
    get_hyper_space,
    list_hyper_functions,
    register_hyper_function,
    register_hyper_optlib,
    trial_greedy,
)
from .hypergraph import (
    HyperGraph,
    LineGraph,
    calc_edge_weight,
    calc_edge_weight_float,
    calc_node_weight,
    calc_node_weight_float,
    dict_affine_renorm,
    get_hypergraph,
)
from .interface import array_contract_path, array_contract_tree, einsum_tree, find_tree
from .multi import ContractionTreeMulti
from .multi_cost import (
    MultiObjective,
    MultiObjectiveDense,
    MultiObjectiveLinear,
    MultiObjectiveUniform,
)
from .multi_optimizer import HyperMultiOptimizer
from .nodeops import (
    BitSetInt,
    NodeOpsBitSetInt,
    NodeOpsFrozenset,
    NodeOpsSSA,
    get_nodeops,
)
from .partition import PartitionTreeBuilder
from .path_basic import (
    PathOptimizer,
    edge_path_to_linear,
    edge_path_to_ssa,
    linear_to_ssa,
    optimize_simplify,
    ssa_to_linear,
)
from .path_compressed_greedy import GreedyCompressed, GreedySpan
from .path_edgesort import EdgeSortOptimizer
from .path_igraph import igraph_subgraph_find_membership
from .path_kahypar import kahypar_subgraph_find_membership
from .path_random import RandomOptimizer
from .path_solvers import (
    FlowCutterOptimizer,
    QuickBBOptimizer,
    optimize_flowcutter,
    optimize_quickbb,
)
from .planner import ContractionPlan, SlicingConfig, plan_greedy
from .reconfigure import (
    AutoHQOptimizer,
    AutoOptimizer,
    auto_hq_optimize,
    auto_optimize,
    estimate_optimal_hardness,
    find_path,
    greedy_optimize,
    hyper_compressed_optimize,
    hyper_optimize,
    optimal_optimize,
    optimal_outer_optimize,
    preset_to_optimizer,
    random_greedy_optimize,
    register_preset,
)
from .reusable import (
    ReusableHyperCompressedOptimizer,
    ReusableHyperMultiOptimizer,
    ReusableHyperOptimizer,
    ReusableRandomGreedyOptimizer,
)
from .search import (
    RandomGreedyOptimizer,
    optimize_random_greedy_track_flops,
)
from .slicing import SliceFinder
from .tree import (
    ContractionTree,
    SliceInfo,
    TreeStats,
    get_slice_strides,
)
from .utils import get_symbol, get_symbol_map

__all__ = [
    "AutoOptimizer",
    "AutoHQOptimizer",
    "auto_optimize",
    "auto_hq_optimize",
    "BadTrial",
    "BitSetInt",
    "ComboObjective",
    "ComputeScore",
    "ContractionCosts",
    "ContractionPlan",
    "ContractionProblem",
    "ContractionProcessor",
    "ContractionTree",
    "ContractionTreeMulti",
    "HyperMultiOptimizer",
    "MultiObjective",
    "MultiObjectiveDense",
    "MultiObjectiveLinear",
    "MultiObjectiveUniform",
    "ExactObjective",
    "FlopsObjective",
    "GreedyOptimizer",
    "HyperGraph",
    "HyperOptimizer",
    "HyperCompressedOptimizer",
    "ContractionTreeCompressed",
    "GreedyCompressed",
    "GreedySpan",
    "ReusableHyperOptimizer",
    "ReusableHyperMultiOptimizer",
    "ReusableRandomGreedyOptimizer",
    "ReusableHyperCompressedOptimizer",
    "hash_contraction",
    "LHSRandomSpace",
    "LineGraph",
    "LimitObjective",
    "NodeOpsBitSetInt",
    "NodeOpsFrozenset",
    "NodeOpsSSA",
    "Objective",
    "OptimalOptimizer",
    "RandomOptLib",
    "HyperOptLib",
    "register_hyper_optlib",
    "RandomGreedyOptimizer",
    "RandomSampler",
    "RandomSpace",
    "SizeObjective",
    "SliceFinder",
    "SliceInfo",
    "SlicingConfig",
    "TreeStats",
    "WriteObjective",
    "calc_edge_weight",
    "calc_edge_weight_float",
    "calc_node_weight",
    "calc_node_weight_float",
    "dict_affine_renorm",
    "estimate_optimal_hardness",
    "find_path",
    "edge_path_to_linear",
    "edge_path_to_ssa",
    "linear_to_ssa",
    "ssa_to_linear",
    "PathOptimizer",
    "optimize_simplify",
    "get_symbol",
    "get_symbol_map",
    "greedy_optimize",
    "optimal_optimize",
    "optimal_outer_optimize",
    "optimize_flowcutter",
    "optimize_quickbb",
    "UniformOptimizer",
    "hyper_optimize",
    "hyper_compressed_optimize",
    "array_contract_path",
    "array_contract_tree",
    "einsum_tree",
    "find_tree",
    "register_preset",
    "preset_to_optimizer",
    "random_greedy_optimize",
    "get_hypergraph",
    "get_hyper_constants",
    "get_hyper_space",
    "get_nodeops",
    "get_optimize_optimal",
    "get_score_fn",
    "get_slice_strides",
    "greedy_ssa_path",
    "optimize_greedy",
    "optimize_optimal",
    "optimize_random_greedy_track_flops",
    "parse_minimize_for_optimal",
    "plan_greedy",
    "trial_greedy",
    "igraph_subgraph_find_membership",
    "kahypar_subgraph_find_membership",
    "list_hyper_functions",
    "register_hyper_function",
    "FlowCutterOptimizer",
    "QuickBBOptimizer",
    "PartitionTreeBuilder",
    "RandomOptimizer",
    "EdgeSortOptimizer",
]
