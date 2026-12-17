"""Draw three views of one controlled SELECT without constructing a dense matrix."""

from flagquantum.algorithms.chemistry.sparse.controlled_select import ControlledSelect
from flagquantum.dynamic import DynamicCircuit

op = ControlledSelect(
    control=0,
    sign=1,
    p=(2,),
    q=(3,),
    spin=4,
    target=(5, 6, 7, 8),
    workspace=(9, 10, 11),
    classical_bits=(0, 1),
)
circuit = DynamicCircuit(12)
circuit.append(op)

if __name__ == "__main__":
    for level in ("component", "register", "primitive"):
        figure = circuit.draw(format="latex", level=level, gates_per_panel=38)
        figure.save_source(f"select-{level}.tex")
