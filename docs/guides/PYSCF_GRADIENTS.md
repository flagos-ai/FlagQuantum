# Check RHF forces and optimize an H2 bond

Install the optional chemistry-pyscf extra. The geometry uses angstroms and
the returned gradient is the derivative of total energy in hartree per Bohr.
Negate it to obtain nuclear forces.

```python
from flagquantum.ecosystem.chemistry.pyscf import rhf_energy_gradient

energy, gradient = rhf_energy_gradient([("H", (0, 0, 0)), ("H", (0, 0, 0.74))])
print(round(energy, 7), round(gradient[1, 2].item(), 7))
# -1.1167593 0.0276796
```

Run the [bond scan](../../examples/algorithms/h2_bond_optimization.py) with
`python -m examples.algorithms.h2_bond_optimization`. It brackets a minimum
between 0.5 and 1 angstrom and bisects until the absolute derivative is below
1e-6 Ha/Bohr. For RHF/STO-3G the example converges near 0.71223 angstrom.
The method reports closed-shell PySCF derivatives on CPU. It does not
differentiate through the quantum circuit, integrate VQE response terms,
or optimize general polyatomic geometries.

To check a frozen-core calculation, select orbitals 1 and 2 and freeze orbital
0 for LiH at 1.6 angstrom in STO-3G. Compare the two-electron sector with a
PySCF CASCI(2,2) calculation in the same canonical orbital order. Include
nuclear repulsion and the frozen-core shift exactly once. The integration
test performs this comparison and two-step central differences for H2.
