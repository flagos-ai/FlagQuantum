# Third-party licenses and provenance

Use this index to trace adapted code and bundled native components to their
upstream sources. Links point to the license texts maintained with the code.
The source records describe representative adaptations and pinned inputs.
File headers and source locks provide finer detail.

| Component | Use in FlagQuantum | License | Source record |
| --- | --- | --- | --- |
| OpenFermion | Fermion encoding, preparation and factorization | [Apache-2.0](openfermion/LICENSE) · [Notices](openfermion/NOTICE) | [OpenFermion](openfermion/PROVENANCE.toml) |
| Qualtran and Kickmix | Resource models and reversible circuits | [Apache-2.0](../LICENSE) · [Attribution](../NOTICE) | [Qualtran](qualtran/PROVENANCE.toml) |
| Qiskit | Static compiler adaptations and bundled Rust crates | [Apache-2.0](../tools/reference/native_pipeline/vendor/qiskit/LICENSE.txt) · [Attribution](../NOTICE) | [Qiskit](qiskit/PROVENANCE.toml) |
| PyMatching | Sparse blossom decoder | [Apache-2.0](../flagquantum/qec/decoders/csrc/vendor/pymatching-2.4.0/LICENSE) | [PyMatching](pymatching/PROVENANCE.toml) |
| Stim | Stabilizer sampler | [Apache-2.0](../flagquantum/simulation/stabilizer/csrc/vendor/stim-1.16.0/LICENSE) | [Stim](stim/PROVENANCE.toml) |
| mimalloc and Rust bindings | Allocator for the native pipeline wheel build | [MIT](../tools/reference/native_pipeline/LICENSE-mimalloc.txt) | [mimalloc](mimalloc/PROVENANCE.toml) |

Drawing assets carry [TeX licenses](../flagquantum/drawer/tex/licenses/) and
[other asset licenses](../flagquantum/drawer/_assets/licenses/). Separately
installed dependencies are listed in [pyproject.toml](../pyproject.toml).
The Qiskit entry covers the compiler sources independently of the optional
Python integration.

## Adding or updating a component

1. Preserve upstream license and notice files. Check [wheel metadata](../pyproject.toml)
   and the [source manifest](../MANIFEST.in) for the applicable distribution.
2. Add a row and a `<component>/PROVENANCE.toml` record. Include the upstream
   repository, pinned revision or lockfile, license identifier, local source
   paths and changes. Use repository-relative paths for `license_file` and
   `sources`. Keep the existing vendor lock as the authority for source pins.
3. Run `python -m pytest -q tests/unit/test_third_party_provenance.py` from
   the repository root. Review license terms and attribution separately.
