# ExcitationPropagation

ExcitationPropagation is a Rust library with Python bindings for simulating fermionic excitation circuits by propagating operators.
It transforms a Hamiltonian through the circuit in the Heisenberg picture and evaluates its expectation with respect to a reference determinant.
Weight truncation, coefficient truncation, and dooming control the growth of the number of terms.

The library provides:

- Numeric propagation with concrete excitation angles and symbolic propagation with expressions that can be evaluated for different parameter values.
- Four operator bases: Ternary, Quinary, GN, and GZ, with conversion between them.
- Hamiltonian construction from molecular integrals or explicit operator strings.
- Structural dooming and configuration-interaction (CI) dooming to truncate terms that cannot contribute to the requested expectation.
- Parallel propagation on multiple CPU threads for systems with up to 256 spin orbitals.

## Benchmarks

![Absolute energy error versus peak number of terms for RuO₂ with 90 fermionic double excitations.](assets/benchmarks/RuO2_nd90.png)

Absolute energy error versus peak number of terms during Excitation Propagation in the Ternary (a), Quinary (b), GN (c), and GZ (d) bases, compared with Majorana Propagation for RuO₂ with 90 fermionic double excitations at fixed angles.
Numbers inside the data points indicate the structural truncation thresholds.
Each line connects results obtained with different thresholds for the same truncation strategy.
The color shades distinguish propagation without dooming, with structural dooming, and with CI-dooming.
Energy errors are in Hartree.

## Installation

Use Python 3.8 or newer.
Install the [Rust programming language](https://rust-lang.org/tools/install/) before installing the package with pip or building it from source.
The Rust toolchain must support edition 2024, and `rustc` and `cargo` must be available on your `PATH`.

The package is published on PyPI as `excitationpropagation`:

```bash
python -m pip install excitationpropagation
```

The Python import name is `excitationpropagation`, as used in the examples below.

### Building from source

Run the following commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'maturin>=1.13,<2.0' numpy
maturin develop --release
```

## Operator bases

Select the operator basis when constructing terms:

| Basis | Operator strings |
| --- | --- |
| `Basis.Ternary` | Ordered strings of G and C operators |
| `Basis.Quinary` | An optional G operator followed by an optional C operator |
| `Basis.GN` | An optional G operator followed by N operators |
| `Basis.GZ` | An optional G operator followed by Z operators |

An operator string is an ordered multiplication of G, C, N, or Z operators.
Its string length is the number of operators, and its G-length, C-length, N-length, or Z-length counts operators of the specified kind.
For example, `G₁ C₁ C₂` has string length 3, G-length 1, and C-length 2.
Lengths count operators, while weights count their spin-orbital indices according to the selected weight definition.
A term combines a numeric or symbolic coefficient with an operator string.

`terms.to_basis(target)` transforms between bases.
Propagation uses the basis recorded in `terms.basis`.

Numeric and symbolic terms support conversion between all four bases, within the target's spin-orbital and coefficient-type limits.
Conversion preserves the represented operator without applying a coefficient threshold, up to floating-point rounding.
Symbolic conversion also preserves trig expressions and parameter indices.
It can increase the number of terms exponentially when e.g. switching between the ternary representation and the GN-basis.
All bases support at most 256 spin orbitals and select 1 through 4 words from the declared number of spin orbitals.
GN and GZ support `c64` and `f64` coefficients, while ternary and quinary also support `f32`.

### Inspecting terms

Both numeric and symbolic terms can be indexed or iterated to obtain independent term snapshots.
Numeric snapshots expose `operators` and `coefficient`, and symbolic snapshots expose `operators` and `expressions`.
An empty operator list represents the identity.
The iteration order can change after propagation or conversion, so indices are not persistent identifiers.
Indexing and iteration copy term data, so their cost grows with the number of terms.

## Hamiltonian construction

### From molecular integrals

`from_integrals(one_mo, two_mo, basis=...)` constructs a numeric Hamiltonian from spatial integrals.
`symbolic_from_integrals(one_mo, two_mo, basis=...)` constructs the same Hamiltonian with symbolic coefficients.
The arrays have shapes `(n, n)` and `(n, n, n, n)`, with spatial-orbital indices.
Each spatial orbital corresponds to 2 spin orbitals, so these arrays define a Hamiltonian over `2*n` spin orbitals.
Spin-orbital indices use two blocks of `n` spin orbitals, with spin 0 before spin 1.

All Rust code and Python APIs, including the active-space tracing helpers, use the following two-electron integral index order:

$$
h_{pqrs} = \iint \phi_p^\ast(r_1) \phi_q^\ast(r_2) \frac{1}{|r_1 - r_2|} \phi_r(r_2) \phi_s(r_1)  \mathrm{d}r_1 \mathrm{d}r_2.
$$

The array entry `two_mo[p,q,r,s]` is `h_pqrs`, equal to `(ps|qr)` in chemist notation.
Indices `p,s` share one electron coordinate and spin label, and `q,r` share the other.
Convert PySCF two-electron integrals `eri[p,q,r,s] = (pq|rs)` into the constructor’s required array `two_mo[p,q,r,s] = (ps|qr)` using `two_mo = eri.transpose(0, 2, 3, 1)`.

`from_integrals_uhf` accepts separate one-electron blocks for each spin and the `00`, `01`, and `11` two-electron blocks.
`symbolic_from_integrals_uhf` constructs symbolic terms from the same inputs.
Each block uses the integral index order above.
In the mixed block, the `p,s` indices belong to spin 0 and `q,r` belong to spin 1.
The active-space tracing helpers also accept and return `two_mo[p,q,r,s] = (ps|qr)`, so pass their output directly to the Hamiltonian constructors.

### From explicit operators

Use `Operator.g(sign, lower, upper)`, `Operator.c(sign, lower, upper)`, `Operator.n(index)`, and `Operator.z(index)` to create individual operators.
`numeric_from_ops` and `symbolic_from_ops` construct terms from lists of operator strings and require disjoint spin-orbital indices within each string.
These constructors can represent a Hamiltonian or another observable, such as a number operator.
N and Z operators are converted to G and C operator strings during construction, which can increase the number of intermediate strings exponentially with the number of N operators.

The following example constructs the number operator for spin orbital 0:

```python
import excitationpropagation as ep

# Construct the number operator for spin orbital 0 in the GZ basis.
terms = ep.numeric_from_ops([[ep.Operator.n(0)]], basis=ep.Basis.GZ, n_spin_orbitals=2)
```

The declared number of spin orbitals stays fixed during propagation, and all excitation and future-generator indices must be below it.

## Numeric propagation

Numeric propagation evaluates trig_functions immediately at the supplied angles and stores numeric coefficients.
`terms.propagate(...)` updates the terms in place, using the basis recorded in `terms.basis`.
Angles are in radians.
Continue the example above by propagating the number operator through a single excitation:

```python
# Define an excitation between spin orbitals 0 and 1.
excitation = ep.Operator.g(sign=-1, lower=[1], upper=[0])

# Propagate the operator with an angle of 0.3 radians.
angle = 0.3
terms.propagate(excitation, param_value=angle)
```

Schrödinger propagation applies excitations to the reference state in forward circuit order.
Heisenberg propagation applies the corresponding transformations to the Hamiltonian in reverse circuit order.
See [Dooming and truncation](#dooming-and-truncation) for the optional controls that limit the number of terms.

Set `EP_PROPAGATION_CHUNK_SIZE` to a positive integer to control the maximum number of input terms processed before worker results are merged during numeric propagation.
The default is 20,000,000 input terms per chunk.
Smaller chunks can reduce temporary memory use but require more merge operations.
This setting does not truncate terms or limit the final number of terms.

## Symbolic propagation

Symbolic propagation preserves angle dependence in all four bases for later evaluation with a parameter vector.
Use the symbolic constructors and provide a distinct parameter index for each propagation step:

```python
import excitationpropagation as ep

# Construct the number operator for spin orbital 0 with symbolic coefficients.
symbolic_terms = ep.symbolic_from_ops(
    [[ep.Operator.n(0)]],
    basis=ep.Basis.Ternary,
    n_spin_orbitals=2,
)

# Define an excitation between spin orbitals 0 and 1.
excitation = ep.Operator.g(sign=-1, lower=[1], upper=[0])

# Save the angle dependence using parameter index 0.
symbolic_terms.propagate(excitation, param_idx=0)

# Evaluate the symbolic expressions at an angle of 0.3 radians.
evaluated_terms = symbolic_terms.evaluate([0.3])
```

`NumericTerms.to_symbolic()` creates constant symbolic expressions in the numeric terms' basis.
`SymbolicTerms.evaluate(parameters)` evaluates every expression and returns numeric terms in the same basis.
Each symbolic expression has a `prefactor` and a list of `trig_functions` with `kind` and parameter index `idx`.
The kinds `C1`, `C2`, `S1`, and `S2` mean `cos(theta) - 1`, `cos(2*theta) - 1`, `sin(theta)`, and `sin(2*theta)`, respectively.
An empty trig_function list represents a constant expression.

## Energy evaluation

`hf_energy(terms, mo_occ, core_constant=0.0)` evaluates numeric terms with respect to a reference determinant in any of the four bases.
`mo_occ` contains one occupation, 0 or 1, for each spin orbital, in the same index order used to construct the terms.
For a propagated Hamiltonian, the returned value is the circuit energy.
For another observable, it is that observable's expectation value.
The optional `core_constant` adds a constant energy shift, such as nuclear repulsion or a frozen-core contribution.
Energies and constant energy shifts are in Hartree.

For the propagated number operator from the numeric example above:

```python
import math

# Evaluate the expectation for the reference occupations [1, 0].
occupation = ep.hf_energy(terms, mo_occ=[1, 0])

# Check the expected occupation after propagation.
assert abs(occupation - math.cos(angle) ** 2) < 1e-12

# Display the occupation, approximately 0.912668.
print(occupation)
```

`calc_energy(symbolic_terms, parameters, mo_occ, core_constant=0.0)` evaluates symbolic terms at the supplied parameter values and computes the expectation for the same reference occupations.
It gives the same result as evaluating the symbolic terms first and then calling `hf_energy`:

```python
# Compute the expectation from the numeric terms evaluated in the symbolic example.
occupation_from_evaluated_terms = ep.hf_energy(evaluated_terms, mo_occ=[1, 0])

# Evaluate the same expectation directly from the symbolic terms.
occupation_from_symbolic_terms = ep.calc_energy(symbolic_terms, [0.3], [1, 0])
```

`hf_energy_with_cancellation(terms, mo_occ, core_constant=0.0)` returns `(energy, absolute_contribution_sum)`.
The second value sums the absolute electronic term contributions before cancellation and excludes `core_constant`.

See the [numeric propagation example](examples/numeric_propagation.ipynb), [symbolic propagation example](examples/symbolic_propagation.ipynb), and [C₂H₄ molecular example](examples/c2h4.ipynb) for notebooks with saved outputs.
Matching Python scripts are available in [`examples/`](examples/).

## Dooming and truncation

`doom_mode` selects a member of `DoomMode`:

| Mode | Behavior |
| --- | --- |
| `Off` | Keep terms without dooming checks |
| `Dooming` | Remove provably irrelevant terms using basis-specific structural checks |
| `CIDooming` | Apply exact determinant reachability checks with the applicable structural checks |
| `CIDoomingCoeff` | Like `CIDooming`, but uses only determinants whose amplitude magnitude is at least `ci_coeff_tol` after each Schrödinger propagation step |

Every enabled mode checks terms from propagation branches or the resulting terms and sweeps the stored set for the current remaining generators.
Symbolic propagation supports `Off`, `Dooming`, and parameter-independent `CIDooming` in all four bases.
`CIDoomingCoeff` is available for numeric propagation in all four bases.
It requires a CI space constructed with the matching numeric parameters.
Dooming requires `future_generators` and `occupied_orbitals`.
Pass G operators created with `Operator.g(sign=-1, lower=..., upper=...)` in both `generators` and `future_generators`.
For excitation generators, `lower` contains the virtual creation indices and `upper` contains the occupied annihilation indices.

Create exact CI data with `CiSpace.from_excitations(generators, occupied_orbitals)`.
This computes reachable determinants without allocating amplitudes.
Create coefficient-based CI data with `CiSpace.from_excitations_with_parameters(generators, occupied_orbitals, parameters, ci_coeff_tol=...)`.
This combines and truncates amplitudes after each Schrödinger propagation step, saves the determinants after truncation, and discards all amplitudes when construction ends.
Both constructors return the same determinant-only `CiSpace` type, shared by every basis.
CI construction selects the smallest word count from 1 through 4 that fits all generator and reference indices, with 1 word for empty inputs.
CI dooming requires this word count to match the term representation and rejects mismatches before propagation.
Pass the result as `ci_space` to `terms.propagate(...)` with the matching dooming mode.
Construction computes all configured Schrödinger propagation steps and checks `max_strings` immediately.
`ci.sizes()` reports the determinant count after every step, starting with the reference at zero steps.
When using CI-dooming for a circuit with `N` excitations, after `j` Heisenberg propagation steps the CI checks use reference-state data after `N - j` Schrödinger propagation steps.
Zero Schrödinger propagation steps refers to the initial reference state.

Numeric and symbolic propagation accept `TruncationModeGc`, `TruncationModeGn`, or `TruncationModeGz` as `truncation`, matching the stored basis.
These modes truncate based on operator weight.
Truncation measures depend on the representation, so equal cutoffs across bases can produce different results.
Numeric propagation also accepts a `CoefficientTruncationMode` as `coeff_truncation` in every basis, independent of the weight truncation mode.
It truncates each propagation branch whose coefficient magnitude is at most a threshold, before matching operator strings are combined.

- `Flat(tol)` uses `tol` for every term.
- `GWeightScaled(tol)` uses `tol * 2**(g_weight - 1)`, or `tol` for terms without a G operator.
- `TotalWeightScaled(tol)` uses `tol * 2**(g_weight - 1 + diagonal_weight)`, where the diagonal weight is the C weight in ternary and quinary bases, the N weight in GN, and the Z weight in GZ.

The default `Flat(0.0)` truncates only propagation branches with an exactly zero coefficient.
Symbolic propagation accepts the same `CoefficientTruncationMode` values as `coeff_truncation`.
It checks the numeric prefactor of each new contribution to an existing trig expression, before matching contributions are combined.
For an existing expression `c * f(parameters)` and a propagation branch with prefactor `a` and new trig_function `g(parameters)`, the checked prefactor is `c * a` and the resulting contribution is `c * a * f(parameters) * g(parameters)`.
No angles are evaluated for this check, so symbolic and numeric coefficient truncation can keep different branches at a particular parameter vector.
Surviving contributions are combined without another coefficient threshold, so cancellation can leave a prefactor below the selected threshold.
The default is `CoefficientTruncationMode.Flat(0.0)`.
For example:

```python
# Truncate new symbolic contributions using the G and C, N, or Z weights.
symbolic_terms.propagate(
    excitation,
    param_idx=1,
    coeff_truncation=ep.CoefficientTruncationMode.TotalWeightScaled(1e-8),
)
```

## C2H4 molecular example

Install the optional example dependencies in the Python virtual environment and run:

```bash
source .venv/bin/activate
.venv/bin/maturin develop --release --extras examples
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=4 .venv/bin/python examples/c2h4.py
```

Set `OMP_NUM_THREADS` to choose the number of OpenMP threads used by PySCF.
Set `OPENBLAS_NUM_THREADS` to choose the number of OpenBLAS threads used by NumPy.
Set `RAYON_NUM_THREADS` to choose the number of threads used by the propagation code.

The example uses PySCF to calculate the C2H4/STO-3G integrals and applies 10 fixed double excitations with hardcoded angles.
It freezes 6 untouched doubly occupied spatial orbitals and removes 3 untouched virtual spatial orbitals, leaving 4 electrons in 5 spatial orbitals.
Numeric propagation uses the Quinary basis without truncation, and TenCirChem-NG evaluates exactly the same ordered circuit at the same angles to yield a reference energy.
The propagation code applies inverse gates in reverse circuit order, so the propagation angles have the opposite sign compared to the circuit angles.
Both reported energies include nuclear repulsion and the frozen-core electronic energy.

Each Python script in [`examples/`](examples/) has a matching Jupyter notebook with saved outputs.
Open a notebook in a Jupyter-compatible editor, select the repository `.venv` as its Python kernel, and run the cells in order.
The notebooks show created operator strings, propagation counts, and intermediate results.
The [`C2H4 notebook`](examples/c2h4.ipynb) also shows the active-space tracing results and compares the propagated energy with TenCirChem-NG.

## Rust source layout

- `src/basis/ternary/`, `src/basis/quinary/`, `src/basis/gn/`, and `src/basis/gz/` contain each basis's strings and operations.
  `string.rs` defines complete strings, while `numeric.rs` and `symbolic.rs` define the corresponding terms and propagation procedures.
  Each basis's `propagation_core.rs` produces the single-string branches shared by numeric and symbolic propagation.
  `from_operator.rs`, `energy.rs`, `truncation.rs`, `ci.rs`, `statistics.rs`, and `algebra.rs` hold the corresponding operations where needed.
- Shared mathematical rules and G/C term infrastructure live in named files directly under `src/basis/`.
  These include `gc_canonical.rs`, `gc_algebra.rs`, `gc_term_tables.rs`, and `gc_operator_strings.rs`.
  Cross-basis conversion lives in `src/basis/conversion.rs`.
- Top-level files in `src/` hold common types and mechanisms, including `operator.rs`, `trig.rs`, `coefficient.rs`, and worker scheduling in `execution.rs`.
  `hamiltonian.rs` expands integrals into common operator contributions, and `energy.rs` provides shared energy accumulation.
  `truncation.rs` defines shared coefficient truncation and dooming modes.
- `src/ci/` contains common determinant construction, `CiSpace`, and determinant reachability helpers.
- `src/python/` provides bindings organized by API responsibility.
  Binding types and their methods are grouped in `types.rs` for shared types, `types_gc.rs` for GC types, and `types_gn_gz.rs` for GN/GZ types.
- Each source directory's unit tests and test-only helpers live in its own `tests/` subdirectory.

## Development

Each of the ternary, quinary, GN, and GZ bases has a separate numeric and symbolic propagation procedure.
These procedures share low-level algebra, expression helpers, concurrent execution tools, and immutable CI determinant data.
Runtime basis and coefficient selection happens at the Python boundary before processing terms.
Rust tests live in separate test modules.
Run correctness checks with:

```bash
PYO3_PYTHON="$PWD/.venv/bin/python" cargo test --no-default-features --lib
PYO3_PYTHON="$PWD/.venv/bin/python" .venv/bin/maturin develop
.venv/bin/python -m unittest discover -s tests -v
cargo fmt --check
.venv/bin/python -m ruff check excitationpropagation tests examples
.venv/bin/python -m ruff format --check excitationpropagation tests examples
```

Set `RAYON_NUM_THREADS` before starting Python to control Rust worker count.
Floating-point summation order can vary between worker counts, so compare energies with an appropriate tolerance.

The optional LiH regression test evaluates ten hardcoded parameter vectors, each containing all 92 UCCSD excitation angles.
It compares numeric Ternary and Quinary propagation with TenCirChem-NG's exact fixed-circuit energy, using exact CI dooming and zero coefficient truncation.
Install the `examples` dependencies and build the release extension before running:

```bash
EP_RUN_MOLECULAR_TESTS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=4 .venv/bin/python -m unittest discover -s tests -p test_lih_molecular.py -v
```

## Contact
Feel free to contact [David Melching](mailto:David.Melching@dlr.de) if you have any questions.

## Citation
If you use portions of this code please cite our [paper](https://arxiv.org/abs/2612.19244):
```bibtex
@article{SchultheisKaldenbach2026Classical,
      title={Classical Simulation of Fermionic Quantum Circuits using Excitation Propagation},
      url={https://arxiv.org/abs/2612.19244},
      DOI={10.48550/arXiv.2612.19244},
      publisher={arXiv},
      author={Schultheis, Erik and Kaldenbach, Thierry N.},
      year={2026}
}
```

## Acknowledgment
This project was made possible by the DLR Quantum Computing Initiative and the Federal Ministry for Research, Technology and Space  through the [project QuantiCoM](https://qci.dlr.de/quanticom).

## License

ExcitationPropagation is distributed under the [GNU General Public License, version 2](LICENSE.txt).
