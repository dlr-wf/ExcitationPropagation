"""Construct mixed operator strings and represent them in each basis."""

import excitationpropagation as ep

# Each spin orbital occurs at most once in this operator string.
operators = [
    ep.Operator.g(sign=-1, lower=[0], upper=[1]),
    ep.Operator.c(sign=-1, lower=[], upper=[2]),
    ep.Operator.n(index=3),
    ep.Operator.z(index=4),
]

# Construct numeric ternary terms from the mixed string and a number operator.
terms = ep.numeric_from_ops(
    [operators, [ep.Operator.n(3)]], basis=ep.Basis.Ternary, n_spin_orbitals=5
)
occupation = [1, 0, 1, 1, 0]

# Evaluate the reference expectation before conversion.
reference = ep.hf_energy(terms, occupation)
for basis in (ep.Basis.Ternary, ep.Basis.Quinary, ep.Basis.GN, ep.Basis.GZ):
    # Convert the operator to the selected basis and evaluate the same reference.
    converted = terms.to_basis(basis)
    value = ep.hf_energy(converted, occupation)

    # Check conversion preserves the expectation and report the operator-string count.
    assert abs(value - reference) < 1e-12
    print(f"{basis.name}: {converted.n_ops()} strings, expectation {value:.6f}")
