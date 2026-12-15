"""Compare exact CI dooming with weight and coefficient truncation."""

import excitationpropagation as ep

# Define the G excitation for propagation and CI construction.
excitation = ep.Operator.g(sign=-1, lower=[1], upper=[0])
generators = [excitation]

# Build exact CI determinants from the occupied reference spin orbital.
ci = ep.CiSpace.from_excitations(generators, [0])

# Show determinant counts starting with zero Schrödinger propagation steps.
print(f"Determinants after each Schrödinger propagation step: {ci.sizes()}")

# Construct the reference number operator and propagate without truncation or dooming.
untruncated = ep.numeric_from_ops([[ep.Operator.n(0)]], basis=ep.Basis.GZ, n_spin_orbitals=2)
untruncated.propagate(excitation, param_value=0.3)

# Construct the same number operator and propagate using exact CI dooming.
ci_doomed = ep.numeric_from_ops([[ep.Operator.n(0)]], basis=ep.Basis.GZ, n_spin_orbitals=2)
ci_doomed.propagate(
    excitation,
    param_value=0.3,
    doom_mode=ep.DoomMode.CIDooming,
    future_generators=[],
    occupied_orbitals=[0],
    ci_space=ci,
)

# Construct the same number operator and propagate with weight and coefficient truncation.
truncated = ep.numeric_from_ops([[ep.Operator.n(0)]], basis=ep.Basis.GZ, n_spin_orbitals=2)
truncated.propagate(
    excitation,
    param_value=0.3,
    truncation=ep.TruncationModeGz.GWeight(1),
    coeff_truncation=ep.CoefficientTruncationMode.Flat(0.05),
)

for label, terms in (
    ("untruncated", untruncated),
    ("exact CI dooming", ci_doomed),
    ("truncated", truncated),
):
    # Evaluate the expectation for the reference with spin orbital 0 occupied.
    print(f"{label}: expectation {ep.hf_energy(terms, [1, 0]):.8f}")

    # Compute the statistics once for the propagated terms.
    stats = terms.stats()

    # Count the terms after propagation and merging.
    print(f"  terms: {stats['n_terms']}")

    # Sum the absolute values of all term coefficients.
    print(f"  sum of coefficient magnitudes: {stats['abs_sum']:.8f}")

    # Measure the squared operator size as Tr(O†O) / 2**n_spin_orbitals.
    # CI dooming can change this value while preserving the reference expectation.
    print(f"  normalized squared Hilbert-Schmidt norm: {stats['hs_norm2']:.8f}")
