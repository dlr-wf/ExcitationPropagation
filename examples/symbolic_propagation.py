"""Reuse symbolic propagation for several parameter values."""

import excitationpropagation as ep

# Construct numeric terms for the number operator on spin orbital 0.
numeric = ep.numeric_from_ops([[ep.Operator.n(0)]], basis=ep.Basis.GN, n_spin_orbitals=2)

# Conversion creates a constant symbolic expression before propagation.
symbolic = numeric.to_symbolic()

# Propagate symbolically with the excitation angle assigned to parameter 0.
symbolic.propagate(ep.Operator.g(sign=-1, lower=[1], upper=[0]), param_idx=0)

# Convert the resulting trig expressions to the GZ basis.
symbolic = symbolic.to_basis(ep.Basis.GZ)

# Show all operator strings with their symbolic coefficients before evaluation.
# Each coefficient sums prefactors multiplied by trig_functions of θ_0.
print("Symbolic GZ terms, with θ_0 representing the excitation angle:")
symbolic.print_all_terms()

for angle in (0.0, 0.3, 0.7):
    # Evaluate numeric terms at this angle and compute their reference expectation.
    evaluated = symbolic.evaluate([angle])
    value = ep.hf_energy(evaluated, [1, 0])

    # Evaluate the symbolic energy directly for comparison.
    direct = ep.calc_energy(symbolic, [angle], [1, 0])

    # Check both evaluation paths agree and report the expectation.
    assert abs(value - direct) < 1e-12
    print(f"angle {angle:.1f}: expectation {value:.8f}")
