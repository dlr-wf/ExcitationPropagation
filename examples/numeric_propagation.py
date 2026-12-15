"""Propagate a number operator and evaluate a reference expectation."""

import math

import excitationpropagation as ep

# Construct the number operator for spin orbital 0 as numeric terms in the GZ basis.
terms = ep.numeric_from_ops([[ep.Operator.n(0)]], basis=ep.Basis.GZ, n_spin_orbitals=2)

# Define an excitation generator from spin orbital 0 to spin orbital 1.
excitation = ep.Operator.g(sign=-1, lower=[1], upper=[0])

# Propagate the operator through the excitation with its angle in radians.
angle = 0.3
terms.propagate(excitation, param_value=angle)

# Show the operators and numeric coefficient of each propagated term.
for term in terms:
    print(f"\t{term.operators}: {term.coefficient}")

# Compute <ψ| U† N₀ U |ψ>.
# Evaluate the expectation with respect to the reference |ψ>=|10>.
value = ep.hf_energy(terms, mo_occ=[1, 0])

# Check the expected occupation after propagation.
assert abs(value - math.cos(angle) ** 2) < 1e-12
print(f"Occupation of spin orbital 0 after propagation: {value:.8f}")
