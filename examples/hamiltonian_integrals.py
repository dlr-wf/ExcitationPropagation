"""Build a Hamiltonian from small restricted spatial-orbital integrals."""

import numpy as np

import excitationpropagation as ep

# Define one-electron integrals for one spatial orbital.
# One spatial orbital describes two spin orbitals, one for each spin.
one_mo = np.array([[-1.0]])

# Define the two-electron integrals in the required index order.
# two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂
# two_mo[p,q,r,s] = (ps|qr) in chemist notation.
# Indices p,s share one electron coordinate and spin label, while q,r share the other.
two_mo = np.array([[[[0.5]]]])

# Construct numeric Hamiltonian terms in the Quinary basis: C, G, and CG terms.
hamiltonian = ep.from_integrals(one_mo, two_mo, basis=ep.Basis.Quinary)

# Evaluate the energy for a reference with both spin orbitals occupied.
energy = ep.hf_energy(hamiltonian, [1, 1])

# Check the expected electronic energy in Hartree.
assert abs(energy - (-1.5)) < 1e-12
print(f"Reference electronic energy: {energy:.6f} Hartree")
