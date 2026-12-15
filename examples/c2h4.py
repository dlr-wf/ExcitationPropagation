"""Compare C2H4 propagation with an exact fixed-circuit energy."""

from __future__ import annotations

import numpy as np
from pyscf import ao2mo, gto, lib, scf
from tencirchem import UCC

import excitationpropagation as ep
from excitationpropagation.active_space_tracing import trace_out_untouched_orbitals

# Each tuple lists two creation indices followed by two annihilation indices.
# Spin 0 occupies indices 0..13 and spin 1 occupies indices 14..27.
EXCITATIONS = (
    (8, 22, 6, 20),
    (9, 23, 7, 21),
    (10, 24, 6, 20),
    (8, 23, 6, 21),
    (9, 22, 7, 20),
    (8, 24, 7, 21),
    (10, 23, 6, 20),
    (8, 9, 6, 7),
    (22, 23, 20, 21),
    (10, 24, 7, 21),
)
ANGLES = np.array([0.08, -0.12, 0.05, 0.09, -0.07, 0.04, -0.06, 0.03, -0.02, 0.11])
TOLERANCE = 1e-9


def build_problem() -> tuple[np.ndarray, np.ndarray, float, float]:
    """Calculate restricted C2H4/STO-3G integrals at a fixed planar geometry.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, float, float]: Spatial one-electron integrals,
            two-electron integrals with two_mo[p,q,r,s] = (ps|qr), nuclear repulsion, and total HF energy,
            with energies in hartree and 14 spatial orbitals in occupied-first order.

    Raises:
        RuntimeError: The HF calculation fails to converge or has an unexpected size.
    """
    # Construct the fixed planar molecule in the STO-3G basis.
    molecule = gto.M(
        atom="""
            C -0.6695  0.0000 0.0000
            C  0.6695  0.0000 0.0000
            H -1.2321  0.9289 0.0000
            H -1.2321 -0.9289 0.0000
            H  1.2321  0.9289 0.0000
            H  1.2321 -0.9289 0.0000
        """,
        basis="sto-3g",
        unit="Angstrom",
        charge=0,
        spin=0,
        verbose=0,
    )

    # Calculate the restricted HF reference without writing a checkpoint.
    mean_field = scf.RHF(molecule)
    mean_field.chkfile = None
    mean_field.conv_tol = 1e-12
    mean_field.kernel()
    if not mean_field.converged or molecule.nelectron != 16 or mean_field.mo_coeff.shape[1] != 14:
        raise RuntimeError(
            "Expected converged C2H4/STO-3G spatial orbitals with 16 electrons in 14 spatial orbitals"
        )
    spatial_orbitals = mean_field.mo_coeff

    # Transform the one-electron integrals into the spatial molecular basis.
    h1 = spatial_orbitals.T @ mean_field.get_hcore() @ spatial_orbitals

    # PySCF returns (pq|rs), so convert to (ps|qr) before returning.
    eri_chemist = ao2mo.restore(1, ao2mo.kernel(molecule, spatial_orbitals), 14)
    two_mo = eri_chemist.transpose(0, 2, 3, 1)

    # Return both integral arrays with nuclear repulsion and the total HF reference energy.
    return h1, two_mo, float(molecule.energy_nuc()), float(mean_field.e_tot)


def propagation_energy(h1, two_mo, excitations, angles, occupied, core_energy) -> float:
    """Propagate the Hamiltonian through the inverse gates in reverse circuit order.

    Args:
        h1 (numpy.ndarray): Active spatial one-electron integrals in hartree, shape (n, n).
        two_mo (numpy.ndarray): Active integrals in hartree, shape (n, n, n, n),
            with two_mo[p,q,r,s] = (ps|qr) in chemist notation.
        excitations (Sequence[tuple[int, int, int, int]]): Ordered double excitations,
            with creation indices first and annihilation indices last, in two spin blocks.
        angles (Sequence[float]): Matching circuit angles in radians.
        occupied (Sequence[int]): Active occupied spin-orbital indices.
        core_energy (float): Frozen-core electronic energy plus nuclear repulsion, in hartree.

    Returns:
        float: Total fixed-circuit energy in hartree.
    """
    # Construct the active Hamiltonian as numeric quinary terms.
    terms = ep.from_integrals(h1, two_mo, basis=ep.Basis.Quinary)

    # Traverse the circuit in reverse order for Heisenberg propagation.
    for excitation, angle in reversed(list(zip(excitations, angles))):
        # Construct the generator with creation indices first and annihilation indices last.
        generator = ep.Operator(ep.OpKind.G, -1, list(excitation[:2]), list(excitation[2:]))

        # Apply the inverse gate at the negative circuit angle.
        terms.propagate(generator, -float(angle))

    # Build reference occupations and evaluate the total energy including the core shift.
    occupations = np.zeros(2 * len(h1))
    occupations[list(occupied)] = 1
    return ep.hf_energy(terms, occupations, core_energy)


def reference_energy(h1, two_mo, excitations, angles, n_electrons, core_energy) -> float:
    """Evaluate the same circuit exactly with TenCirChem-NG's PySCF engine.

    Args:
        h1 (numpy.ndarray): Active spatial one-electron integrals in hartree, shape (n, n).
        two_mo (numpy.ndarray): Active integrals in hartree, shape (n, n, n, n),
            with two_mo[p,q,r,s] = (ps|qr) in chemist notation.
        excitations (Sequence[tuple[int, int, int, int]]): Ordered double excitations,
            with creation indices first and annihilation indices last, in two spin blocks.
        angles (Sequence[float]): Matching circuit angles in radians.
        n_electrons (int): Active electron count with equal spin occupations.
        core_energy (float): Frozen-core electronic energy plus nuclear repulsion, in hartree.

    Returns:
        float: Total fixed-circuit energy in hartree, without parameter optimization.
    """
    # TenCirChem takes (pq|rs), so convert only at this external call.
    circuit = UCC.from_integral(
        h1,
        two_mo.transpose(0, 3, 1, 2),
        n_electrons,
        e_core=core_energy,
        mo_coeff=np.eye(len(h1)),
        engine="pyscf",
        init_method="zeros",
        run_hf=False,
        run_mp2=False,
        run_ccsd=False,
        run_fci=False,
    )

    # Assign the fixed excitation order and its matching parameter indices.
    circuit.ex_ops = list(excitations)
    circuit.param_ids = list(range(len(excitations)))

    # Evaluate this circuit without optimizing the supplied angles.
    return float(circuit.energy(np.asarray(angles)))


def main() -> None:
    """Run the molecular comparison and check agreement within 1e-9 hartree.

    Raises:
        AssertionError: Frozen-core tracing changes the reference energy or propagation
            differs from the exact fixed-circuit expectation.
    """
    # Restrict PySCF's OpenMP workers and calculate the full molecular problem.
    lib.num_threads(1)
    h1, two_mo, nuclear_energy, hf_energy = build_problem()

    # Freeze untouched doubly occupied spatial orbitals and remove untouched virtual ones.
    h1_active, two_mo_active, excitations, frozen_energy, occupied = trace_out_untouched_orbitals(
        h1, two_mo, 8, 14, EXCITATIONS
    )
    core_energy = nuclear_energy + frozen_energy

    # Compare the active reference energy and both fixed-circuit energy evaluations.
    zero_angles = np.zeros(len(ANGLES))
    active_hf = reference_energy(h1_active, two_mo_active, excitations, zero_angles, 4, core_energy)
    exact = reference_energy(h1_active, two_mo_active, excitations, ANGLES, 4, core_energy)
    propagated = propagation_energy(
        h1_active, two_mo_active, excitations, ANGLES, occupied, core_energy
    )

    # Check the frozen-core shift and the propagated energy against the reference results.
    np.testing.assert_allclose(active_hf, hf_energy, atol=TOLERANCE, rtol=0)
    np.testing.assert_allclose(propagated, exact, atol=TOLERANCE, rtol=0)

    # Report the active-space counts and total energies.
    print("C2H4 / STO-3G: 16 electrons, 14 spatial orbitals")
    print("Frozen core: 6 doubly occupied spatial orbitals. Removed virtual spatial orbitals: 3")
    print("Active space: 4 electrons, 5 spatial orbitals. Fixed double excitations: 10")
    print(f"HF energy:                 {hf_energy:.12f} Ha")
    print(f"Propagation energy:        {propagated:.12f} Ha")
    print(f"Exact circuit energy:      {exact:.12f} Ha")
    print(f"Absolute difference:       {abs(propagated - exact):.3e} Ha")
    print(f"Frozen-core HF difference: {abs(active_hf - hf_energy):.3e} Ha")


if __name__ == "__main__":
    # Run the complete molecular comparison when this script is executed.
    main()
