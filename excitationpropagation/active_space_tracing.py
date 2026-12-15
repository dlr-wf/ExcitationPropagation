"""Freeze untouched occupied spatial orbitals and remove untouched virtual spatial orbitals."""


def _remap_excitations(
    excitations, active_spatial_orbitals, n_spatial_orbitals, n_active_spatial_orbitals
):
    """Map excitation spin-orbital indices to active spatial orbitals within their existing spin blocks.

    Args:
        excitations (Sequence[Sequence[int]]): Spin-orbital indices for each excitation.
            Spin 0 uses indices 0 through n_spatial_orbitals - 1, and spin 1 uses n_spatial_orbitals through 2*n_spatial_orbitals - 1.
        active_spatial_orbitals (list[int]): Active spatial-orbital indices in their new order.
        n_spatial_orbitals (int): Number of spatial orbitals before tracing.
        n_active_spatial_orbitals (int): Number of active spatial orbitals.

    Returns:
        list[tuple[int, ...]]: Excitations with spin-orbital indices over the active spatial orbitals.
    """
    old_to_new = {old: new for new, old in enumerate(active_spatial_orbitals)}
    return [
        tuple(
            old_to_new[int(idx) % n_spatial_orbitals]
            + (int(idx) // n_spatial_orbitals) * n_active_spatial_orbitals
            for idx in exc
        )
        for exc in excitations
    ]


def trace_out_untouched_orbitals(h1, two_mo, nelec, norb, excitations):
    """Reduce restricted integrals to the spatial orbitals touched by the excitations.

    Untouched occupied spatial orbitals remain doubly occupied and contribute a constant
    energy and an effective one-electron term.
    Untouched virtual spatial orbitals are removed.

    Args:
        h1 (array_like): Real spatial one-electron integrals, shape (norb, norb), in hartree.
        two_mo (array_like): Real two-electron integrals, shape (norb, norb, norb, norb),
            in hartree, with spatial-orbital indices and the following order:
            two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂.
            This equals (ps|qr) in chemist notation.
            Indices p,s share one electron coordinate and spin label, and q,r share the other.
        nelec (int): Occupied spatial orbitals per spin, at indices 0 through nelec - 1.
            The reference must have equal spin occupations.
        norb (int): Number of spatial orbitals.
        excitations (Sequence[Sequence[int]]): Spin-orbital indices for each excitation.
            Spin 0 uses indices 0 through norb - 1, and spin 1 uses norb through 2*norb - 1.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, list[tuple[int, ...]], float, list[int]]:
            Active one- and two-electron integrals with two_mo[p,q,r,s] = (ps|qr),
            remapped excitations,
            frozen-core electronic energy in hartree, and active occupied spin-orbital indices.
            Add nuclear repulsion separately.

    Raises:
        AssertionError: The occupation count or frozen-core count is inconsistent.
    """
    import numpy as np
    from pyscf import ao2mo, gto, mcscf, scf

    # Validate the occupied spatial-orbital count in each spin block.
    n_occupied_spatial_orbitals_per_spin = int(nelec)
    n_spatial_orbitals = int(norb)
    assert 0 <= n_occupied_spatial_orbitals_per_spin <= n_spatial_orbitals, (
        f"n_occupied_spatial_orbitals_per_spin ({n_occupied_spatial_orbitals_per_spin}) must be in [0, n_spatial_orbitals={n_spatial_orbitals}]"
    )

    # Collect the spatial orbitals touched in either spin block.
    touched = set()
    for exc in excitations:
        for idx in exc:
            touched.add(int(idx) % n_spatial_orbitals)

    # Keep active spatial orbitals in occupied-first order.
    core = sorted(set(range(n_occupied_spatial_orbitals_per_spin)) - touched)
    active = sorted(touched)
    deleted = sorted(set(range(n_occupied_spatial_orbitals_per_spin, n_spatial_orbitals)) - touched)

    # Count the active electrons and spatial orbitals for the restricted reference.
    n_active_occupied_spatial_orbitals_per_spin = sum(
        1 for o in active if o < n_occupied_spatial_orbitals_per_spin
    )
    n_active_spatial_orbitals = len(active)
    n_active_electrons = 2 * n_active_occupied_spatial_orbitals_per_spin

    # Convert (ps|qr) to (pq|rs) for PySCF.
    mol = gto.M(verbose=0)
    mol.nelectron = 2 * n_occupied_spatial_orbitals_per_spin
    mol.incore_anyway = True
    mf = scf.RHF(mol)
    mf.get_hcore = lambda *a: h1
    mf.get_ovlp = lambda *a: np.eye(n_spatial_orbitals)
    mf._eri = ao2mo.restore(8, np.asarray(two_mo).transpose(0, 3, 1, 2), n_spatial_orbitals)
    mf.mo_coeff = np.eye(n_spatial_orbitals)
    mf.energy_nuc = lambda *a: 0.0

    # Require the frozen-core count to match the untouched occupied spatial orbitals.
    cas = mcscf.CASCI(mf, n_active_spatial_orbitals, n_active_electrons)
    assert cas.ncore == len(core), (
        f"CASCI ncore ({cas.ncore}) != len(core) ({len(core)}). "
        "n_occupied_spatial_orbitals_per_spin/active-space bookkeeping mismatch"
    )

    # Put frozen-core spatial orbitals before active and removed spatial orbitals.
    mo_sorted = np.eye(n_spatial_orbitals)[:, core + active + deleted]
    h1_active, frozen_core_energy = cas.get_h1eff(mo_sorted)

    # Convert PySCF's (pq|rs) result to the returned (ps|qr) convention.
    two_mo_active = ao2mo.restore(1, cas.get_h2eff(mo_sorted), n_active_spatial_orbitals).transpose(
        0, 2, 3, 1
    )

    # Remap each spin block to the active spatial orbitals.
    active_excitations = _remap_excitations(
        excitations, active, n_spatial_orbitals, n_active_spatial_orbitals
    )

    # Fill the active occupied spin orbitals in both spin blocks.
    active_occupied_spin_orbitals = list(range(n_active_occupied_spatial_orbitals_per_spin)) + [
        n_active_spatial_orbitals + i for i in range(n_active_occupied_spatial_orbitals_per_spin)
    ]

    return (
        h1_active,
        two_mo_active,
        active_excitations,
        float(frozen_core_energy),
        active_occupied_spin_orbitals,
    )


def trace_out_untouched_orbitals_uhf(h1_s, two_mo_s, nelec, norb, excitations):
    """Reduce spin-resolved integrals to the spatial orbitals touched in either spin block.

    Untouched occupied spatial orbitals contribute a constant energy and effective
    one-electron terms.
    Untouched virtual spatial orbitals are removed.
    Both spin blocks keep the same active spatial orbitals.

    Args:
        h1_s (array_like): Real one-electron spin blocks, shape (2, norb, norb), in hartree.
        two_mo_s (array_like): Real two-electron blocks ordered 00, 01, 11, with shape
            (3, norb, norb, norb, norb), in hartree.
            Each block uses block[p,q,r,s] = (ps|qr) in chemist notation.
            two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂.
            Indices p,s share one electron coordinate and spin label, and q,r share the other.
            In block 01, p,s use spin 0 and q,r use spin 1.
        nelec (int): Occupied spatial orbitals per spin, at indices 0 through nelec - 1.
            Equal spin occupations are required.
        norb (int): Number of spatial orbitals per spin block.
        excitations (Sequence[Sequence[int]]): Excitation indices in two spin blocks,
            with spin 0 first and spin 1 offset by norb.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, list[tuple[int, ...]], float, list[int]]:
            Active one- and two-electron spin blocks with block[p,q,r,s] = (ps|qr),
            remapped excitations,
            frozen-core electronic energy in hartree, and active occupied spin-orbital indices.
            Add nuclear repulsion separately.

    Raises:
        AssertionError: Integral shapes or the occupation count are inconsistent.
    """
    import numpy as np

    h1_s = np.asarray(h1_s, dtype=float)
    two_mo_s = np.asarray(two_mo_s, dtype=float)

    # Validate the occupied spatial-orbital count in each spin block.
    n_occupied_spatial_orbitals_per_spin = int(nelec)
    n_spatial_orbitals = int(norb)
    assert (
        h1_s.shape == (2, n_spatial_orbitals, n_spatial_orbitals)
        and two_mo_s.shape == (3,) + (n_spatial_orbitals,) * 4
    )
    assert 0 <= n_occupied_spatial_orbitals_per_spin <= n_spatial_orbitals, (
        f"n_occupied_spatial_orbitals_per_spin ({n_occupied_spatial_orbitals_per_spin}) must be in [0, n_spatial_orbitals={n_spatial_orbitals}]"
    )

    # Select the shared active spatial orbitals and the doubly occupied frozen core.
    touched = {int(idx) % n_spatial_orbitals for exc in excitations for idx in exc}
    core = sorted(set(range(n_occupied_spatial_orbitals_per_spin)) - touched)
    active = sorted(touched)
    n_active_occupied_spatial_orbitals_per_spin = sum(
        1 for o in active if o < n_occupied_spatial_orbitals_per_spin
    )
    n_active_spatial_orbitals = len(active)

    h0, h1 = h1_s
    e00, e01, e11 = two_mo_s
    c = np.array(core, dtype=int)

    # Sum the Coulomb and exchange terms from the frozen core.
    j00 = e00[:, c, c, :].sum(1)
    j11 = e11[:, c, c, :].sum(1)
    j01_s0 = e01[:, c, c, :].sum(1)  # s0 electron feels the s1 core
    j01_s1 = e01[c, :, :, c].sum(0)  # s1 electron feels the s0 core
    k00 = e00[:, c, :, c].sum(0)
    k11 = e11[:, c, :, c].sum(0)
    f0 = h0 + j00 + j01_s0 - k00
    f1 = h1 + j11 + j01_s1 - k11
    frozen_core_energy = (
        np.trace(h0[np.ix_(c, c)])
        + np.trace(h1[np.ix_(c, c)])
        + 0.5
        * (
            np.trace(j00[np.ix_(c, c)])
            + np.trace(j11[np.ix_(c, c)])
            + np.trace(j01_s0[np.ix_(c, c)])
            + np.trace(j01_s1[np.ix_(c, c)])
        )
        - 0.5 * (np.trace(k00[np.ix_(c, c)]) + np.trace(k11[np.ix_(c, c)]))
    )

    # Restrict the integral blocks to the active spatial-orbital indices.
    a = np.array(active, dtype=int)
    ix1 = np.ix_(a, a)
    ix2 = np.ix_(a, a, a, a)
    h1_s_active = np.stack([f0[ix1], f1[ix1]])
    two_mo_s_active = np.stack([e00[ix2], e01[ix2], e11[ix2]])

    # Remap excitation indices separately within each spin block.
    active_excitations = _remap_excitations(
        excitations, active, n_spatial_orbitals, n_active_spatial_orbitals
    )

    # Return active occupied spin orbitals with the traced integrals and core energy.
    active_occupied_spin_orbitals = list(range(n_active_occupied_spatial_orbitals_per_spin)) + [
        n_active_spatial_orbitals + i for i in range(n_active_occupied_spatial_orbitals_per_spin)
    ]
    return (
        h1_s_active,
        two_mo_s_active,
        active_excitations,
        float(frozen_core_energy),
        active_occupied_spin_orbitals,
    )
