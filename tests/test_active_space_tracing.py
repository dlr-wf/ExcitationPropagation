"""Check frozen-core tracing against determinant energies and restricted integrals."""

import importlib.util
import unittest

import numpy as np

from excitationpropagation.active_space_tracing import (
    trace_out_untouched_orbitals,
    trace_out_untouched_orbitals_uhf,
)


def determinant_energy(h1, eri, occupations):
    """Calculate a determinant energy directly from spin-resolved integrals with block[p,q,r,s] = (ps|qr)."""
    energy = 0.0
    for spin, occupied in enumerate(occupations):
        for i in occupied:
            energy += h1[spin, i, i]
            for other_spin, other_occupied in enumerate(occupations):
                block = eri[spin + other_spin]
                for j in other_occupied:
                    coulomb = block[i, j, j, i] if spin <= other_spin else block[j, i, i, j]
                    energy += 0.5 * coulomb
                    if spin == other_spin:
                        energy -= 0.5 * block[i, j, i, j]
    return energy


class ActiveSpaceTracingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(52)
        auxiliary_matrices = rng.normal(size=(2, 5, 4, 4))
        auxiliary_matrices += auxiliary_matrices.swapaxes(2, 3)
        self.eri_chemist = np.stack(
            [
                np.einsum("xpq,xrs->pqrs", auxiliary_matrices[s], auxiliary_matrices[t])
                for s, t in ((0, 0), (0, 1), (1, 1))
            ]
        )
        self.eri = self.eri_chemist.transpose(0, 1, 3, 4, 2)
        self.h1 = rng.normal(size=(2, 4, 4))
        self.h1 += self.h1.swapaxes(1, 2)

    def test_spin_resolved_tracing_preserves_active_determinants(self):
        h1, eri, excitations, core, occupied = trace_out_untouched_orbitals_uhf(
            self.h1, self.eri, 2, 4, [(2, 6, 1, 5)]
        )
        self.assertEqual(excitations, [(1, 3, 0, 2)])
        self.assertEqual(occupied, [0, 2])
        self.assertEqual(h1.shape, (2, 2, 2))
        self.assertEqual(eri.shape, (3, 2, 2, 2, 2))
        for spin0 in (1, 2):
            for spin1 in (1, 2):
                full = determinant_energy(self.h1, self.eri, ([0, spin0], [0, spin1]))
                active = determinant_energy(h1, eri, ([spin0 - 1], [spin1 - 1])) + core
                self.assertAlmostEqual(full, active, places=11)

    def test_no_frozen_or_removed_orbitals(self):
        h1, eri, excitations, core, occupied = trace_out_untouched_orbitals_uhf(
            self.h1, self.eri, 2, 4, [(2, 6, 0, 4), (3, 7, 1, 5)]
        )
        np.testing.assert_array_equal(h1, self.h1)
        np.testing.assert_array_equal(eri, self.eri)
        self.assertEqual(core, 0.0)
        self.assertEqual(occupied, [0, 1, 4, 5])
        self.assertEqual(excitations, [(2, 6, 0, 4), (3, 7, 1, 5)])

    @unittest.skipUnless(importlib.util.find_spec("pyscf"), "requires the examples extra")
    def test_restricted_matches_equal_spin_blocks(self):
        h1 = self.h1[0]
        eri = self.eri[0]
        excitations = [(2, 6, 1, 5)]
        restricted = trace_out_untouched_orbitals(h1, eri, 2, 4, excitations)
        spin_resolved = trace_out_untouched_orbitals_uhf(
            np.stack([h1, h1]), np.stack([eri, eri, eri]), 2, 4, excitations
        )
        np.testing.assert_allclose(restricted[0], spin_resolved[0][0], atol=1e-12)
        np.testing.assert_allclose(restricted[0], spin_resolved[0][1], atol=1e-12)
        for block in spin_resolved[1]:
            np.testing.assert_allclose(restricted[1], block, atol=1e-12)
        self.assertEqual(restricted[2], spin_resolved[2])
        self.assertAlmostEqual(restricted[3], spin_resolved[3], places=12)
        self.assertEqual(restricted[4], spin_resolved[4])

    def test_multiple_frozen_spatial_orbitals_match_chemist_contractions(self):
        h1, two, _, core, _ = trace_out_untouched_orbitals_uhf(
            self.h1, self.eri, 3, 4, [(3, 7, 2, 6)]
        )
        active = [2, 3]
        expected = self.h1.copy()
        for spin in (0, 1):
            same = self.eri_chemist[2 * spin]
            mixed = self.eri_chemist[1]
            for p in range(4):
                for q in range(4):
                    for i in (0, 1):
                        expected[spin, p, q] += same[p, q, i, i] - same[p, i, i, q]
                        expected[spin, p, q] += (
                            mixed[p, q, i, i] if spin == 0 else mixed[i, i, p, q]
                        )
        np.testing.assert_allclose(h1, expected[:, active][:, :, active], atol=1e-12)
        expected_two = self.eri[:, active][:, :, active][:, :, :, active][:, :, :, :, active]
        np.testing.assert_array_equal(two, expected_two)
        expected_core = determinant_energy(self.h1, self.eri, ([0, 1], [0, 1]))
        self.assertAlmostEqual(core, expected_core, places=11)

    def test_traced_integrals_pass_directly_to_all_hamiltonian_bases(self):
        import excitationpropagation as ep

        h1, two, _, core, occupied = trace_out_untouched_orbitals_uhf(
            self.h1, self.eri, 2, 4, [(2, 6, 1, 5)]
        )
        full_energy = determinant_energy(self.h1, self.eri, ([0, 1], [0, 1]))
        for basis in (ep.Basis.Ternary, ep.Basis.Quinary, ep.Basis.GN, ep.Basis.GZ):
            with self.subTest(basis=basis):
                terms = ep.from_integrals_uhf(*h1, *two, basis=basis, coeff_dtype="f64")
                occupations = np.zeros(4)
                occupations[occupied] = 1
                self.assertAlmostEqual(
                    ep.hf_energy(terms, occupations, core), full_energy, places=10
                )
