"""Check indexed and iterated numeric and symbolic term snapshots."""

import unittest

import excitationpropagation as ep


class TermSnapshotTests(unittest.TestCase):
    """Check snapshots in every basis."""

    def test_numeric_and_symbolic_snapshots(self):
        for basis in (ep.Basis.Ternary, ep.Basis.Quinary, ep.Basis.GN, ep.Basis.GZ):
            with self.subTest(basis=basis.name):
                terms = ep.numeric_from_ops(
                    [[ep.Operator.n(0)], [ep.Operator.z(1)]],
                    [0.5, 0.25],
                    basis=basis,
                    coeff_dtype="f64",
                    n_spin_orbitals=2,
                )
                snapshots = list(terms)
                self.assertEqual(len(snapshots), len(terms))
                self.assertIsInstance(terms[0], ep.NumericTerm)
                self.assertEqual(len(terms[:]), len(terms))
                self.assertIsInstance(terms[-1].coefficient, float)
                with self.assertRaises(IndexError):
                    _ = terms[len(terms)]
                rebuilt = ep.numeric_from_ops(
                    [term.operators for term in snapshots],
                    [term.coefficient for term in snapshots],
                    basis=basis,
                    coeff_dtype="f64",
                    n_spin_orbitals=2,
                )
                for occupation in ([0, 0], [1, 0], [1, 1]):
                    self.assertAlmostEqual(
                        ep.hf_energy(terms, occupation), ep.hf_energy(rebuilt, occupation)
                    )
                symbolic = terms.to_symbolic()
                symbolic.propagate(ep.Operator.g(-1, [1], [0]), 0)
                term = symbolic[0]
                self.assertIsInstance(term, ep.SymbolicTerm)
                self.assertTrue(term.expressions)
                self.assertTrue(
                    any(expr.trig_functions for t in symbolic for expr in t.expressions)
                )
                terms.propagate(ep.Operator.g(-1, [1], [0]), 0.3)
                self.assertEqual(len(snapshots), len(rebuilt))

    def test_wide_number_and_parity_strings(self):
        """Preserve indices above 127 through numeric and symbolic GN/GZ propagation."""
        import math

        occupations = [0] * 256
        occupations[129] = occupations[255] = 1
        excitation = ep.Operator.g(-1, [254], [255])
        for basis in (ep.Basis.GN, ep.Basis.GZ):
            with self.subTest(basis=basis.name):
                terms = ep.numeric_from_ops(
                    [[ep.Operator.n(255), ep.Operator.z(129)]],
                    basis=basis,
                    n_spin_orbitals=256,
                    coeff_dtype="f64",
                )
                symbolic = terms.to_symbolic()
                terms.propagate(excitation, 0.3)
                symbolic.propagate(excitation, 0)
                expected = -(math.cos(0.3) ** 2)
                self.assertAlmostEqual(ep.hf_energy(terms, occupations), expected)
                self.assertAlmostEqual(
                    ep.hf_energy(symbolic.evaluate([0.3]), occupations), expected
                )
                other_basis = ep.Basis.GZ if basis == ep.Basis.GN else ep.Basis.GN
                self.assertAlmostEqual(
                    ep.hf_energy(terms.to_basis(other_basis), occupations), expected
                )
                with self.assertRaises(ValueError):
                    ep.numeric_from_ops(
                        [[ep.Operator.n(255), ep.Operator.z(255)]],
                        basis=basis,
                        n_spin_orbitals=256,
                    )


if __name__ == "__main__":
    unittest.main()
