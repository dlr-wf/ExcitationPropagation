"""Check public printing of numeric and symbolic operator strings."""

import contextlib
import io
import unittest

import excitationpropagation as ep


class PrintTermsTests(unittest.TestCase):
    """Exercise printing in every basis."""

    def test_ranges_and_basis_specific_output(self):
        for basis in (ep.Basis.Ternary, ep.Basis.Quinary, ep.Basis.GN, ep.Basis.GZ):
            numeric = ep.numeric_from_ops([[ep.Operator.n(0)]], basis=basis, n_spin_orbitals=2)
            symbolic = numeric.to_symbolic()
            symbolic.propagate(ep.Operator.g(-1, [1], [0]), 0)
            for terms in (numeric, symbolic):
                with self.subTest(basis=basis.name, symbolic=terms is symbolic):
                    with self.assertRaises(IndexError):
                        terms.print_term(terms.n_ops())
                    with self.assertRaises(IndexError):
                        terms.print_terms(1, 0)
                    if basis in (ep.Basis.GN, ep.Basis.GZ):
                        output = io.StringIO()
                        with contextlib.redirect_stdout(output):
                            terms.print_all_terms()
                        self.assertIn("N(0)" if basis == ep.Basis.GN else "Z(0)", output.getvalue())
                        if terms is symbolic:
                            self.assertIn("sin(2θ_0)", output.getvalue())
                            self.assertIn("cos(2θ_0)", output.getvalue())
                            self.assertNotIn("theta[", output.getvalue())


if __name__ == "__main__":
    unittest.main()
