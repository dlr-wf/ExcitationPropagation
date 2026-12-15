"""Check current-excitation validation at every native propagation boundary."""

import math
import unittest

import excitationpropagation as ep
from excitationpropagation import excitationpropagation as native


def _propagate_native(terms, excitation, symbolic):
    """Call the native propagation binding for the supplied terms.

    Args:
        terms (NumericTerms | SymbolicTerms): Terms changed by propagation.
        excitation (Operator): Current excitation, including invalid test inputs.
        symbolic (bool): Whether the terms hold symbolic coefficients.
    """
    if symbolic:
        if terms.basis in (ep.Basis.Ternary, ep.Basis.Quinary):
            native.propagate_symbolic_gc(
                terms._raw,
                excitation,
                0,
                ep.CoefficientTruncationMode.Flat(0.0),
                terms.basis,
                ep.DoomMode.Off,
            )
        else:
            terms._raw.propagate(
                excitation,
                0,
                ep.CoefficientTruncationMode.Flat(0.0),
                ep.DoomMode.Off,
                None,
                None,
                None,
                ep.TruncationModeGn.NoTruncation(),
                ep.TruncationModeGz.NoTruncation(),
            )
    else:
        if terms.basis in (ep.Basis.Ternary, ep.Basis.Quinary):
            propagate = native.propagate_gc
        elif terms.basis == ep.Basis.GN:
            propagate = native.propagate_gn
        else:
            propagate = native.propagate_gz
        propagate(terms._raw, excitation, 0.31)


class CompactExcitationBoundaryTests(unittest.TestCase):
    """Check validation before mutation and preserve both current-excitation signs."""

    def test_invalid_native_excitations_leave_terms_unchanged(self):
        """Reject invalid kind, sign, shape, duplicates, overlap, and bounds before propagation."""
        invalid = [
            ep.Operator.c(-1, [1], [0]),
            ep.Operator.n(0),
            ep.Operator.z(0),
            ep.Operator.g(0, [1], [0]),
            ep.Operator.g(-1, [], []),
            ep.Operator.g(-1, [1], []),
            ep.Operator.g(-1, [-1], [0]),
            ep.Operator.g(-1, [1, 1], [0, 2]),
            ep.Operator.g(-1, [0], [0]),
            ep.Operator.g(-1, [128], [0]),
        ]
        for basis in (ep.Basis.Ternary, ep.Basis.Quinary, ep.Basis.GN, ep.Basis.GZ):
            for symbolic in (False, True):
                for excitation in invalid:
                    with self.subTest(basis=basis.name, symbolic=symbolic, excitation=excitation):
                        construct = ep.symbolic_from_ops if symbolic else ep.numeric_from_ops
                        terms = construct([[ep.Operator.n(0)]], basis=basis, n_spin_orbitals=2)
                        before = str(terms)
                        with self.assertRaises(ValueError):
                            _propagate_native(terms, excitation, symbolic)
                        self.assertEqual(str(terms), before)

    def test_both_signs_agree_between_numeric_and_symbolic_propagation(self):
        """Accept both current G signs and compare native numeric and symbolic energies."""
        for basis in (ep.Basis.Ternary, ep.Basis.Quinary, ep.Basis.GN, ep.Basis.GZ):
            for sign in (-1, 1):
                with self.subTest(basis=basis.name, sign=sign):
                    excitation = ep.Operator.g(sign, [1], [0])
                    numeric = ep.numeric_from_ops(
                        [[ep.Operator.n(0)]], basis=basis, n_spin_orbitals=2
                    )
                    symbolic = numeric.to_symbolic()
                    _propagate_native(numeric, excitation, False)
                    _propagate_native(symbolic, excitation, True)
                    self.assertAlmostEqual(
                        ep.hf_energy(numeric, [1, 0]),
                        ep.calc_energy(symbolic, [0.31], [1, 0]),
                    )

    def test_numeric_bit_string_widths_match_symbolic_energy(self):
        """Preserve high indices for every selected number of words in numeric GN/GZ bit strings."""
        for basis in (ep.Basis.GN, ep.Basis.GZ):
            for count in (64, 128, 192, 256):
                with self.subTest(basis=basis.name, count=count):
                    numeric = ep.numeric_from_ops(
                        [[ep.Operator.n(0)]], basis=basis, n_spin_orbitals=count
                    )
                    symbolic = numeric.to_symbolic()
                    excitation = ep.Operator.g(-1, [count - 1], [0])
                    _propagate_native(numeric, excitation, False)
                    _propagate_native(symbolic, excitation, True)
                    occupations = [1] + [0] * (count - 1)
                    expected = math.cos(0.31) ** 2
                    self.assertAlmostEqual(ep.hf_energy(numeric, occupations), expected)
                    self.assertAlmostEqual(ep.calc_energy(symbolic, [0.31], occupations), expected)


if __name__ == "__main__":
    unittest.main()
