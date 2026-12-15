"""Check runtime word selection and CI compatibility across all propagation bases."""

import math
import unittest

import numpy as np

import excitationpropagation as ep
from excitationpropagation import excitationpropagation as native

BASES = (ep.Basis.Ternary, ep.Basis.Quinary, ep.Basis.GN, ep.Basis.GZ)
SIZES = (0, 1, 64, 65, 128, 129, 192, 193, 256)


class RuntimeWordCountTests(unittest.TestCase):
    def test_explicit_term_word_counts_and_fixed_counts(self):
        for basis in BASES:
            for symbolic in (False, True):
                constructor = ep.symbolic_from_ops if symbolic else ep.numeric_from_ops
                for n in SIZES:
                    with self.subTest(basis=basis, symbolic=symbolic, n=n):
                        terms = constructor([[]], basis=basis, n_spin_orbitals=n)
                        self.assertEqual(terms._raw.word_count, max(1, (n + 63) // 64))
                        self.assertEqual(terms.n_spin_orbitals, n)
                        self.assertEqual(len(terms), 1)

    def test_integral_dimensions_select_word_count_even_for_zero_integrals(self):
        for basis in BASES:
            for symbolic in (False, True):
                constructor = ep.symbolic_from_integrals if symbolic else ep.from_integrals
                with self.subTest(basis=basis, symbolic=symbolic):
                    terms = constructor(np.zeros((33, 33)), np.zeros((33,) * 4), basis=basis)
                    self.assertEqual(terms.n_spin_orbitals, 66)
                    self.assertEqual(terms._raw.word_count, 2)

    def test_ci_word_count_comes_from_all_input_indices(self):
        self.assertEqual(ep.CiSpace([], [])._raw.word_count, 1)
        for highest in (63, 64, 127, 128, 191, 192, 255):
            with self.subTest(highest=highest):
                generator = ep.Operator.g(-1, [highest], [0])
                expected = highest // 64 + 1
                self.assertEqual(ep.CiSpace([generator], [0])._raw.word_count, expected)
                self.assertEqual(ep.CiSpace([], [highest])._raw.word_count, expected)
                space = ep.CiSpace.from_excitations_with_parameters(
                    [generator], [0], [0.3], ci_coeff_tol=0.0
                )
                self.assertEqual(space._raw.word_count, expected)

    def test_propagation_and_ci_queries_at_every_word_count(self):
        angle = 0.37
        for basis in BASES:
            for symbolic in (False, True):
                constructor = ep.symbolic_from_ops if symbolic else ep.numeric_from_ops
                for n in (64, 65, 129, 193, 256):
                    with self.subTest(basis=basis, symbolic=symbolic, n=n):
                        terms = constructor([[ep.Operator.n(0)]], basis=basis, n_spin_orbitals=n)
                        excitation = ep.Operator.g(-1, [n - 1], [0])
                        space = ep.CiSpace([excitation], [0])
                        terms.propagate(
                            excitation,
                            0 if symbolic else angle,
                            future_generators=[],
                            occupied_orbitals=[0],
                            ci_space=space,
                            doom_mode=ep.DoomMode.CIDooming,
                        )
                        numeric = terms.evaluate([angle]) if symbolic else terms
                        occupation = [1] + [0] * (n - 1)
                        self.assertAlmostEqual(
                            ep.hf_energy(numeric, occupation), math.cos(angle) ** 2
                        )
                        self.assertEqual(terms.n_spin_orbitals, n)

    def test_coefficient_ci_at_every_word_count(self):
        angle = 0.37
        for basis in BASES:
            for n in (64, 65, 129, 193):
                with self.subTest(basis=basis, n=n):
                    terms = ep.numeric_from_ops(
                        [[ep.Operator.n(0)]], basis=basis, n_spin_orbitals=n
                    )
                    excitation = ep.Operator.g(-1, [n - 1], [0])
                    space = ep.CiSpace.from_excitations_with_parameters(
                        [excitation], [0], [angle], ci_coeff_tol=0.0
                    )
                    terms.propagate(
                        excitation,
                        angle,
                        future_generators=[],
                        occupied_orbitals=[0],
                        ci_space=space,
                        doom_mode=ep.DoomMode.CIDoomingCoeff,
                    )
                    self.assertAlmostEqual(
                        ep.hf_energy(terms, [1] + [0] * (n - 1)), math.cos(angle) ** 2
                    )
                    self.assertEqual(terms.n_spin_orbitals, n)

    def test_nonempty_future_generators_at_every_word_count(self):
        """Compare complete excitation sequences with exact and coefficient-based CI dooming."""
        angles = [0.31, -0.27]
        expected = math.cos(angles[0]) ** 2 * math.cos(angles[1]) ** 2
        for n in (64, 65, 129, 193):
            generators = [ep.Operator.g(-1, [n - 1], [0]), ep.Operator.g(-1, [n - 2], [0])]
            exact = ep.CiSpace(generators, [0])
            thresholded = ep.CiSpace.from_excitations_with_parameters(
                generators, [0], angles, ci_coeff_tol=0.0
            )
            for basis in BASES:
                for symbolic in (False, True):
                    constructor = ep.symbolic_from_ops if symbolic else ep.numeric_from_ops
                    modes = [ep.DoomMode.Off, ep.DoomMode.Dooming, ep.DoomMode.CIDooming]
                    if not symbolic:
                        modes.append(ep.DoomMode.CIDoomingCoeff)
                    for dtype in ("c64", "f64"):
                        for mode in modes:
                            with self.subTest(
                                n=n, basis=basis, symbolic=symbolic, dtype=dtype, mode=mode
                            ):
                                terms = constructor(
                                    [[ep.Operator.n(0)]],
                                    basis=basis,
                                    n_spin_orbitals=n,
                                    coeff_dtype=dtype,
                                )
                                space = thresholded if mode == ep.DoomMode.CIDoomingCoeff else exact
                                for step in (1, 0):
                                    terms.propagate(
                                        generators[step],
                                        step if symbolic else angles[step],
                                        future_generators=list(reversed(generators[:step])),
                                        occupied_orbitals=[0],
                                        ci_space=space,
                                        doom_mode=mode,
                                    )
                                numeric = terms.evaluate(angles) if symbolic else terms
                                self.assertAlmostEqual(
                                    ep.hf_energy(numeric, [1] + [0] * (n - 1)), expected
                                )
                                self.assertEqual(terms._raw.word_count, n // 64 + (n % 64 != 0))

    def test_native_context_checks_at_every_word_count(self):
        """Reject inconsistent native CI references and circuit prefixes before changing terms."""
        for n in (64, 65, 129, 193):
            generators = [ep.Operator.g(-1, [n - 1], [0]), ep.Operator.g(-1, [n - 2], [0])]
            space = ep.CiSpace(generators, [0])
            invalid_contexts = (
                (generators[1], [generators[0]], [1], "match the CI reference"),
                (generators[1], [generators[1]], [0], "reverse the CI generator prefix"),
                (generators[0], [generators[0]], [0], "match the current CI generator"),
                (
                    generators[1],
                    [generators[0]],
                    [64 * space._raw.word_count],
                    "match the CI reference",
                ),
            )
            for basis in BASES:
                for symbolic in (False, True):
                    constructor = ep.symbolic_from_ops if symbolic else ep.numeric_from_ops
                    terms = constructor([[ep.Operator.n(0)]], basis=basis, n_spin_orbitals=n)
                    before = repr(list(terms))
                    for exc, future, occupied, message in invalid_contexts:
                        with self.subTest(n=n, basis=basis, symbolic=symbolic, message=message):
                            with self.assertRaisesRegex(ValueError, message):
                                coefficient = ep.CoefficientTruncationMode.Flat(0.0)
                                if not symbolic:
                                    propagate = (
                                        native.propagate_gc
                                        if basis in (ep.Basis.Ternary, ep.Basis.Quinary)
                                        else native.propagate_gn
                                        if basis == ep.Basis.GN
                                        else native.propagate_gz
                                    )
                                    propagate(
                                        terms._raw,
                                        exc,
                                        0.3,
                                        coefficient,
                                        future,
                                        occupied,
                                        space._raw,
                                        ep.DoomMode.CIDooming,
                                    )
                                elif basis in (ep.Basis.Ternary, ep.Basis.Quinary):
                                    native.propagate_symbolic_gc(
                                        terms._raw,
                                        exc,
                                        0,
                                        coefficient,
                                        basis,
                                        ep.DoomMode.CIDooming,
                                        future,
                                        occupied,
                                        space._raw,
                                    )
                                else:
                                    terms._raw.propagate(
                                        exc,
                                        0,
                                        coefficient,
                                        ep.DoomMode.CIDooming,
                                        future,
                                        occupied,
                                        space._raw,
                                        ep.TruncationModeGn.NoTruncation(),
                                        ep.TruncationModeGz.NoTruncation(),
                                    )
                            self.assertEqual(repr(list(terms)), before)

    def test_word_count_mismatch_is_rejected_before_mutation(self):
        excitation = ep.Operator.g(-1, [1], [0])
        space = ep.CiSpace([excitation], [0])
        for basis in BASES:
            for symbolic in (False, True):
                constructor = ep.symbolic_from_ops if symbolic else ep.numeric_from_ops
                with self.subTest(basis=basis, symbolic=symbolic):
                    terms = constructor([[ep.Operator.n(0)]], basis=basis, n_spin_orbitals=65)
                    before = repr(list(terms))
                    with self.assertRaisesRegex(ValueError, "words.*CiSpace"):
                        terms.propagate(
                            excitation,
                            0 if symbolic else 0.37,
                            future_generators=[],
                            occupied_orbitals=[0],
                            ci_space=space,
                            doom_mode=ep.DoomMode.CIDooming,
                        )
                    self.assertEqual(repr(list(terms)), before)
                    self.assertEqual(terms.n_spin_orbitals, 65)

    def test_declared_range_is_stricter_than_word_capacity(self):
        invalid = ep.Operator.g(-1, [50], [48])
        valid = ep.Operator.g(-1, [1], [2])
        for basis in BASES:
            for symbolic in (False, True):
                constructor = ep.symbolic_from_ops if symbolic else ep.numeric_from_ops
                for excitation, future in ((invalid, None), (valid, [invalid])):
                    with self.subTest(basis=basis, symbolic=symbolic, future=future is not None):
                        terms = constructor([[ep.Operator.n(0)]], basis=basis, n_spin_orbitals=50)
                        before = repr(list(terms))
                        with self.assertRaises(ValueError):
                            terms.propagate(
                                excitation, 0 if symbolic else 0.37, future_generators=future
                            )
                        self.assertEqual(repr(list(terms)), before)
                        self.assertEqual(terms.n_spin_orbitals, 50)


if __name__ == "__main__":
    unittest.main()
