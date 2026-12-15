"""Check G operator inputs for CI construction and future-excitation metadata."""

import math
import unittest

import excitationpropagation as ep
from excitationpropagation import excitationpropagation as native


class GeneratorOperatorTests(unittest.TestCase):
    """Check input validation at the native boundary and all propagation bindings."""

    def test_native_ci_rejects_other_kinds_and_signs(self):
        """Require G operators with sign=-1 for exact and coefficient-based CI construction."""
        invalid = [
            ep.Operator.g(1, [1], [0]),
            ep.Operator.g(0, [1], [0]),
            ep.Operator.c(-1, [1], [0]),
            ep.Operator.n(0),
            ep.Operator.z(0),
        ]
        for operator in invalid:
            for parameters in (None, [0.3]):
                with self.subTest(operator=operator, parameters=parameters):
                    with self.assertRaisesRegex(ValueError, "G operator with sign=-1"):
                        native.CiSpace([operator], [0], parameters=parameters)
        for construct in (
            lambda generators: ep.CiSpace.from_excitations(generators, [0]),
            lambda generators: ep.CiSpace.from_excitations_with_parameters(generators, [0], [0.3]),
        ):
            with self.assertRaisesRegex(ValueError, "G operator with sign=-1"):
                construct([ep.Operator.g(1, [1], [0])])

    def test_native_ci_checks_each_index_list(self):
        """Reject invalid indices while allowing shared occupied spectator indices."""
        for lower, upper in (([-1], [0]), ([256], [0]), ([1, 1], [0]), ([1], [0, 0])):
            with self.subTest(lower=lower, upper=upper):
                with self.assertRaises(ValueError):
                    native.CiSpace([ep.Operator.g(-1, lower, upper)], [0])
        space = native.CiSpace(
            [ep.Operator.g(-1, [1, 2], [0, 2])],
            [0, 2],
            parameters=[0.3],
            ci_coeff_tol=0.0,
        )
        self.assertEqual(space.sizes(), [1, 2])

    def test_all_future_generator_bindings_validate_even_without_dooming(self):
        """Reject invalid future G operators before numeric or symbolic propagation changes terms."""
        excitation = ep.Operator.g(-1, [1], [0])
        for basis in (ep.Basis.Ternary, ep.Basis.Quinary, ep.Basis.GN, ep.Basis.GZ):
            for symbolic in (False, True):
                for invalid in (
                    ep.Operator.g(1, [1], [0]),
                    ep.Operator.g(0, [1], [0]),
                    ep.Operator.c(-1, [1], [0]),
                    ep.Operator.n(0),
                    ep.Operator.z(0),
                ):
                    with self.subTest(basis=basis.name, symbolic=symbolic, invalid=invalid):
                        construct = ep.symbolic_from_ops if symbolic else ep.numeric_from_ops
                        terms = construct([[ep.Operator.n(0)]], basis=basis, n_spin_orbitals=2)
                        count = terms.n_ops()
                        with self.assertRaisesRegex(ValueError, "G operator with sign=-1"):
                            terms.propagate(
                                excitation,
                                0 if symbolic else 0.3,
                                future_generators=[invalid],
                                doom_mode=ep.DoomMode.Off,
                            )
                        self.assertEqual(terms.n_ops(), count)

    def test_wide_ci_uses_the_same_g_operators_as_propagation(self):
        """Preserve wide indices through exact and coefficient-based CI dooming."""
        generators = [ep.Operator.g(-1, [190], [130]), ep.Operator.g(-1, [200], [140])]
        angles = [0.31, -0.27]
        occupied = [130, 140]
        occupations = [int(i in occupied) for i in range(256)]
        exact = ep.CiSpace.from_excitations(generators, occupied)
        thresholded = ep.CiSpace.from_excitations_with_parameters(
            generators, occupied, angles, ci_coeff_tol=1e-12
        )
        self.assertEqual(exact.sizes(), [1, 2, 4])
        self.assertEqual(thresholded.sizes(), [1, 2, 4])
        for basis in (ep.Basis.GN, ep.Basis.GZ):
            for mode, space in (
                (ep.DoomMode.CIDooming, exact),
                (ep.DoomMode.CIDoomingCoeff, thresholded),
            ):
                with self.subTest(basis=basis.name, mode=mode.name):
                    terms = ep.numeric_from_ops(
                        [[ep.Operator.n(130)]], basis=basis, n_spin_orbitals=256
                    )
                    for step in (1, 0):
                        terms.propagate(
                            generators[step],
                            angles[step],
                            future_generators=list(reversed(generators[:step])),
                            occupied_orbitals=occupied,
                            ci_space=space,
                            doom_mode=mode,
                        )
                    self.assertAlmostEqual(
                        ep.hf_energy(terms, occupations), math.cos(angles[0]) ** 2
                    )

    def test_ci_copies_input_g_operators(self):
        """Keep the CI circuit metadata independent of later changes to Python input objects."""
        generator = ep.Operator.g(-1, [1], [0])
        space = ep.CiSpace.from_excitations([generator], [0])
        generator.lower = [2]
        terms = ep.numeric_from_ops([[ep.Operator.n(0)]], n_spin_orbitals=2)
        terms.propagate(
            ep.Operator.g(-1, [1], [0]),
            0.3,
            future_generators=[],
            occupied_orbitals=[0],
            ci_space=space,
            doom_mode=ep.DoomMode.CIDooming,
        )
        self.assertAlmostEqual(ep.hf_energy(terms, [1, 0]), math.cos(0.3) ** 2)
        self.assertFalse(hasattr(ep, "Generator"))
        self.assertFalse(hasattr(native, "Generator"))


if __name__ == "__main__":
    unittest.main()
