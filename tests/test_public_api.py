"""Compare the publication API with independent small matrix calculations."""

import contextlib
import io
import os
import unittest

import numpy as np

import excitationpropagation as ep

BASES = (ep.Basis.Ternary, ep.Basis.Quinary, ep.Basis.GN, ep.Basis.GZ)


def annihilation(spin_orbital, n):
    matrix = np.zeros((1 << n, 1 << n), dtype=complex)
    for state in range(1 << n):
        if state & (1 << spin_orbital):
            sign = (-1) ** ((state & ((1 << spin_orbital) - 1)).bit_count())
            matrix[state ^ (1 << spin_orbital), state] = sign
    return matrix


def operator_matrix(op, n):
    """Return the matrix of an operator on the Fock space of n spin orbitals."""
    if op.op_kind in (ep.OpKind.N, ep.OpKind.Z):
        occupations = [(state >> op.index) & 1 for state in range(1 << n)]
        values = occupations if op.op_kind == ep.OpKind.N else [1 - 2 * occ for occ in occupations]
        return np.diag(values)
    if op.op_kind == ep.OpKind.G:
        e = np.eye(1 << n, dtype=complex)
        for i in op.upper:
            e = e @ annihilation(i, n).conj().T
        for i in op.lower:
            e = e @ annihilation(i, n)
        return e + e.conj().T if op.sign == 1 else 1j * (e - e.conj().T)
    values = []
    for state in range(1 << n):
        occ = [(state >> i) & 1 for i in range(n)]
        forward = np.prod([occ[i] for i in op.upper]) * np.prod([1 - occ[i] for i in op.lower])
        reverse = np.prod([1 - occ[i] for i in op.upper]) * np.prod([occ[i] for i in op.lower])
        values.append(forward + op.sign * reverse)
    return np.diag(values)


def sample():
    operators = [
        [ep.Operator(ep.OpKind.C, -1, [0], [])],
        [ep.Operator(ep.OpKind.G, 1, [0], [2]), ep.Operator(ep.OpKind.C, 1, [1], [])],
        [ep.Operator(ep.OpKind.C, 1, [0], [1]), ep.Operator(ep.OpKind.C, -1, [2], [])],
        [ep.Operator(ep.OpKind.G, 1, [0, 1], [2, 3])],
        [],
    ]
    return operators, [0.6, -0.24, 0.17, 0.09, 0.31]


def circuit():
    return [
        ep.Operator(ep.OpKind.G, -1, [2], [0]),
        ep.Operator(ep.OpKind.G, -1, [3], [1]),
        ep.Operator(ep.OpKind.G, -1, [2, 3], [0, 1]),
    ]


class PublicApiTests(unittest.TestCase):
    def test_mixed_operator_construction(self):
        n = ep.Operator.n(0)
        z = ep.Operator.z(1)
        c = ep.Operator.c(-1, [], [2])
        self.assertEqual(n.op_kind, ep.OpKind.N)
        self.assertEqual(z.op_kind, ep.OpKind.Z)
        self.assertEqual(n.index, 0)
        self.assertEqual(ep.Operator(ep.OpKind.N, index=0).op_kind, ep.OpKind.N)
        for basis in BASES:
            for constructor in (ep.numeric_from_ops, ep.symbolic_from_ops):
                with self.subTest(basis=basis, constructor=constructor):
                    terms = constructor([[n, z, c]], basis=basis, n_spin_orbitals=3)
                    if constructor == ep.symbolic_from_ops:
                        terms = terms.evaluate([])
                    for state in range(8):
                        occ = [(state >> i) & 1 for i in range(3)]
                        expected = occ[0] * (1 - 2 * occ[1]) * (2 * occ[2] - 1)
                        self.assertAlmostEqual(ep.hf_energy(terms, occ), expected)
            with self.assertRaises(ValueError):
                ep.numeric_from_ops([[n, ep.Operator.z(0)]], basis=basis)

    def test_mixed_g_n_z_matches_gc_construction(self):
        g = ep.Operator.g(1, [0], [1])
        n = ep.Operator.n(2)
        z = ep.Operator.z(3)
        c_n = ep.Operator.c(-1, [], [2])
        c_z = ep.Operator.c(-1, [], [3])
        for basis in BASES:
            direct = ep.numeric_from_ops([[g, n, z]], basis=basis, n_spin_orbitals=4)
            reference = ep.numeric_from_ops(
                [[g, c_z], [g, c_n, c_z]], [-0.5, -0.5], basis=basis, n_spin_orbitals=4
            )
            for terms in (direct, reference):
                terms.propagate(ep.Operator.g(-1, [2], [0]), 0.27)
            for state in range(16):
                occ = [(state >> i) & 1 for i in range(4)]
                self.assertAlmostEqual(ep.hf_energy(direct, occ), ep.hf_energy(reference, occ))

    def test_numeric_gc_construction_matches_symbolic_construction(self):
        ops, coefficients = sample()
        ops += [ops[0], ops[0], [ep.Operator(ep.OpKind.G, -1, [2], [0])]]
        coefficients += [0.25, -0.25, 0.37]
        for basis in BASES[:2]:
            for dtype in ("c64", "f64", "f32"):
                with self.subTest(basis=basis, dtype=dtype):
                    numeric = ep.numeric_from_ops(
                        ops, coefficients, basis=basis, coeff_dtype=dtype, n_spin_orbitals=4
                    )
                    symbolic = ep.symbolic_from_ops(
                        ops, coefficients, basis=basis, coeff_dtype=dtype, n_spin_orbitals=4
                    ).evaluate([])
                    for terms in (numeric, symbolic):
                        terms.propagate(circuit()[0], 0.23)
                    for state in range(16):
                        occ = [(state >> i) & 1 for i in range(4)]
                        self.assertAlmostEqual(
                            ep.hf_energy(numeric, occ), ep.hf_energy(symbolic, occ), places=6
                        )

    def test_operator_kind_construction_and_assignment(self):
        op = ep.Operator(op_kind=ep.OpKind.G, sign=-1, lower=[1], upper=[0])
        self.assertIsInstance(op.op_kind, ep.OpKind)
        self.assertEqual(op.op_kind, ep.OpKind.G)
        self.assertEqual(op.op_kind.name, "G")
        self.assertEqual(repr(op), "G(-)_[1]^[0]")
        op.op_kind = ep.OpKind.C
        self.assertEqual(op.op_kind, ep.OpKind.C)
        self.assertEqual(op.op_kind.name, "C")
        self.assertEqual(repr(op), "C(-)_[1]^[0]")
        for invalid in (0, 1, -1, 2, None, "G", ep.Basis.Ternary):
            with self.subTest(invalid=invalid):
                with self.assertRaises(TypeError):
                    ep.Operator(invalid, -1, [1], [0])
                with self.assertRaises(TypeError):
                    op.op_kind = invalid
                self.assertEqual(op.op_kind, ep.OpKind.C)

    def test_symbolic_operators_return_operator_kinds(self):
        ops = [
            [ep.Operator(ep.OpKind.G, -1, [1], [0])],
            [ep.Operator(ep.OpKind.C, -1, [0], [])],
        ]
        for basis in BASES[:2]:
            terms = ep.symbolic_from_ops(ops, basis=basis, n_spin_orbitals=2)
            returned = terms._raw.get_terms()
            operators = [op for term in returned for op in term.ops]
            self.assertEqual(sorted(op.op_kind.name for op in operators), ["C", "G"])
            for op in operators:
                self.assertIsInstance(op.op_kind, ep.OpKind)
            rebuilt = ep.numeric_from_ops(
                [term.ops for term in returned], basis=basis, n_spin_orbitals=2
            )
            self.assertEqual(rebuilt.n_ops(), terms.n_ops())

    def test_basis_conversion_matches_dense_after_propagation(self):
        ops, coefficients = sample()
        matrix = sum(
            (
                coefficient * self._operator_string_matrix(operator_string, 4)
                for operator_string, coefficient in zip(ops, coefficients)
            ),
            np.zeros((16, 16), dtype=complex),
        )
        first, second = circuit()[:2]
        for exc, theta in ((first, 0.27), (second, -0.19)):
            g = operator_matrix(exc, 4)
            u = np.eye(16) + (np.cos(theta) - 1) * (g @ g) + 1j * np.sin(theta) * g
            matrix = u @ matrix @ u.conj().T
        for dtype in ("c64", "f64"):
            for source_basis in BASES:
                source = ep.numeric_from_ops(
                    ops, coefficients, basis=source_basis, n_spin_orbitals=4, coeff_dtype=dtype
                )
                source.propagate(first, 0.27)
                for target in BASES:
                    with self.subTest(source=source_basis.name, target=target.name, dtype=dtype):
                        converted = source.to_basis(target)
                        self.assertEqual(converted.basis, target)
                        self.assertEqual(converted.coeff_dtype, dtype)
                        self.assertEqual(converted.n_spin_orbitals, 4)
                        self.assertIsNot(converted, source)
                        # A later gate checks off-diagonal matrix elements as well as diagonal matrix elements.
                        converted.propagate(second, -0.19)
                        for state in range(16):
                            occ = [(state >> i) & 1 for i in range(4)]
                            self.assertAlmostEqual(
                                ep.hf_energy(converted, occ), matrix[state, state].real, places=11
                            )
                        reference = ep.numeric_from_ops(
                            ops,
                            coefficients,
                            basis=source_basis,
                            n_spin_orbitals=4,
                            coeff_dtype=dtype,
                        )
                        reference.propagate(first, 0.27)
                        self.assertEqual(source.n_ops(), reference.n_ops())
                        self.assertAlmostEqual(
                            ep.hf_energy(source, [1, 1, 0, 0]),
                            ep.hf_energy(reference, [1, 1, 0, 0]),
                            places=13,
                        )

    def test_imaginary_time_matches_dense_matrices(self):
        """Compare both propagation paths with the exponential on every Fock-space matrix entry."""
        n = 6
        identity = np.eye(1 << n)
        generators = (
            ep.Operator.g(1, [0], [2]),
            ep.Operator.g(-1, [0], [2]),
            ep.Operator.g(1, [0, 1], [2, 3]),
            ep.Operator.g(-1, [0, 1], [2, 3]),
        )
        operator_strings = (
            [],
            [ep.Operator.g(-1, [4], [5])],
            [ep.Operator.n(5)],
            [ep.Operator.g(-1, [4], [5]), ep.Operator.c(-1, [1], [])],
            [ep.Operator.g(1, [4], [5]), ep.Operator.n(2)],
            [ep.Operator.n(0)],
            [ep.Operator.n(0), ep.Operator.n(2)],
            [ep.Operator.z(0), ep.Operator.z(2)],
            [ep.Operator.g(1, [0, 1], [2, 3])],
            [ep.Operator.g(-1, [0, 1], [2, 3])],
            [ep.Operator.g(1, [0, 1, 4], [2, 3, 5])],
            [ep.Operator.g(1, [0], [2]), ep.Operator.g(-1, [1], [3])],
            [ep.Operator.g(1, [0], [4])],
            [ep.Operator.g(-1, [0], [4]), ep.Operator.n(1)],
        )
        theta = -0.29

        # Compare each string separately so errors in different branches cannot cancel.
        for exc in generators:
            g = operator_matrix(exc, n)
            exponential = identity + (np.cosh(theta) - 1) * (g @ g) - np.sinh(theta) * g
            for index, ops in enumerate(operator_strings):
                expected = exponential @ self._operator_string_matrix(ops, n) @ exponential
                for basis in BASES:
                    with self.subTest(basis=basis.name, sign=exc.sign, operator_string=index):
                        input_terms = ep.numeric_from_ops(
                            [ops], basis=basis, n_spin_orbitals=n, coeff_dtype="f64"
                        )
                        numeric = input_terms.copy()
                        symbolic = input_terms.to_symbolic()
                        numeric.propagate(exc, theta, imaginary_time=True)
                        symbolic.propagate(exc, 0, imaginary_time=True)
                        for terms in (numeric, symbolic.evaluate([theta])):
                            actual = sum(
                                (
                                    term.coefficient
                                    * self._operator_string_matrix(term.operators, n)
                                    for term in terms
                                ),
                                np.zeros((1 << n, 1 << n), dtype=complex),
                            )
                            np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)

    def test_imaginary_time_symbolic_modes_survive_basis_conversion(self):
        """Evaluate a mixed sequence after copying and converting the symbolic terms."""
        exc, next_exc = circuit()[:2]
        parameters = [0.3, -0.2]

        # Compare all target bases with the numeric result for both excitation steps.
        for basis in BASES:
            numeric = ep.numeric_from_ops([[]], basis=basis, n_spin_orbitals=4)
            symbolic = numeric.to_symbolic()
            numeric.propagate(exc, parameters[0], imaginary_time=True)
            numeric.propagate(next_exc, parameters[1])
            symbolic.propagate(exc, 0, imaginary_time=True)
            if basis in (ep.Basis.GN, ep.Basis.GZ):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    symbolic.print_all_terms()
                self.assertIn("cosh", output.getvalue())
            self.assertTrue(
                any(
                    f.imaginary_time
                    for term in symbolic
                    for expression in term.expressions
                    for f in expression.trig_functions
                )
            )
            for target in BASES:
                with self.subTest(source=basis.name, target=target.name):
                    converted = symbolic.copy().to_basis(target)
                    converted.propagate(next_exc, 1)
                    for state in range(16):
                        occupation = [(state >> i) & 1 for i in range(4)]
                        expected = ep.hf_energy(numeric, occupation)
                        self.assertAlmostEqual(
                            ep.calc_energy(converted, parameters, occupation), expected, places=13
                        )

    @staticmethod
    def _operator_string_matrix(operator_string, n):
        matrix = np.eye(1 << n, dtype=complex)
        for op in operator_string:
            matrix = matrix @ operator_matrix(op, n)
        return matrix

    def test_symbolic_basis_conversion_preserves_expressions(self):
        ops, coefficients = sample()
        for source_basis in BASES[:2]:
            source = ep.symbolic_from_ops(ops, coefficients, basis=source_basis, n_spin_orbitals=4)
            source.propagate(circuit()[0], 2)
            for target in BASES:
                converted = source.to_basis(target)
                self.assertEqual(converted.basis, target)
                for theta in (-0.31, 0.0, 0.47):
                    for state in range(16):
                        occ = [(state >> i) & 1 for i in range(4)]
                        angles = [0.0, 0.0, theta]
                        self.assertAlmostEqual(
                            ep.calc_energy(converted, angles, occ),
                            ep.calc_energy(source, angles, occ),
                            places=12,
                        )
                with self.assertRaises(ValueError):
                    converted.evaluate([0.1])
                with self.assertRaises(ValueError):
                    converted.propagate(circuit()[1], 2)
                converted.propagate(circuit()[1], 3)
                reference = source.copy()
                reference.propagate(circuit()[1], 3)
                for state in range(16):
                    occ = [(state >> i) & 1 for i in range(4)]
                    self.assertAlmostEqual(
                        ep.calc_energy(converted, [0, 0, 0.27, -0.19], occ),
                        ep.calc_energy(reference, [0, 0, 0.27, -0.19], occ),
                        places=12,
                    )
                self.assertNotIn(3, source._parameters)

    def test_basis_conversion_boundaries_and_invalid_targets(self):
        for n in (64, 65, 128, 129, 192, 193, 256):
            ops = [[ep.Operator(ep.OpKind.C, -1, [n - 1], [])]]
            available = BASES
            for basis in available:
                source = ep.numeric_from_ops(ops, basis=basis, n_spin_orbitals=n)
                for target in available:
                    converted = source.to_basis(target)
                    for occupied in (0, 1):
                        occ = [0] * n
                        occ[-1] = occupied
                        self.assertAlmostEqual(ep.hf_energy(converted, occ), 1 - 2 * occupied)
        source = ep.numeric_from_ops([[]], [0.7], n_spin_orbitals=0)
        for target in BASES:
            self.assertAlmostEqual(ep.hf_energy(source.to_basis(target), []), 0.7)
        source = ep.numeric_from_ops([[]], [0.7], n_spin_orbitals=2, coeff_dtype="f32")
        for target in BASES[:2]:
            converted = source.to_basis(target)
            self.assertEqual(converted.coeff_dtype, "f32")
            self.assertAlmostEqual(ep.hf_energy(converted, [0, 0]), 0.7, places=6)
        for target in BASES[2:]:
            with self.assertRaises(ValueError):
                source.to_basis(target)
        for target in ("GZ", None, 0):
            with self.assertRaises(TypeError):
                source.to_basis(target)
        tiny = ep.numeric_from_ops([[]], [1e-200], basis=ep.Basis.GN, n_spin_orbitals=1)
        for target in BASES:
            converted = tiny.to_basis(target)
            self.assertEqual(converted.n_ops(), 1)
            self.assertEqual(ep.hf_energy(converted, [0]), 1e-200)
        for basis in BASES:
            empty = ep.numeric_from_ops([], basis=basis, n_spin_orbitals=4)
            for target in BASES:
                self.assertEqual(empty.to_basis(target).n_ops(), 0)

    def test_numeric_bases_match_dense_conjugation(self):
        ops, coefficients = sample()
        matrix = np.zeros((16, 16), dtype=complex)
        for operator_string, coefficient in zip(ops, coefficients):
            term = np.eye(16, dtype=complex)
            for op in operator_string:
                term = term @ operator_matrix(op, 4)
            matrix += coefficient * term
        terms_by_basis = [
            ep.numeric_from_ops(ops, coefficients, basis=basis, n_spin_orbitals=4)
            for basis in BASES
        ]
        for exc, theta in zip(circuit(), [0.27, -0.19, 0.34]):
            g = operator_matrix(exc, 4)
            u = np.eye(16) + (np.cos(theta) - 1) * (g @ g) + 1j * np.sin(theta) * g
            matrix = u @ matrix @ u.conj().T
            for terms in terms_by_basis:
                terms.propagate(exc, theta)
                for state in (0, 1, 3, 5, 10, 15):
                    occ = [(state >> i) & 1 for i in range(4)]
                    self.assertAlmostEqual(
                        ep.hf_energy(terms, occ), matrix[state, state].real, places=11
                    )

    def test_symbolic_modes_match_numeric(self):
        ops, coefficients = sample()
        excitations = circuit()
        generators = [ep.Operator.g(-1, e.lower, e.upper) for e in excitations]
        angles = [0.27, -0.19, 0.34]
        for basis in BASES[:2]:
            for mode in (ep.DoomMode.Off, ep.DoomMode.Dooming, ep.DoomMode.CIDooming):
                symbolic = ep.symbolic_from_ops(ops, coefficients, basis=basis, n_spin_orbitals=4)
                numeric = ep.numeric_from_ops(ops, coefficients, basis=basis, n_spin_orbitals=4)
                ci = ep.CiSpace(generators, [0, 1])
                for i in reversed(range(3)):
                    kwargs = dict(
                        doom_mode=mode,
                        future_generators=list(reversed(generators[:i])),
                        occupied_orbitals=[0, 1],
                        ci_space=ci,
                    )
                    symbolic.propagate(excitations[i], i, **kwargs)
                    numeric.propagate(excitations[i], angles[i], **kwargs)
                    self.assertAlmostEqual(
                        ep.calc_energy(symbolic, angles, [1, 1, 0, 0]),
                        ep.hf_energy(numeric, [1, 1, 0, 0]),
                        places=11,
                    )
                self.assertEqual(symbolic.evaluate(angles).basis, basis)

    def test_exact_dooming_preserves_numeric_energy(self):
        ops, coefficients = sample()
        excitations = circuit()
        generators = [ep.Operator.g(-1, e.lower, e.upper) for e in excitations]
        energies = []
        for basis in BASES:
            for mode in (ep.DoomMode.Off, ep.DoomMode.Dooming, ep.DoomMode.CIDooming):
                terms = ep.numeric_from_ops(ops, coefficients, basis=basis, n_spin_orbitals=4)
                ci = ep.CiSpace(generators, [0, 1])
                for i in reversed(range(3)):
                    terms.propagate(
                        excitations[i],
                        [0.27, -0.19, 0.34][i],
                        doom_mode=mode,
                        future_generators=list(reversed(generators[:i])),
                        occupied_orbitals=[0, 1],
                        ci_space=ci,
                    )
                energies.append(ep.hf_energy(terms, [1, 1, 0, 0]))
        np.testing.assert_allclose(energies, energies[0], atol=2e-12, rtol=0)

    def test_coefficient_ci_zero_threshold(self):
        ops, coefficients = sample()
        excitations = circuit()
        generators = [ep.Operator.g(-1, e.lower, e.upper) for e in excitations]
        angles = [0.27, -0.19, 0.34]
        energies = []
        for basis in BASES:
            terms = ep.numeric_from_ops(ops, coefficients, basis=basis, n_spin_orbitals=4)
            ci = ep.CiSpace.from_excitations_with_parameters(
                generators, [0, 1], angles, ci_coeff_tol=0.0
            )
            for i in reversed(range(3)):
                terms.propagate(
                    excitations[i],
                    angles[i],
                    doom_mode=ep.DoomMode.CIDoomingCoeff,
                    future_generators=list(reversed(generators[:i])),
                    occupied_orbitals=[0, 1],
                    ci_space=ci,
                )
            energies.append(ep.hf_energy(terms, [1, 1, 0, 0]))
            self.assertEqual(len(ci.sizes()), 4)
            self.assertFalse(hasattr(ci, "schrodinger_step_amplitudes"))
        np.testing.assert_allclose(energies, energies[0], atol=2e-12, rtol=0)

    def test_restricted_and_unrestricted_integrals(self):
        one = np.array([[-1.0, 0.13], [0.13, 0.4]])
        two = np.zeros((2, 2, 2, 2))
        two[0, 0, 0, 0] = 0.37
        for basis in BASES:
            restricted = ep.from_integrals(one, two, basis=basis)
            unrestricted = ep.from_integrals_uhf(one, one, two, two, two, basis=basis)
            for terms in (restricted, unrestricted):
                self.assertAlmostEqual(ep.hf_energy(terms, [1, 0, 1, 0]), -1.63, places=12)
                terms.propagate(ep.Operator(ep.OpKind.G, -1, [1, 3], [0, 2]), 0.23)
            self.assertAlmostEqual(
                ep.hf_energy(restricted, [1, 0, 1, 0]),
                ep.hf_energy(unrestricted, [1, 0, 1, 0]),
                places=12,
            )
        symbolic = ep.symbolic_from_integrals_uhf(one, one, two, two, two)
        self.assertAlmostEqual(ep.calc_energy(symbolic, [], [1, 0, 1, 0]), -1.63, places=12)

    def test_zero_angle_and_cancellation(self):
        for basis in BASES:
            op = ep.Operator(ep.OpKind.C, -1, [0], [])
            terms = ep.numeric_from_ops(
                [[op], [op], []], [0.4, -0.4, 0.75], basis=basis, n_spin_orbitals=2
            )
            terms.propagate(ep.Operator(ep.OpKind.G, -1, [1], [0]), 0.0)
            self.assertAlmostEqual(ep.hf_energy(terms, [1, 0]), 0.75)

    def test_supported_dtypes_and_copy(self):
        for basis in BASES:
            for dtype in ("c64", "f64", "f32") if basis in BASES[:2] else ("c64", "f64"):
                terms = ep.numeric_from_ops(
                    [[ep.Operator(ep.OpKind.C, -1, [0], [])]],
                    basis=basis,
                    coeff_dtype=dtype,
                    n_spin_orbitals=2,
                )
                duplicate = terms.copy()
                duplicate.propagate(ep.Operator(ep.OpKind.G, -1, [1], [0]), 0.3)
                self.assertEqual(ep.hf_energy(terms, [1, 0]), -1.0)
                self.assertAlmostEqual(ep.hf_energy(duplicate, [1, 0]), -np.cos(0.6), places=6)
                self.assertEqual(duplicate.coeff_dtype, dtype)

    def test_spin_orbital_word_boundaries(self):
        for basis in BASES:
            n = 256
            for i in (63, 64, n - 1):
                terms = ep.numeric_from_ops(
                    [[ep.Operator(ep.OpKind.C, -1, [i], [])]], basis=basis, n_spin_orbitals=n
                )
                occ = [0] * n
                occ[i] = 1
                self.assertEqual(ep.hf_energy(terms, occ), -1)
            with self.assertRaises(ValueError):
                ep.numeric_from_ops([[ep.Operator(ep.OpKind.C, 1, [n], [])]], basis=basis)

    def test_invalid_requests_do_not_mutate_terms(self):
        terms = ep.numeric_from_ops([[ep.Operator(ep.OpKind.C, -1, [0], [])]], n_spin_orbitals=2)
        exc = ep.Operator(ep.OpKind.G, -1, [1], [0])
        for kwargs in (
            dict(doom_mode=ep.DoomMode.Dooming),
            dict(truncation=ep.TruncationModeGn.GWeight(2)),
            dict(coeff_truncation=1e-8),
            dict(coeff_truncation=ep.CoefficientTruncationMode.Flat(-1.0)),
            dict(coeff_truncation=ep.CoefficientTruncationMode.GWeightScaled(float("nan"))),
            dict(param_value=float("nan")),
            dict(doom_mode=ep.DoomMode.CIDooming, future_generators=[], occupied_orbitals=[0]),
        ):
            args = dict(param_value=0.3)
            args.update(kwargs)
            with self.assertRaises((ValueError, TypeError)):
                terms.propagate(exc, **args)
            self.assertEqual(ep.hf_energy(terms, [1, 0]), -1)
        with self.assertRaises(AttributeError):
            terms.basis = ep.Basis.GZ

    def test_coefficient_truncation_in_every_basis(self):
        exc = ep.Operator(ep.OpKind.G, -1, [1], [0])
        modes = (
            ep.CoefficientTruncationMode.Flat,
            ep.CoefficientTruncationMode.GWeightScaled,
            ep.CoefficientTruncationMode.TotalWeightScaled,
        )
        for make in modes:
            mode = make(0.25)
            self.assertEqual(mode.name, make.__name__)
            self.assertEqual(mode.tolerance, 0.25)
        for basis in BASES:
            for make in modes:
                with self.subTest(basis=basis.name, mode=make.__name__):
                    kept = ep.numeric_from_ops(
                        [[ep.Operator(ep.OpKind.C, -1, [0], [])]], basis=basis, n_spin_orbitals=2
                    )
                    kept.propagate(exc, 0.3, make(0.0))
                    self.assertAlmostEqual(ep.hf_energy(kept, [1, 0]), -np.cos(0.6), places=12)
                    truncated = ep.numeric_from_ops(
                        [[ep.Operator(ep.OpKind.C, -1, [0], [])]], basis=basis, n_spin_orbitals=2
                    )
                    truncated.propagate(exc, 0.3, coeff_truncation=make(10.0))
                    self.assertEqual(ep.hf_energy(truncated, [1, 0]), -1)

    def test_symbolic_rejections_and_conversion(self):
        for basis in BASES[2:]:
            with self.assertRaises(ValueError):
                ep.symbolic_from_ops([[]], basis=basis, coeff_dtype="f32")
            with self.assertRaises(ValueError):
                ep.symbolic_from_ops([[]], basis=basis, n_spin_orbitals=257)
        symbolic = ep.numeric_from_ops(
            [[ep.Operator(ep.OpKind.C, -1, [0], [])]], n_spin_orbitals=2
        ).to_symbolic()
        exc = ep.Operator(ep.OpKind.G, -1, [1], [0])
        with self.assertRaises(ValueError):
            symbolic.propagate(
                exc,
                0,
                doom_mode=ep.DoomMode.CIDoomingCoeff,
                future_generators=[],
                occupied_orbitals=[0],
            )
        symbolic.propagate(exc, 2)
        with self.assertRaises(ValueError):
            symbolic.evaluate([0.3])
        self.assertAlmostEqual(ep.calc_energy(symbolic, [0, 0, 0.3], [1, 0]), -np.cos(0.6))
        with self.assertRaises(ValueError):
            symbolic.propagate(exc, 2)

    def test_lossy_ci_threshold_and_spectators(self):
        context = ep.CiSpace.from_excitations_with_parameters(
            [ep.Operator.g(-1, [1, 2], [0, 2])], [0, 2], [0.3], ci_coeff_tol=0.5
        )
        context.ensure(schrodinger_steps=1)
        self.assertEqual(context.sizes(), [1, 1])
        self.assertFalse(hasattr(context._raw, "amplitudes"))

    def test_ci_sets_are_shared_and_can_shrink(self):
        generators = [ep.Operator.g(-1, [2], [0]), ep.Operator.g(-1, [2], [0])]
        exact = ep.CiSpace.from_excitations(generators, [0])
        saved_determinants = ep.CiSpace.from_excitations_with_parameters(
            generators, [0], [0.7, 0.7], ci_coeff_tol=0.5
        )
        self.assertEqual(exact.sizes(), [1, 2, 2])
        self.assertEqual(saved_determinants.sizes(), [1, 2, 1])
        raw = exact._raw
        for basis in BASES:
            terms = ep.numeric_from_ops(
                [[ep.Operator(ep.OpKind.C, -1, [0], [])]],
                [1.0],
                basis=basis,
                n_spin_orbitals=4,
            )
            for step in reversed(range(2)):
                terms.propagate(
                    ep.Operator(ep.OpKind.G, -1, [2], [0]),
                    0.7,
                    doom_mode=ep.DoomMode.CIDooming,
                    future_generators=list(reversed(generators[:step])),
                    occupied_orbitals=[0],
                    ci_space=exact,
                )
            self.assertIs(exact._raw, raw)
            self.assertAlmostEqual(ep.hf_energy(terms, [1, 0, 0, 0]), -np.cos(2.8), places=12)

    def test_ci_amplitude_threshold_uses_magnitude(self):
        generators = [ep.Operator.g(-1, [2], [0])]
        saved_determinants = ep.CiSpace.from_excitations_with_parameters(
            generators, [0], [np.arcsin(0.4)], ci_coeff_tol=0.3
        )
        self.assertEqual(saved_determinants.sizes(), [1, 2])
        with self.assertRaises(ValueError):
            ep.CiSpace.from_excitations_with_parameters(generators, [0], [0.3], ci_coeff_tol=-0.1)
        with self.assertRaises(ValueError):
            ep.CiSpace.from_excitations(generators, [0], max_strings=1)

    def test_chunking_preserves_step_sources(self):
        ops, coefficients = sample()
        previous = os.environ.get("EP_PROPAGATION_CHUNK_SIZE")
        try:
            for basis in BASES:
                energies = []
                for chunk in ("20000000", "3"):
                    os.environ["EP_PROPAGATION_CHUNK_SIZE"] = chunk
                    terms = ep.numeric_from_ops(ops, coefficients, basis=basis, n_spin_orbitals=4)
                    for exc, theta in zip(circuit(), [0.27, -0.19, 0.34]):
                        terms.propagate(exc, theta)
                    energies.append(ep.hf_energy(terms, [1, 1, 0, 0]))
                self.assertAlmostEqual(*energies, places=11)
        finally:
            if previous is None:
                os.environ.pop("EP_PROPAGATION_CHUNK_SIZE", None)
            else:
                os.environ["EP_PROPAGATION_CHUNK_SIZE"] = previous

    def test_diagnostics(self):
        exc = ep.Operator(ep.OpKind.G, -1, [1], [0])
        for basis in BASES:
            terms = ep.numeric_from_ops(
                [[ep.Operator(ep.OpKind.C, -1, [0], [])]], basis=basis, n_spin_orbitals=2
            )
            result = terms.propagate(exc, 0.3)
            self.assertIsInstance(terms.stats(), dict)
            if basis == ep.Basis.GZ:
                self.assertIsInstance(terms.weight_joint(), dict)
            self.assertIsNone(result)

    def test_gc_storage_layout_follows_basis_through_conversions(self):
        ops, coefficients = sample()
        terms_by_basis = [
            (
                basis,
                ep.numeric_from_ops(
                    ops, coefficients, basis=basis, n_spin_orbitals=4, coeff_dtype="f64"
                ),
            )
            for basis in BASES[:2]
        ]
        sizes = {basis.name: terms.stats()["term_bytes"] for basis, terms in terms_by_basis}
        self.assertLess(sizes[ep.Basis.Ternary.name], sizes[ep.Basis.Quinary.name])
        for source_basis, source in terms_by_basis:
            for target in BASES[:2]:
                with self.subTest(source=source_basis.name, target=target.name):
                    c_only = ep._rs.filter_c_only_numeric_gc(source._raw)
                    stats = ep._rs.numeric_terms_stats_gc(c_only, True)
                    self.assertEqual(stats["term_bytes"], sizes[source_basis.name])
                    numeric = source.to_basis(target)
                    symbolic = source.to_symbolic().to_basis(target)
                    self.assertEqual(numeric.stats()["term_bytes"], sizes[target.name])
                    self.assertEqual(
                        symbolic.evaluate([]).stats()["term_bytes"], sizes[target.name]
                    )
                    self.assertEqual(
                        numeric.to_symbolic().evaluate([]).stats()["term_bytes"],
                        sizes[target.name],
                    )

    def test_native_basis_names(self):
        operators, coefficients = sample()
        for basis, suffix in zip(BASES, ("Gc", "Gc", "Gn", "Gz")):
            with self.subTest(basis=basis):
                numeric = ep.numeric_from_ops(
                    operators, coefficients, basis=basis, n_spin_orbitals=4
                )
                symbolic = numeric.to_symbolic()
                numeric_type = getattr(ep._rs, f"NumericTerms{suffix}")
                symbolic_suffix = "Gc" if suffix == "Gc" else "GnGz"
                symbolic_type = getattr(ep._rs, f"SymbolicTerms{symbolic_suffix}")
                self.assertIs(type(numeric._raw), numeric_type)
                self.assertEqual(numeric_type.__name__, f"NumericTerms{suffix}")
                self.assertIs(type(symbolic._raw), symbolic_type)
                self.assertEqual(symbolic_type.__name__, f"SymbolicTerms{symbolic_suffix}")
                self.assertIs(type(symbolic.evaluate([])._raw), numeric_type)
                truncation_type = getattr(ep, f"TruncationMode{suffix}")
                self.assertEqual(truncation_type.__name__, f"TruncationMode{suffix}")

    def test_public_exports(self):
        for internal in (
            "propagate_gc",
            "SymbolicTermsGc",
            "NumericTermsGc",
            "propagate_gn",
            "propagate_gz",
        ):
            self.assertTrue(hasattr(ep._rs, internal), internal)
            self.assertFalse(hasattr(ep, internal), internal)
        self.assertEqual(ep.DoomMode.CIDoomingCoeff.name, "CIDoomingCoeff")
        for name in ep.__all__:
            self.assertTrue(hasattr(ep, name), name)


if __name__ == "__main__":
    unittest.main()
