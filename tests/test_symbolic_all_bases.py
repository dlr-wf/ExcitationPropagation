"""Check symbolic expressions against numeric operators in every basis."""

import unittest

import numpy as np

import excitationpropagation as ep

BASES = (ep.Basis.Ternary, ep.Basis.Quinary, ep.Basis.GN, ep.Basis.GZ)
ANGLES = ([0.0, 0.0, 0.0], [0.23, -0.41, 0.18], [-0.7, 0.62, 1.1])


def operators():
    """Return disjoint operator strings containing C-only, G-containing, and identity terms."""
    return [
        [ep.Operator(ep.OpKind.C, -1, [0], [])],
        [ep.Operator(ep.OpKind.G, 1, [0], [2]), ep.Operator(ep.OpKind.C, 1, [1], [])],
        [ep.Operator(ep.OpKind.C, 1, [0], [1]), ep.Operator(ep.OpKind.C, -1, [2], [])],
        [ep.Operator(ep.OpKind.G, 1, [0, 1], [2, 3])],
        [],
    ]


def excitations():
    """Return a circuit in forward Schrödinger propagation order."""
    return [
        ep.Operator(ep.OpKind.G, -1, [2], [0]),
        ep.Operator(ep.OpKind.G, -1, [3], [1]),
        ep.Operator(ep.OpKind.G, -1, [2, 3], [0, 1]),
    ]


def coefficient_table(terms):
    """Return every numeric coefficient in a common parity representation."""
    if terms.coeff_dtype == "f32":
        symbolic = terms.to_symbolic().to_basis(ep.Basis.Quinary)
        return {
            tuple(
                (op.op_kind.name, op.sign, tuple(op.lower), tuple(op.upper)) for op in term.ops
            ): sum(term.coeffs)
            for term in symbolic._raw.get_terms()
        }
    gz = terms.to_basis(ep.Basis.GZ)
    return {
        (tuple(lo), tuple(hi), tuple(z), sign): complex(real, imag)
        for lo, hi, z, sign, real, imag in ep._rs.export_ops_gz(gz._raw)
    }


class SymbolicAllBasesTests(unittest.TestCase):
    def assert_terms_equal(self, actual, expected, places=11):
        """Compare every operator coefficient, including missing zero entries."""
        actual = coefficient_table(actual)
        expected = coefficient_table(expected)
        for key in actual.keys() | expected.keys():
            self.assertAlmostEqual(abs(actual.get(key, 0) - expected.get(key, 0)), 0, places=places)

    def propagate_circuit(self, terms, angles=None, doom=ep.DoomMode.Off, truncation=None):
        """Apply a circuit in reverse order with the matching reachability context."""
        circuit = excitations()
        generators = [ep.Operator.g(-1, e.lower, e.upper) for e in circuit]
        ci = ep.CiSpace(generators, [0, 1]) if doom == ep.DoomMode.CIDooming else None
        for i in reversed(range(len(circuit))):
            kwargs = {"truncation": truncation}
            if doom != ep.DoomMode.Off:
                kwargs.update(
                    doom_mode=doom,
                    future_generators=list(reversed(generators[:i])),
                    occupied_orbitals=[0, 1],
                    ci_space=ci,
                )
            elif terms.basis == ep.Basis.GN:
                kwargs["occupied_orbitals"] = [0, 1]
            if angles is None:
                terms.propagate(circuit[i], i, **kwargs)
            else:
                terms.propagate(circuit[i], angles[i], **kwargs)
        return terms

    def test_full_coefficients_every_basis_dtype_and_exact_doom_mode(self):
        for dtype in ("c64", "f64"):
            coefficients = [0.6, -0.24, 0.17, 0.09, 0.31]
            if dtype == "c64":
                coefficients[1] += 0.13j
                coefficients[4] -= 0.07j
            for basis in BASES:
                for doom in (ep.DoomMode.Off, ep.DoomMode.Dooming, ep.DoomMode.CIDooming):
                    with self.subTest(dtype=dtype, basis=basis.name, doom=doom.name):
                        initial = ep.numeric_from_ops(
                            operators(),
                            coefficients,
                            basis=basis,
                            coeff_dtype=dtype,
                            n_spin_orbitals=4,
                        )
                        symbolic = self.propagate_circuit(initial.to_symbolic(), doom=doom)
                        constructed = ep.symbolic_from_ops(
                            operators(),
                            coefficients,
                            basis=basis,
                            coeff_dtype=dtype,
                            n_spin_orbitals=4,
                        )
                        self.propagate_circuit(constructed, doom=doom)
                        for angles in ANGLES:
                            numeric = self.propagate_circuit(initial.copy(), angles, doom)
                            self.assert_terms_equal(symbolic.evaluate(angles), numeric)
                            self.assert_terms_equal(constructed.evaluate(angles), numeric)
                            self.assertEqual(symbolic.evaluate(angles).coeff_dtype, dtype)

    def test_restricted_and_uhf_constructors(self):
        one = np.array([[-0.8, 0.21], [0.21, 0.1]])
        two = np.zeros((2, 2, 2, 2))
        # p,s share one electron coordinate and q,r share the other, so this is (00|11).
        two[0, 1, 1, 0] = two[1, 0, 0, 1] = 0.43
        two[0, 0, 0, 0] = 0.57
        two[1, 1, 1, 1] = 0.39
        for dtype in ("c64", "f64"):
            h = one.astype(complex)
            if dtype == "c64":
                h[0, 1] += 0.08j
                h[1, 0] -= 0.08j
            for basis in BASES:
                for uhf in (False, True):
                    args = (h, h * 0.9, two, two * 0.8, two * 1.1) if uhf else (h, two)
                    make_numeric = ep.from_integrals_uhf if uhf else ep.from_integrals
                    make_symbolic = (
                        ep.symbolic_from_integrals_uhf if uhf else ep.symbolic_from_integrals
                    )
                    for doom in (ep.DoomMode.Off, ep.DoomMode.Dooming, ep.DoomMode.CIDooming):
                        with self.subTest(dtype=dtype, basis=basis.name, uhf=uhf, doom=doom.name):
                            numeric = make_numeric(*args, basis=basis, coeff_dtype=dtype)
                            symbolic = make_symbolic(*args, basis=basis, coeff_dtype=dtype)
                            self.assert_terms_equal(symbolic.evaluate([]), numeric)
                            self.propagate_circuit(symbolic, doom=doom)
                            for angles in ANGLES[1:]:
                                reference = self.propagate_circuit(numeric.copy(), angles, doom)
                                self.assert_terms_equal(symbolic.evaluate(angles), reference)

    def test_all_symbolic_basis_conversions_preserve_expressions_and_continue_propagation(self):
        circuit = excitations()
        for dtype in ("c64", "f64"):
            coefficients = [0.6, -0.24, 0.17, 0.09, 0.31]
            if dtype == "c64":
                coefficients[1] += 0.13j
            for source_basis in BASES:
                source = ep.symbolic_from_ops(
                    operators(),
                    coefficients,
                    basis=source_basis,
                    coeff_dtype=dtype,
                    n_spin_orbitals=4,
                )
                source.propagate(circuit[1], 1)
                source_pairs = source.n_pairs()
                for target in BASES:
                    with self.subTest(dtype=dtype, source=source_basis.name, target=target.name):
                        converted = source.to_basis(target)
                        copy = converted.copy()
                        converted.propagate(circuit[0], 0)
                        self.assertEqual(source.n_pairs(), source_pairs)
                        for angles in ANGLES:
                            expected = source.evaluate(angles).to_basis(target)
                            self.assert_terms_equal(copy.evaluate(angles), expected)
                            expected.propagate(circuit[0], angles[0])
                            self.assert_terms_equal(converted.evaluate(angles), expected)
                        with self.assertRaises(ValueError):
                            converted.propagate(circuit[1], 1)

    def test_weight_truncation_matches_numeric_for_every_basis(self):
        gc = ep.TruncationModeGc
        gn = ep.TruncationModeGn
        gz = ep.TruncationModeGz
        settings = [
            (
                ep.Basis.Ternary,
                [
                    gc.GWeight(0),
                    gc.CWeight(0),
                    gc.TotalWeight(1),
                    gc.MajoranaWeightPaired(2),
                    gc.TotalWeightPaired(1),
                ],
            ),
            (
                ep.Basis.Quinary,
                [
                    gc.GWeight(0),
                    gc.CWeight(0),
                    gc.TotalWeight(1),
                    gc.MajoranaWeightPaired(2),
                    gc.TotalWeightPaired(1),
                ],
            ),
            (
                ep.Basis.GN,
                [
                    gn.GWeight(0),
                    gn.NWeight(0),
                    gn.TotalWeight(1),
                    gn.NWeightVirtual(0),
                    gn.GWeightNWeightVirtual(2, 0),
                    gn.MajoranaWeight(2),
                    gn.MajoranaWeightPaired(2),
                ],
            ),
            (
                ep.Basis.GZ,
                [
                    gz.GWeight(0),
                    gz.ZWeight(0),
                    gz.GWeightZWeight(2, 0),
                    gz.TotalWeight(1),
                    gz.MajoranaWeight(2),
                    gz.MajoranaWeightPaired(2),
                    gz.MajoranaWeightPairedZThreshold(2, 0),
                ],
            ),
        ]
        for basis, modes in settings:
            for truncation in modes:
                for doom in (ep.DoomMode.Off, ep.DoomMode.Dooming, ep.DoomMode.CIDooming):
                    with self.subTest(basis=basis.name, truncation=truncation.name, doom=doom.name):
                        initial = ep.numeric_from_ops(
                            operators(),
                            [0.6, -0.24, 0.17, 0.09, 0.31],
                            basis=basis,
                            n_spin_orbitals=4,
                        )
                        symbolic = self.propagate_circuit(
                            initial.to_symbolic(), doom=doom, truncation=truncation
                        )
                        numeric = self.propagate_circuit(
                            initial.copy(), ANGLES[1], doom, truncation
                        )
                        self.assert_terms_equal(symbolic.evaluate(ANGLES[1]), numeric)

    def test_dooming_truncates_terms_and_preserves_reference_energy(self):
        for basis in BASES:
            kwargs = dict(basis=basis, n_spin_orbitals=4)
            source = ep.symbolic_from_ops(
                [
                    [ep.Operator(ep.OpKind.G, 1, [1], [3])],
                    [ep.Operator(ep.OpKind.C, -1, [0], [])],
                    [],
                ],
                [0.4, 0.7, 0.2],
                **kwargs,
            )
            excitation = ep.Operator(ep.OpKind.G, -1, [2], [0])
            off = source.copy()
            off.propagate(excitation, 0)
            for doom in (ep.DoomMode.Dooming, ep.DoomMode.CIDooming):
                with self.subTest(basis=basis.name, doom=doom.name):
                    doomed = source.copy()
                    doomed.propagate(
                        excitation,
                        0,
                        doom_mode=doom,
                        future_generators=[],
                        occupied_orbitals=[0, 1],
                        ci_space=ep.CiSpace([ep.Operator.g(-1, [2], [0])], [0, 1]),
                    )
                    self.assertLess(doomed.n_ops(), off.n_ops())
                    for angle in (-0.31, 0, 0.63):
                        self.assertAlmostEqual(
                            ep.calc_energy(doomed, [angle], [1, 1, 0, 0]),
                            ep.calc_energy(off, [angle], [1, 1, 0, 0]),
                            places=12,
                        )

    def test_ci_dooming_detects_correlated_determinants_in_every_basis(self):
        double = ep.Operator(ep.OpKind.G, -1, [2, 3], [0, 1])
        current = ep.Operator(ep.OpKind.G, -1, [3], [1])
        generators = [
            ep.Operator.g(-1, double.lower, double.upper),
            ep.Operator.g(-1, current.lower, current.upper),
        ]
        for basis in BASES:
            source = ep.symbolic_from_ops(
                [[ep.Operator(ep.OpKind.G, 1, [0], [2])], []],
                [0.7, 0.2],
                basis=basis,
                n_spin_orbitals=4,
            )
            structural = source.copy()
            structural.propagate(
                current,
                1,
                doom_mode=ep.DoomMode.Dooming,
                future_generators=[generators[0]],
                occupied_orbitals=[0, 1],
            )
            exact = source.copy()
            exact.propagate(
                current,
                1,
                doom_mode=ep.DoomMode.CIDooming,
                future_generators=[generators[0]],
                occupied_orbitals=[0, 1],
                ci_space=ep.CiSpace(generators, [0, 1]),
            )
            self.assertLess(exact.n_ops(), structural.n_ops())
            structural.propagate(double, 0)
            exact.propagate(double, 0)
            for angles in ANGLES:
                self.assertAlmostEqual(
                    ep.calc_energy(exact, angles, [1, 1, 0, 0]),
                    ep.calc_energy(structural, angles, [1, 1, 0, 0]),
                    places=12,
                )

    def test_coefficient_mode_boundaries_use_complete_complex_prefactors(self):
        excitation = ep.Operator(ep.OpKind.G, -1, [1], [0])
        for basis, dtype, coefficient in [
            (basis, dtype, coefficient)
            for basis in BASES
            for dtype, coefficient in (("c64", 0.4 + 0.3j), ("f64", 0.5))
        ] + [(basis, "f32", 0.5) for basis in BASES[:2]]:
            # The G prefactor has magnitude 0.5 and the G weight is 2.
            # The prefactor for the string without G is 0.25 in GZ and 0.5 in the other bases.
            for name, make in (
                ("Flat", ep.CoefficientTruncationMode.Flat),
                ("GWeightScaled", ep.CoefficientTruncationMode.GWeightScaled),
                ("TotalWeightScaled", ep.CoefficientTruncationMode.TotalWeightScaled),
            ):
                with self.subTest(basis=basis.name, dtype=dtype, mode=name):
                    terms = ep.symbolic_from_ops(
                        [[ep.Operator(ep.OpKind.C, -1, [0], [])]],
                        [coefficient],
                        basis=basis,
                        coeff_dtype=dtype,
                        n_spin_orbitals=2,
                    )
                    terms.propagate(excitation, 0, coeff_truncation=make(0.25))
                    keep_g = name == "Flat"
                    keep_without_g = basis != ep.Basis.GZ and not (
                        basis in BASES[:2] and name == "TotalWeightScaled"
                    )
                    for angle in (-0.6, 0.0, 0.31):
                        operator_strings = [[ep.Operator(ep.OpKind.C, -1, [0], [])]]
                        coefficients = [coefficient]
                        if keep_g:
                            operator_strings.append([ep.Operator(ep.OpKind.G, 1, [0], [1])])
                            coefficients.append(-coefficient * np.sin(2 * angle))
                        if keep_without_g:
                            operator_strings.append([ep.Operator(ep.OpKind.C, -1, [0], [1])])
                            coefficients.append(coefficient * (np.cos(2 * angle) - 1))
                        expected = ep.numeric_from_ops(
                            operator_strings,
                            coefficients,
                            basis=basis,
                            coeff_dtype=dtype,
                            n_spin_orbitals=2,
                        )
                        self.assert_terms_equal(
                            terms.evaluate([angle]), expected, places=6 if dtype == "f32" else 11
                        )

    def test_exact_cancellation_keeps_the_unpropagated_operator(self):
        excitation = ep.Operator(ep.OpKind.G, -1, [1], [0])
        for basis in BASES:
            initial = ep.numeric_from_ops(
                [[ep.Operator(ep.OpKind.C, -1, [0], [])], [ep.Operator(ep.OpKind.C, -1, [1], [])]],
                [1.0, 1.0],
                basis=basis,
                n_spin_orbitals=2,
            )
            for make in (
                ep.CoefficientTruncationMode.Flat,
                ep.CoefficientTruncationMode.GWeightScaled,
                ep.CoefficientTruncationMode.TotalWeightScaled,
            ):
                symbolic = initial.to_symbolic()
                symbolic.propagate(excitation, 0, coeff_truncation=make(0.25))
                for angle in (-0.31, 0.0, 0.63):
                    self.assert_terms_equal(symbolic.evaluate([angle]), initial)

    def test_coefficient_modes_validate_types_and_thresholds(self):
        excitation = ep.Operator(ep.OpKind.G, -1, [1], [0])
        for basis in BASES:
            terms = ep.symbolic_from_ops([[]], basis=basis, n_spin_orbitals=2)
            with self.assertRaises(TypeError):
                terms.propagate(excitation, 0, coeff_truncation=0.1)
            for make in (
                ep.CoefficientTruncationMode.Flat,
                ep.CoefficientTruncationMode.GWeightScaled,
                ep.CoefficientTruncationMode.TotalWeightScaled,
            ):
                for tolerance in (-0.1, float("nan"), float("inf")):
                    with self.assertRaises(ValueError):
                        terms.propagate(excitation, 0, coeff_truncation=make(tolerance))
            terms.propagate(excitation, 0, coeff_truncation=ep.CoefficientTruncationMode.Flat(100))
            self.assertEqual(terms.n_pairs(), 1)
            self.assertAlmostEqual(ep.calc_energy(terms, [0.3], [1, 0]), 1)

    def test_gc_weight_truncation_counts_no_overlap_operators(self):
        """Truncate branches whose summed G or C weight exceeds the threshold."""
        excitation = ep.Operator(ep.OpKind.G, -1, [2, 3], [4, 5])
        for basis in BASES[:2]:
            for kind, mode in (
                (ep.OpKind.G, ep.TruncationModeGc.GWeight),
                (ep.OpKind.C, ep.TruncationModeGc.CWeight),
            ):
                other = ep.OpKind.C if kind == ep.OpKind.G else ep.OpKind.G
                source = [
                    [
                        ep.Operator(kind, -1, [0], [1]),
                        ep.Operator(other, 1, [2], [6]),
                    ]
                ]
                initial = ep.numeric_from_ops(source, basis=basis, n_spin_orbitals=8)

                def weights(terms):
                    return [
                        sum(len(op.lower) + len(op.upper) for op in term.ops if op.op_kind == kind)
                        for term in terms.to_symbolic()._raw.get_terms()
                    ]

                with self.subTest(basis=basis.name, kind=kind.name):
                    untruncated = initial.copy()
                    untruncated.propagate(excitation, 0.3)
                    self.assertGreater(max(weights(untruncated)), 4)
                    numeric = initial.copy()
                    numeric.propagate(excitation, 0.3, truncation=mode(4))
                    self.assertLessEqual(max(weights(numeric)), 4)
                    symbolic = initial.to_symbolic()
                    symbolic.propagate(excitation, 0, truncation=mode(4))
                    evaluated = symbolic.evaluate([0.3])
                    self.assertLessEqual(max(weights(evaluated)), 4)
                    self.assert_terms_equal(evaluated, numeric)

    def test_gn_gz_width_and_public_validation(self):
        for basis in BASES[2:]:
            source = ep.symbolic_from_ops(
                [[ep.Operator(ep.OpKind.C, -1, [0], [])]], basis=basis, n_spin_orbitals=256
            )
            source.propagate(ep.Operator(ep.OpKind.G, -1, [255], [0]), 0)
            numeric = ep.numeric_from_ops(
                [[ep.Operator(ep.OpKind.C, -1, [0], [])]], basis=basis, n_spin_orbitals=256
            )
            numeric.propagate(ep.Operator(ep.OpKind.G, -1, [255], [0]), 0.3)
            self.assert_terms_equal(source.evaluate([0.3]), numeric)
            converted = source.to_basis(ep.Basis.Ternary).evaluate([0.3])
            occupation = [1] + [0] * 255
            self.assertAlmostEqual(
                ep.hf_energy(converted, occupation), ep.hf_energy(numeric, occupation)
            )
            with self.assertRaises(ValueError):
                source.evaluate([])
            with self.assertRaises(ValueError):
                source.propagate(
                    ep.Operator(ep.OpKind.G, -1, [255], [0]),
                    1,
                    truncation=ep.TruncationModeGc.GWeight(2),
                )
            with self.assertRaises(ValueError):
                source.propagate(
                    ep.Operator(ep.OpKind.G, -1, [255], [0]),
                    1,
                    doom_mode=ep.DoomMode.CIDoomingCoeff,
                    future_generators=[],
                    occupied_orbitals=[0],
                )
        terms = ep.symbolic_from_ops([[]], basis=ep.Basis.GN, n_spin_orbitals=2)
        with self.assertRaises(ValueError):
            terms.propagate(
                ep.Operator(ep.OpKind.G, -1, [1], [0]),
                0,
                truncation=ep.TruncationModeGn.NWeightVirtual(0),
            )
        for basis in BASES[:2]:
            source = ep.symbolic_from_ops(
                operators(), basis=basis, coeff_dtype="f32", n_spin_orbitals=4
            )
            source.propagate(excitations()[0], 0)
            self.assertEqual(source.evaluate([0.2]).coeff_dtype, "f32")
            with self.assertRaises(ValueError):
                source.to_basis(ep.Basis.GN)


if __name__ == "__main__":
    unittest.main()
