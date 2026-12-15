"""Check symbolic GC statistics and energies against inspected terms and numeric evaluation."""

import unittest
from collections import Counter, defaultdict

import excitationpropagation as ep


class SymbolicGcDiagnosticsTests(unittest.TestCase):
    """Check both GC bases and each coefficient type through the Python bindings."""

    def test_statistics_and_energy_match_term_snapshots(self):
        """Compare string sizes and grouped trig counts with independent snapshot counts."""
        for basis in (ep.Basis.Ternary, ep.Basis.Quinary):
            for dtype in ("f32", "f64", "c64"):
                with self.subTest(basis=basis.name, dtype=dtype):
                    # Include identity, N, and a string containing 2 C operators.
                    terms = ep.symbolic_from_ops(
                        [
                            [],
                            [ep.Operator.n(0)],
                            [ep.Operator.c(1, [0], [2]), ep.Operator.c(-1, [1], [3])],
                        ],
                        [0.125, 0.5, -0.25],
                        basis=basis,
                        coeff_dtype=dtype,
                        n_spin_orbitals=4,
                    )
                    terms.propagate(ep.Operator.g(-1, [2], [0]), 0)
                    terms.propagate(ep.Operator.g(-1, [3], [1]), 1)

                    # Calculate every statistics field from the public term snapshots.
                    snapshots = list(terms)
                    lengths = [len(term.operators) for term in snapshots]
                    weights = [
                        sum(len(op.lower) + len(op.upper) for op in term.operators)
                        for term in snapshots
                    ]
                    differences = [length - weight for length, weight in zip(lengths, weights)]
                    stats = terms._raw.get_stats()
                    self.assertEqual(stats.n_pairs_list, [len(t.expressions) for t in snapshots])
                    self.assertEqual(stats.op_lengths_list, lengths)
                    self.assertEqual(stats.op_weights_list, weights)
                    self.assertEqual(stats.op_lens_minus_weights_list, differences)
                    for keys, actual in (
                        (lengths, stats.trig_function_counts_by_string_length),
                        (weights, stats.trig_function_counts_by_total_weight),
                        (differences, stats.trig_function_counts_by_length_minus_weight),
                    ):
                        expected = defaultdict(Counter)
                        for key, term in zip(keys, snapshots):
                            for expression in term.expressions:
                                for function in expression.trig_functions:
                                    expected[key][function.kind] += 1
                        self.assertEqual(actual, dict(expected))

                    # Compare symbolic energies with evaluation into numeric terms at several angles.
                    for angles in ([0.0, 0.0], [0.31, -0.47], [-0.9, 0.7]):
                        numeric = terms.evaluate(angles)
                        tolerance = 1e-6 if dtype == "f32" else 1e-12
                        self.assertAlmostEqual(
                            ep.calc_energy(terms, angles, [1, 1, 0, 0], 0.125),
                            ep.hf_energy(numeric, [1, 1, 0, 0], 0.125),
                            delta=tolerance,
                        )

    def test_inspection_and_statistics_across_gc_conversions(self):
        """Check concrete GC terms before propagation and through both basis conversions."""
        for basis in (ep.Basis.Ternary, ep.Basis.Quinary):
            for dtype in ("f32", "f64", "c64"):
                with self.subTest(basis=basis.name, dtype=dtype):
                    terms = ep.symbolic_from_ops(
                        [[], [ep.Operator.n(0)], [ep.Operator.n(0)]],
                        [0.125, 0.5, 0.25],
                        basis=basis,
                        coeff_dtype=dtype,
                        n_spin_orbitals=2,
                    )
                    for propagated in (False, True):
                        if propagated:
                            terms.propagate(ep.Operator.g(-1, [1], [0]), 2)
                        for target in (ep.Basis.Ternary, ep.Basis.Quinary, basis):
                            converted = terms.to_basis(target)
                            snapshots = list(converted)
                            stats = converted._raw.get_stats()
                            self.assertEqual(len(snapshots), converted.n_ops())
                            self.assertEqual(
                                stats.n_pairs_list, [len(t.expressions) for t in snapshots]
                            )
                            self.assertEqual(
                                stats.op_lengths_list, [len(t.operators) for t in snapshots]
                            )
                            for angle in (0.0, 0.37, -0.51):
                                parameters = [0.0, 0.0, angle]
                                self.assertAlmostEqual(
                                    ep.calc_energy(converted, parameters, [1, 0]),
                                    ep.calc_energy(terms, parameters, [1, 0]),
                                    delta=1e-6 if dtype == "f32" else 1e-12,
                                )
                            terms = converted


if __name__ == "__main__":
    unittest.main()
