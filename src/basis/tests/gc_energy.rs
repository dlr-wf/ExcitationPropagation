use super::*;
use crate::basis::Basis;
use crate::operator::{COperator, GOperator, Operator};
use crate::trig::{TrigFunction, TrigKind};
use num_complex::Complex;

/// Check compact symbolic expectations against explicit occupation formulas and numeric evaluation.
fn check_symbolic_energy<C: Coeff>() {
    // Include identity, both C signs, a G string, a CG string, and a high spin-orbital index.
    let strings = vec![
        vec![],
        // C(1)_{{0}}^{{127}}
        vec![Operator::C(COperator {
            sign: 1,
            lower: vec![0],
            upper: vec![127],
        })],
        // C(-1)_{{1}}^{∅}
        vec![Operator::C(COperator {
            sign: -1,
            lower: vec![1],
            upper: vec![],
        })],
        // G(1)_{{2}}^{{3}}
        vec![Operator::G(GOperator {
            sign: 1,
            lower: vec![2],
            upper: vec![3],
        })],
        vec![
            // C(1)_{{0}}^{{1}}
            Operator::C(COperator {
                sign: 1,
                lower: vec![0],
                upper: vec![1],
            }),
            // G(-1)_{{2}}^{{3}}
            Operator::G(GOperator {
                sign: -1,
                lower: vec![2],
                upper: vec![3],
            }),
        ],
    ];
    let mut occupations = vec![0.0; 128];
    occupations[0] = 0.25;
    occupations[1] = 0.25;
    occupations[127] = 0.5;
    let angles: [f64; 2] = [0.31, -0.47];
    let constant = 0.125;

    // Use mixed constant and multiplied trig expressions with exactly representable prefactors.
    for basis in [Basis::Ternary, Basis::Quinary] {
        let mut terms = SymbolicTermsGc::<C>::with_basis(basis);
        let mut trig = crate::trig::TrigTree::new();
        let first = trig.push_nodes(&[TrigFunction::new(TrigKind::S2, 0)], &[TRIG_ROOT]);
        let leaf = trig.push_nodes(&[TrigFunction::new(TrigKind::C1, 1)], &[first]);
        for ops in &strings {
            terms.add(
                ops.clone(),
                TRIG_ROOT,
                C::from_complex(Complex::new(2.0, 0.0)),
            );
            terms.add(ops.clone(), leaf, C::from_complex(Complex::new(-0.5, 0.0)));
        }

        terms.set_trig(trig);

        // Calculate expectations independently from the supplied occupations.
        let expectations = [1.0, 0.5, 0.5, 0.0, 0.0];
        let trig_value = (2.0 * angles[0]).sin() * (angles[1].cos() - 1.0);
        let expected = constant + (2.0 - 0.5 * trig_value) * expectations.iter().sum::<f64>();
        assert!(
            (symbolic_energy_gc(&terms, &angles, &occupations, constant) - expected).abs() < 1e-12
        );
        assert!(
            (symbolic_hf_energy_gc(&terms, &occupations, constant) - (constant + 3.0)).abs()
                < 1e-12
        );
        let numeric = crate::basis::gc_conversion::evaluate(&terms, &angles).unwrap();
        let numeric_energy =
            numeric_hf_energy_with_cancellation_gc(&numeric, &occupations, constant).0;
        let tolerance = if std::mem::size_of::<C>() == 4 {
            1e-6
        } else {
            1e-12
        };
        assert!((numeric_energy - expected).abs() < tolerance);

        // Check every grouped energy field, including constant and angle-dependent contributions.
        let stats = symbolic_energy_with_stats_gc(&terms, &angles, &occupations, constant);
        assert!((stats.energy - expected).abs() < 1e-12);
        for (actual, expected) in [
            (
                &stats.energy_by_string_length,
                vec![(0, 2.0 - 0.5 * trig_value), (1, 2.0 - 0.5 * trig_value)],
            ),
            (
                &stats.energy_by_total_weight,
                vec![
                    (0, 2.0 - 0.5 * trig_value),
                    (1, 1.0 - 0.25 * trig_value),
                    (2, 1.0 - 0.25 * trig_value),
                ],
            ),
            (
                &stats.constant_energy_by_string_length,
                vec![(0, 2.0), (1, 2.0)],
            ),
            (
                &stats.constant_energy_by_total_weight,
                vec![(0, 2.0), (1, 1.0), (2, 1.0)],
            ),
            (
                &stats.parameter_dependent_energy_by_string_length,
                vec![(0, -0.5 * trig_value), (1, -0.5 * trig_value)],
            ),
            (
                &stats.parameter_dependent_energy_by_total_weight,
                vec![
                    (0, -0.5 * trig_value),
                    (1, -0.25 * trig_value),
                    (2, -0.25 * trig_value),
                ],
            ),
        ] {
            assert_eq!(actual.len(), expected.len());
            for (key, value) in expected {
                assert!((actual[&key] - value).abs() < 1e-12);
            }
        }
        for (actual, expected) in [
            (
                &stats.energy_by_length_minus_weight,
                vec![(0, 3.0 - 0.75 * trig_value), (-1, 1.0 - 0.25 * trig_value)],
            ),
            (
                &stats.constant_energy_by_length_minus_weight,
                vec![(0, 3.0), (-1, 1.0)],
            ),
            (
                &stats.parameter_dependent_energy_by_length_minus_weight,
                vec![(0, -0.75 * trig_value), (-1, -0.25 * trig_value)],
            ),
        ] {
            assert_eq!(actual.len(), expected.len());
            for (key, value) in expected {
                assert!((actual[&key] - value).abs() < 1e-12);
            }
        }
    }
}

/// Exercise both GC bases with all numeric coefficient representations.
#[test]
fn compact_symbolic_energy_matches_reference_and_numeric() {
    check_symbolic_energy::<f32>();
    check_symbolic_energy::<f64>();
    check_symbolic_energy::<Complex<f64>>();
}

/// Check both numeric traversals against signed reference contributions for each coefficient type.
fn check_numeric_energy_and_absolute_sum<C: Coeff>() {
    // Include identity, a negative C expectation, a CC string, and a zero-expectation CG string.
    let c = |sign, index| {
        // C(sign)_{{index}}^{∅}
        Operator::C(COperator {
            sign,
            lower: vec![index],
            upper: vec![],
        })
    };
    let strings = vec![
        (vec![], 2.0),
        (vec![c(-1, 0)], 3.0),
        (vec![c(1, 0), c(1, 2)], -4.0),
        (
            vec![
                c(1, 0),
                // G(-1)_{{2}}^{{3}}
                Operator::G(GOperator {
                    sign: -1,
                    lower: vec![2],
                    upper: vec![3],
                }),
            ],
            7.0,
        ),
    ];

    // Compare with contributions 2, -3, and -4, excluding the core constant from their magnitudes.
    for basis in [Basis::Ternary, Basis::Quinary] {
        let raw = strings
            .iter()
            .map(|(ops, coeff)| crate::operator::OperatorStringWithCoeff {
                ops: ops.clone(),
                coeff: Complex::new(*coeff, 0.0),
            })
            .collect();
        let symbolic = crate::basis::gc_from_operator::from_raw_terms_gc::<C, 2>(raw, basis);
        let numeric = crate::basis::gc_conversion::evaluate(&symbolic, &[]).unwrap();
        let (energy, absolute_sum) =
            numeric_hf_energy_with_cancellation_gc(&numeric, &[1.0, 0.0, 1.0, 0.0], 0.125);
        assert_eq!(energy, -4.875, "{basis:?}");
        assert_eq!(absolute_sum, 9.0, "{basis:?}");
    }
}

/// Check numeric energy and absolute contributions with f32, f64, and complex coefficients.
#[test]
fn numeric_energy_and_absolute_sum_match_reference() {
    check_numeric_energy_and_absolute_sum::<f32>();
    check_numeric_energy_and_absolute_sum::<f64>();
    check_numeric_energy_and_absolute_sum::<Complex<f64>>();
}
