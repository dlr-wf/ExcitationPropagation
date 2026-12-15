//! Independent prefactor truncation checks for shared symbolic propagation.

use crate::basis::Basis;
use crate::basis::conversion::GnGzString;
use crate::basis::gc_conversion::{evaluate, propagate_terms_with_truncation_gc};
use crate::basis::gc_from_operator::prop_terms_from_op_strings_with_basis;
use crate::basis::gc_term_tables::SymbolicTermsGc;
use crate::basis::gc_truncation::TruncationModeGc;
use crate::basis::gn::propagation_core::propagate_operator_string_gn;
use crate::basis::gn::string::GnString;
use crate::basis::gn::truncation::TruncationModeGn;
use crate::basis::gz::propagation_core::propagate_operator_string_gz;
use crate::basis::gz::string::GzString;
use crate::basis::gz::truncation::TruncationModeGz;
use crate::basis::symbolic_dispatch::{SymbolicTermsGnGz, TestPropagation};
use crate::operator::Operator;
use crate::operator::{COperator, GOperator, NString, ZString};
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::trig::TrigFunctionValues;
use crate::trig::{TRIG_ROOT, TrigFunction};
use crate::truncation::CoefficientTruncationMode;
use crate::truncation::CoefficientWeights;
use crate::truncation::DoomMode;
use num_complex::Complex;
use rustc_hash::FxHashMap;

/// Compute the documented magnitude rule independently of the truncation implementation.
fn keep(
    mode: CoefficientTruncationMode,
    identity: bool,
    weights: (u32, u32),
    c: Complex<f64>,
) -> bool {
    let (g, diagonal_weight) = weights;
    let tolerance = match mode {
        CoefficientTruncationMode::Flat(t) => t,
        CoefficientTruncationMode::GWeightScaled(t) => {
            if g == 0 {
                t
            } else {
                t * 2.0f64.powi(g as i32 - 1)
            }
        }
        CoefficientTruncationMode::TotalWeightScaled(t) => {
            t * 2.0f64.powi(g as i32 - 1 + diagonal_weight as i32)
        }
    };
    identity || !c.norm_sqr().is_finite() || c.norm_sqr() > tolerance * tolerance
}

/// Evaluate the trig_functions on an existing expression leaf.
fn parent_value(trig: &crate::trig::TrigTree, leaf: u32, angles: &[f64]) -> f64 {
    trig.materialize(leaf)
        .iter()
        .map(|f| TrigFunctionValues::new(angles[f.param() as usize]).get(f.kind()))
        .product()
}

/// Compare numeric coefficient maps with zero coefficients omitted.
fn compare<K: Eq + std::hash::Hash + std::fmt::Debug>(
    mut expected: FxHashMap<K, Complex<f64>>,
    actual: impl IntoIterator<Item = (K, Complex<f64>)>,
) {
    for (op, c) in actual {
        *expected.entry(op).or_default() -= c;
    }
    for (op, delta) in expected {
        assert!(delta.norm() < 3e-12, "{op:?}: {delta}");
    }
}

/// Return modes with thresholds on and around exact binary coefficient magnitudes.
fn modes() -> Vec<CoefficientTruncationMode> {
    [0.0, 0.0625, 0.125, 0.25, 0.5, 1.0, 8.0]
        .into_iter()
        .flat_map(|t| {
            [
                CoefficientTruncationMode::Flat(t),
                CoefficientTruncationMode::GWeightScaled(t),
                CoefficientTruncationMode::TotalWeightScaled(t),
            ]
        })
        .collect()
}

/// Compare every GN/GZ contribution with the independent magnitude rule.
#[test]
fn gn_gz_modes_filter_each_expression_prefactor_before_combining() {
    for parity in [false, true] {
        let mut source = SymbolicTermsGnGz::default();
        let leaves = [
            source.trig.push_nodes(&[TrigFunction::S1(0)], &[TRIG_ROOT]),
            source.trig.push_nodes(&[TrigFunction::C1(0)], &[TRIG_ROOT]),
        ];
        for (lo, hi, n_or_z_indices, sign, scale) in [
            (vec![], vec![], vec![0], 1, 1.0),
            (vec![], vec![], vec![2], 1, 0.875),
            (vec![0], vec![2], vec![1, 3], 1, 0.5),
            (vec![0, 1], vec![2, 3], vec![], -1, 0.25),
        ] {
            let op = if parity {
                GnGzString::Gz(GzString {
                    g_lower: SpinOrbitalBitString::from_indices(&lo),
                    g_upper: SpinOrbitalBitString::from_indices(&hi),
                    // Z_{n_or_z_indices}
                    z: ZString(SpinOrbitalBitString::from_indices(&n_or_z_indices)),
                    g_sign: sign,
                })
            } else {
                GnGzString::Gn(GnString {
                    g_lower: SpinOrbitalBitString::from_indices(&lo),
                    g_upper: SpinOrbitalBitString::from_indices(&hi),
                    // N^{n_or_z_indices}
                    n: NString(SpinOrbitalBitString::from_indices(&n_or_z_indices)),
                    g_sign: sign,
                })
            };
            source.add(op, leaves[0], Complex::new(0.375, 0.5) * scale);
            source.add(op, leaves[1], Complex::new(-0.075, 0.1) * scale);
        }
        for mode in modes() {
            let mut actual = source.clone();
            actual
                .propagate(
                    &[2],
                    &[0],
                    -1,
                    1,
                    mode,
                    false,
                    DoomMode::Off,
                    &[],
                    &[],
                    None,
                    TruncationModeGn::NoTruncation,
                    TruncationModeGz::NoTruncation,
                )
                .unwrap();
            for angles in [[0.11, -0.37], [1.2, 0.61], [-0.8, 0.0]] {
                let mut expected: FxHashMap<_, _> =
                    source.evaluate(&angles).unwrap().into_iter().collect();
                for (&op, pairs) in &source.terms {
                    let mut branches = Vec::new();
                    match op {
                        GnGzString::Gn(op) => propagate_operator_string_gn(
                            &op,
                            // G(-1)_{{2}}^{{0}}
                            GOperator {
                                sign: -1,
                                lower: SpinOrbitalBitString::from_indices(&[2]),
                                upper: SpinOrbitalBitString::from_indices(&[0]),
                            },
                            crate::trig::EvolutionMode::Unitary,
                            &mut |k, c, o| branches.push((k, c, GnGzString::Gn(o))),
                        ),
                        GnGzString::Gz(op) => propagate_operator_string_gz(
                            &op,
                            // G(-1)_{{2}}^{{0}}
                            GOperator {
                                sign: -1,
                                lower: SpinOrbitalBitString::from_indices(&[2]),
                                upper: SpinOrbitalBitString::from_indices(&[0]),
                            },
                            crate::trig::EvolutionMode::Unitary,
                            &mut |k, c, o| branches.push((k, c, GnGzString::Gz(o))),
                        ),
                    }
                    for (kind, prefactor, op) in branches {
                        let (identity, weights) = match op {
                            GnGzString::Gn(op) => {
                                (op.is_identity(), (op.g_weight(), op.n_weight()))
                            }
                            GnGzString::Gz(op) => {
                                (op.is_identity(), (op.g_weight(), op.z_weight()))
                            }
                        };
                        for (&leaf, &c) in pairs.iter() {
                            let prefactor = c * prefactor;
                            if keep(mode, identity, weights, prefactor) {
                                *expected.entry(op).or_default() += prefactor
                                    * parent_value(&source.trig, leaf, &angles)
                                    * TrigFunctionValues::new(angles[1]).get(kind);
                            }
                        }
                    }
                }
                compare(expected, actual.evaluate(&angles).unwrap());
            }
        }
    }
}

/// Build GC operators with two different trig expressions on every operator.
fn gc_source(basis: Basis) -> SymbolicTermsGc<Complex<f64>> {
    let operator_strings = vec![
        (
            // C(-1)_{{0}}^{∅}
            vec![Operator::C(COperator {
                sign: -1,
                lower: vec![0],
                upper: vec![],
            })],
            Complex::new(1.0, 0.0),
        ),
        (
            // C(-1)_{{2}}^{∅}
            vec![Operator::C(COperator {
                sign: -1,
                lower: vec![2],
                upper: vec![],
            })],
            Complex::new(0.875, 0.0),
        ),
        (
            vec![
                // G(1)_{{0}}^{{2}}
                Operator::G(GOperator {
                    sign: 1,
                    lower: vec![0],
                    upper: vec![2],
                }),
                // C(-1)_{{1, 3}}^{∅}
                Operator::C(COperator {
                    sign: -1,
                    lower: vec![1, 3],
                    upper: vec![],
                }),
            ],
            Complex::new(0.5, 0.0),
        ),
    ];
    let original = prop_terms_from_op_strings_with_basis::<_, 2>(operator_strings, basis);
    let mut source = SymbolicTermsGc::<_, 2>::with_basis(basis);
    let mut trig = original.trig().clone();
    let leaves = [
        trig.push_nodes(&[TrigFunction::S1(0)], &[TRIG_ROOT]),
        trig.push_nodes(&[TrigFunction::C1(0)], &[TRIG_ROOT]),
    ];
    source.set_trig(trig);
    for term in original.iter() {
        let c = term.coeffs[0];
        let ops: Vec<_> = term
            .operators
            .iter()
            .map(crate::basis::gc_operators::GcOperator::to_op)
            .collect();
        source.add(ops.clone(), leaves[0], c * Complex::new(0.375, 0.5));
        source.add(ops, leaves[1], c * Complex::new(-0.075, 0.1));
    }
    if basis == Basis::Quinary {
        source = crate::basis::quinary::algebra::reduce_prop_terms(&source, 0.0);
    }
    source
}

/// Compare GC contributions with the independent magnitude rule before operator string reduction.
#[test]
fn gc_modes_filter_each_expression_prefactor_before_reduction_and_combining() {
    // G(-1)_{{2}}^{{0}}
    let exc = Operator::G(GOperator {
        sign: -1,
        lower: vec![2],
        upper: vec![0],
    });
    for basis in [Basis::Ternary, Basis::Quinary] {
        let source = gc_source(basis);
        for mode in modes() {
            let actual = propagate_terms_with_truncation_gc(
                source.clone(),
                exc.clone(),
                1,
                mode,
                basis,
                TruncationModeGc::NoTruncation,
            );
            for angles in [[0.11, -0.37], [1.2, 0.61], [-0.8, 0.0]] {
                let mut expected = FxHashMap::default();
                for term in evaluate(&source, &angles).unwrap().all_terms() {
                    expected.insert(term.ops.to_vec(), term.coeff);
                }
                for term in source.iter() {
                    let ops = term.operators;
                    crate::basis::ternary::propagation_core::propagate_operator_string_ternary(
                        &ops,
                        &exc.to_g_operator(),
                        crate::trig::EvolutionMode::Unitary,
                        &mut |kind, prefactor, output| {
                            for (&leaf, &c) in term.trig_leaves.iter().zip(term.coeffs) {
                                let prefactor = c * prefactor;
                                if !keep(
                                    mode,
                                    output.is_empty(),
                                    output.coefficient_weights(),
                                    prefactor,
                                ) {
                                    continue;
                                }
                                let coeff = prefactor
                                    * parent_value(source.trig(), leaf, &angles)
                                    * TrigFunctionValues::new(angles[1]).get(kind);
                                if basis == Basis::Quinary {
                                    for (sign, ops) in
                                        crate::basis::quinary::algebra::reduce_op_string_bits(
                                            &output,
                                        )
                                    {
                                        *expected.entry(ops.to_vec()).or_default() += coeff * sign;
                                    }
                                } else {
                                    *expected.entry(output.to_vec()).or_default() += coeff;
                                }
                            }
                        },
                    );
                }
                compare(
                    expected,
                    evaluate(&actual, &angles)
                        .unwrap()
                        .all_terms()
                        .map(|t| (t.ops.to_vec(), t.coeff)),
                );
            }
        }
    }
}

/// Check exact magnitude boundaries and the identity and non-finite exceptions.
#[test]
fn magnitude_boundaries_identity_and_nonfinite_coefficients_follow_numeric_rules() {
    let mut source = SymbolicTermsGnGz::default();
    let op = GnGzString::Gz(GzString {
        g_lower: SpinOrbitalBitString::empty(),
        g_upper: SpinOrbitalBitString::empty(),
        // Z_{{0}}
        z: ZString(SpinOrbitalBitString::from_indices(&[0])),
        g_sign: 1,
    });
    source.add(op, TRIG_ROOT, Complex::new(0.3, 0.4));
    let mut at_boundary = source.clone();
    at_boundary
        .propagate(
            &[2],
            &[0],
            -1,
            0,
            CoefficientTruncationMode::Flat(0.25),
            false,
            DoomMode::Off,
            &[],
            &[],
            None,
            TruncationModeGn::NoTruncation,
            TruncationModeGz::NoTruncation,
        )
        .unwrap();
    let mut below_boundary = source.clone();
    below_boundary
        .propagate(
            &[2],
            &[0],
            -1,
            0,
            CoefficientTruncationMode::Flat(0.25 - 1e-12),
            false,
            DoomMode::Off,
            &[],
            &[],
            None,
            TruncationModeGn::NoTruncation,
            TruncationModeGz::NoTruncation,
        )
        .unwrap();
    let count =
        |terms: &SymbolicTermsGnGz| terms.terms.values().map(|pairs| pairs.len()).sum::<usize>();
    assert!(count(&at_boundary) < count(&below_boundary));
    for mode in modes() {
        let identity = GzString::<4> {
            g_lower: SpinOrbitalBitString::empty(),
            g_upper: SpinOrbitalBitString::empty(),
            // Z_{∅} = I
            z: ZString(SpinOrbitalBitString::empty()),
            g_sign: 1,
        };
        let z_string = GzString::<4> {
            // Z_{{0}}
            z: ZString(SpinOrbitalBitString::from_indices(&[0])),
            ..identity
        };
        assert!(!mode.is_branch_truncated(&identity, 0.0));
        assert!(!mode.is_branch_truncated(&z_string, f64::INFINITY));
        assert!(!mode.is_branch_truncated(&z_string, f64::NAN));
    }
}

/// Keep surviving contributions when their sum falls below the threshold.
#[test]
fn surviving_contributions_can_combine_below_the_threshold() {
    // G(-1)_{{2}}^{{0}}
    let exc = Operator::G(GOperator {
        sign: -1,
        lower: vec![2],
        upper: vec![0],
    });
    for basis in [Basis::Ternary, Basis::Quinary] {
        let source = prop_terms_from_op_strings_with_basis::<_, 2>(
            [
                (
                    // C(-1)_{{0}}^{∅}
                    vec![Operator::C(COperator {
                        sign: -1,
                        lower: vec![0],
                        upper: vec![],
                    })],
                    Complex::new(1.0, 0.0),
                ),
                (
                    // C(-1)_{{2}}^{∅}
                    vec![Operator::C(COperator {
                        sign: -1,
                        lower: vec![2],
                        upper: vec![],
                    })],
                    Complex::new(0.875, 0.0),
                ),
            ],
            basis,
        );
        let out = propagate_terms_with_truncation_gc(
            source,
            exc.clone(),
            0,
            CoefficientTruncationMode::Flat(0.25),
            basis,
            TruncationModeGc::NoTruncation,
        );
        assert!(out.iter().any(|t| {
            t.coeffs
                .iter()
                .zip(t.trig_leaves)
                .any(|(c, &leaf)| leaf != TRIG_ROOT && c.norm() > 0.0 && c.norm() < 0.25)
        }));
    }
    for parity in [false, true] {
        let mut source = SymbolicTermsGnGz::default();
        for (index, c) in [(0, 1.0), (2, 0.875)] {
            let op = if parity {
                GnGzString::Gz(GzString {
                    g_lower: SpinOrbitalBitString::empty(),
                    g_upper: SpinOrbitalBitString::empty(),
                    // Z_{{index}}
                    z: ZString(SpinOrbitalBitString::from_indices(&[index])),
                    g_sign: 1,
                })
            } else {
                GnGzString::Gn(GnString {
                    g_lower: SpinOrbitalBitString::empty(),
                    g_upper: SpinOrbitalBitString::empty(),
                    // N^{{index}}
                    n: NString(SpinOrbitalBitString::from_indices(&[index])),
                    g_sign: 1,
                })
            };
            source.add(op, TRIG_ROOT, Complex::new(c, 0.0));
        }
        source
            .propagate(
                &exc.lower(),
                &exc.upper(),
                exc.sign(),
                0,
                CoefficientTruncationMode::Flat(0.25),
                false,
                DoomMode::Off,
                &[],
                &[],
                None,
                TruncationModeGn::NoTruncation,
                TruncationModeGz::NoTruncation,
            )
            .unwrap();
        assert!(source.terms.values().any(|pairs| {
            pairs
                .iter()
                .any(|(&leaf, c)| leaf != TRIG_ROOT && c.norm() > 0.0 && c.norm() < 0.25)
        }));
    }
}
