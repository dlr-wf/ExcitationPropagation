use crate::basis::conversion::GnGzString;
use crate::basis::gn::numeric::NumericTermsGn;
use crate::basis::gn::string::GnString;
use crate::basis::gn::truncation::TruncationModeGn;
use crate::basis::gz::numeric::NumericTermsGz;
use crate::basis::gz::string::GzString;
use crate::basis::gz::truncation::TruncationModeGz;
use crate::basis::symbolic_dispatch::{SymbolicTermsGnGz, TestPropagation};
use crate::ci::space::CiSpace;
use crate::operator::{GOperator, NString, ZString};
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::trig::TRIG_ROOT;
use crate::truncation::CoefficientTruncationMode;
use crate::truncation::DoomMode;
use num_complex::Complex;
use rustc_hash::FxHashMap;

/// Build a small sum of G operators and N or Z strings for the selected basis.
fn initial(parity: bool) -> SymbolicTermsGnGz {
    let mut terms = SymbolicTermsGnGz::default();
    for (lo, hi, n_or_z_indices, sign, c) in [
        (vec![], vec![], vec![], 1, Complex::new(0.7, 0.2)),
        (vec![], vec![], vec![0, 1], 1, Complex::new(-0.4, 0.0)),
        (vec![], vec![], vec![2, 3], 1, Complex::new(0.3, -0.1)),
        (vec![0], vec![2], vec![1], 1, Complex::new(0.9, 0.1)),
        (vec![0, 1], vec![2, 3], vec![], -1, Complex::new(-0.2, 0.4)),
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
        terms.add(op, TRIG_ROOT, c);
    }
    terms
}

/// Compare every operator coefficient, including entries present on only one side.
fn assert_coefficients(left: &[(GnGzString, Complex<f64>)], right: &[(GnGzString, Complex<f64>)]) {
    let mut difference = FxHashMap::<GnGzString, Complex<f64>>::default();
    for &(op, c) in left {
        *difference.entry(op).or_default() += c;
    }
    for &(op, c) in right {
        *difference.entry(op).or_default() -= c;
    }
    for (op, delta) in difference {
        assert!(delta.norm() < 2e-12, "{op:?}: {delta}");
    }
}

/// Compare every symbolic coefficient with numeric propagation in the GN and GZ bases.
#[test]
fn every_coefficient_matches_numeric_in_both_bases_and_all_exact_doom_modes() {
    let generators = vec![
        // G(-1)_{{2}}^{{0}}
        GOperator {
            sign: -1,
            lower: SpinOrbitalBitString::from_indices(&[2]),
            upper: SpinOrbitalBitString::from_indices(&[0]),
        },
        // G(-1)_{{3}}^{{1}}
        GOperator {
            sign: -1,
            lower: SpinOrbitalBitString::from_indices(&[3]),
            upper: SpinOrbitalBitString::from_indices(&[1]),
        },
        // G(-1)_{{2, 3}}^{{0, 1}}
        GOperator {
            sign: -1,
            lower: SpinOrbitalBitString::from_indices(&[2, 3]),
            upper: SpinOrbitalBitString::from_indices(&[0, 1]),
        },
    ];
    for parity in [false, true] {
        for doom in [DoomMode::Off, DoomMode::Dooming, DoomMode::CIDooming] {
            let ci = CiSpace::from_excitations(
                &generators,
                &(&[0, 1])
                    .iter()
                    .map(|&index| i64::from(index))
                    .collect::<Vec<_>>(),
                None,
                None,
            )
            .unwrap();
            let mut symbolic = initial(parity);
            for k in (0..generators.len()).rev() {
                ci.check_propagation_step(k).unwrap();
                let future: Vec<_> = generators[..k]
                    .iter()
                    .rev()
                    // G(-1)_{g.lower}^{g.upper}
                    .map(|g| GOperator {
                        sign: -1,
                        lower: g.lower,
                        upper: g.upper,
                    })
                    .collect();
                let g = &generators[k];
                symbolic
                    .propagate(
                        &g.lower.to_indices(),
                        &g.upper.to_indices(),
                        -1,
                        k as u16,
                        CoefficientTruncationMode::Flat(0.0),
                        false,
                        doom,
                        &future,
                        &[0, 1],
                        Some(&ci.view(k)),
                        TruncationModeGn::NoTruncation,
                        TruncationModeGz::NoTruncation,
                    )
                    .unwrap();
            }
            for angles in [[0.0, 0.0, 0.0], [0.23, -0.41, 0.18], [-0.7, 0.62, 1.1]] {
                let input = initial(parity).evaluate(&[]).unwrap();
                let mut gn = NumericTermsGn::<Complex<f64>, 4>::empty(4);
                let mut gz = NumericTermsGz::<Complex<f64>, 4>::empty(4);
                for (op, coeff) in input {
                    match op {
                        GnGzString::Gn(op) => gn.insert_or_add(op, coeff),
                        GnGzString::Gz(op) => gz.insert_or_add(op, coeff),
                    }
                }
                for k in (0..generators.len()).rev() {
                    let future: Vec<_> = generators[..k]
                        .iter()
                        .rev()
                        // G(-1)_{g.lower}^{g.upper}
                        .map(|g| GOperator {
                            sign: -1,
                            lower: g.lower,
                            upper: g.upper,
                        })
                        .collect();
                    let g = &generators[k];
                    if parity {
                        gz = crate::basis::gz::numeric::propagate_terms_through_exc(
                            gz,
                            (crate::operator::Operator::new(
                                true,
                                -1,
                                g.lower.to_indices(),
                                g.upper.to_indices(),
                            ))
                            .to_g_operator(),
                            angles[k],
                            CoefficientTruncationMode::Flat(0.0),
                            Some(&future),
                            None,
                            Some(ci.view(k)),
                            doom,
                            TruncationModeGz::NoTruncation,
                            crate::trig::EvolutionMode::Unitary,
                        );
                    } else {
                        gn = crate::basis::gn::numeric::propagate_terms_through_exc(
                            gn,
                            (crate::operator::Operator::new(
                                true,
                                -1,
                                g.lower.to_indices(),
                                g.upper.to_indices(),
                            ))
                            .to_g_operator(),
                            angles[k],
                            CoefficientTruncationMode::Flat(0.0),
                            Some(&future),
                            Some(&[0, 1]),
                            Some(ci.view(k)).or(None),
                            doom,
                            TruncationModeGn::NoTruncation,
                            crate::trig::EvolutionMode::Unitary,
                        );
                    }
                }
                let numeric = if parity {
                    gz.snapshot()
                        .into_iter()
                        .map(|(op, c)| (GnGzString::Gz(op), c))
                        .collect::<Vec<_>>()
                } else {
                    gn.snapshot()
                        .into_iter()
                        .map(|(op, c)| (GnGzString::Gn(op), c))
                        .collect::<Vec<_>>()
                };
                assert_coefficients(&symbolic.evaluate(&angles).unwrap(), &numeric);
            }
        }
    }
}

/// Check that both excitation signs preserve real expression operators.
#[test]
fn real_propagation_has_real_expression_coefficients() {
    for parity in [false, true] {
        for sign in [-1, 1] {
            let mut terms = initial(parity);
            for pairs in terms.terms.values_mut() {
                for c in pairs.values_mut() {
                    c.im = 0.0;
                }
            }
            terms
                .propagate(
                    &[2],
                    &[0],
                    sign,
                    0,
                    CoefficientTruncationMode::Flat(0.0),
                    true,
                    DoomMode::Off,
                    &[],
                    &[],
                    None,
                    TruncationModeGn::NoTruncation,
                    TruncationModeGz::NoTruncation,
                )
                .unwrap();
            assert!(
                terms
                    .terms
                    .values()
                    .flat_map(|p| p.values())
                    .all(|c| c.im == 0.0)
            );
        }
    }
}

/// Check that evaluation reports a missing angle parameter.
#[test]
fn missing_parameters_are_reported() {
    let mut terms = initial(false);
    terms
        .propagate(
            &[2],
            &[0],
            -1,
            3,
            CoefficientTruncationMode::Flat(0.0),
            false,
            DoomMode::Off,
            &[],
            &[],
            None,
            TruncationModeGn::NoTruncation,
            TruncationModeGz::NoTruncation,
        )
        .unwrap();
    assert!(terms.evaluate(&[0.1]).is_err());
}
