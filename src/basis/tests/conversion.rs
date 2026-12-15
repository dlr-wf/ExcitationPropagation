use super::conversion::*;
use crate::basis::gn::numeric::NumericTermsGn;
use crate::basis::gn::string::GnString;
use crate::operator::NString;
use crate::operator::OperatorStringWithCoeff;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use num_complex::Complex;

/// Keep complex coefficients and all spin-orbital words through a number/parity round trip.
#[test]
fn complex_round_trip_preserves_coefficients_across_spin_orbital_words() {
    let op = GnString {
        g_lower: SpinOrbitalBitString::<4>::from_indices(&[63]),
        g_upper: SpinOrbitalBitString::<4>::from_indices(&[128]),
        g_sign: -1,
        // N^{{64, 192, 255}}
        n: NString(SpinOrbitalBitString::<4>::from_indices(&[64, 192, 255])),
    };
    let coefficient = Complex::new(-0.375, 0.625);
    let mut source = NumericTermsGn::empty(256);
    source.insert_or_add(op, coefficient);
    let parity = build_gz::<Complex<f64>, 4>(&sources_gn(&source), 256, false);
    assert_eq!(parity.n_ops(), 8);
    let number = build_gn::<Complex<f64>, 4>(&sources_gz(&parity), 256, true);
    assert_eq!(number.n_ops(), 1);
    assert_eq!(number.iter().next(), Some((&op, &coefficient)));
}

/// Expand a parity operator string into all subsets with the expected number coefficients.
#[test]
fn parity_to_number_matches_polynomial_coefficients() {
    let term = TermGnGz {
        lower: vec![],
        upper: vec![],
        sign: 1,
        n_or_z_indices: vec![0, 1],
        coeff: Complex::new(1.0, 0.0),
    };
    let number = build_gn::<f64, 1>(&[term], 2, true);
    assert_eq!(number.n_ops(), 4);
    for (op, &coefficient) in number.iter() {
        assert_eq!(coefficient, (-2.0f64).powi(op.n.0.count() as i32));
    }
}

/// Preserve small nonzero coefficients without truncating them by squared magnitude.
#[test]
fn conversion_preserves_small_nonzero_coefficients() {
    let coefficient = Complex::new(1e-200, -2e-200);
    let raw = vec![OperatorStringWithCoeff {
        ops: vec![],
        coeff: coefficient,
    }];
    let gc = build_gc::<Complex<f64>, 2>(raw, crate::basis::Basis::Ternary);
    assert_eq!(gc.n_ops(), 1);
    assert_eq!(gc.all_terms().next().unwrap().coeff, coefficient);
    let term = TermGnGz {
        lower: vec![],
        upper: vec![],
        sign: 1,
        n_or_z_indices: vec![0],
        coeff: coefficient,
    };
    let parity = build_gz::<Complex<f64>, 1>(&[term], 1, false);
    assert_eq!(parity.n_ops(), 2);
}

/// Check that subsets preserve wide spin-orbital index sets and bit order.
#[test]
fn subsets_preserve_wide_spin_orbital_sets_and_bit_order() {
    let indices = SpinOrbitalBitString::<4>::from_indices(&(0..256).collect::<Vec<_>>());
    let first: Vec<_> = indices.subsets().take(4).collect();
    assert_eq!(
        first,
        vec![
            SpinOrbitalBitString::empty(),
            SpinOrbitalBitString::from_indices(&[0]),
            SpinOrbitalBitString::from_indices(&[1]),
            SpinOrbitalBitString::from_indices(&[0, 1])
        ]
    );
    let indices = SpinOrbitalBitString::<4>::from_indices(&[63, 64, 128, 255]);
    assert_eq!(indices.subsets().count(), 16);
    assert_eq!(indices.proper_subsets().count(), 15);
    assert_eq!(indices.subsets().last(), Some(indices));
    assert_eq!(SpinOrbitalBitString::<4>::empty().subsets().count(), 1);
    assert_eq!(
        SpinOrbitalBitString::<4>::empty().proper_subsets().count(),
        0
    );
}
