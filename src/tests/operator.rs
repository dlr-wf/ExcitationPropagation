use crate::operator::OperatorStringWithCoeff;
use crate::operator::{
    COperator, GOperator, NString, Operator, ZString, expand_gc, validate_disjoint,
};
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use num_complex::Complex;

impl Operator {
    /// Encode a test G operator for a concrete propagation word count.
    pub(crate) fn to_g_operator<const W: usize>(&self) -> GOperator<SpinOrbitalBitString<W>> {
        let Operator::G(g) = self else {
            panic!("expected a test G operator")
        };
        // G(g.sign)_{g.lower}^{g.upper}
        GOperator {
            sign: g.sign,
            lower: crate::operator::checked_indices(&g.lower).unwrap(),
            upper: crate::operator::checked_indices(&g.upper).unwrap(),
        }
    }

    /// Construct an ordered G or C operator for explicit input algebra.
    pub(crate) fn new(is_g: bool, sign: i8, lower: Vec<i64>, upper: Vec<i64>) -> Self {
        if is_g {
            // G(sign)_{lower}^{upper}
            Self::G(GOperator { sign, lower, upper })
        } else {
            // C(sign)_{lower}^{upper}
            Self::C(COperator { sign, lower, upper })
        }
    }
}

impl OperatorStringWithCoeff {
    /// Create a zero coefficient with no operators.
    pub(crate) fn zero() -> Self {
        OperatorStringWithCoeff {
            coeff: Complex::new(0.0, 0.0),
            ops: vec![],
        }
    }

    /// Check whether the coefficient's squared magnitude is below 1e-10.
    pub(crate) fn is_zero(&self) -> bool {
        self.coeff.norm_sqr() < 1e-10
    }
}

/// Reject duplicate and out-of-range indices before a string loses input ordering.
#[test]
fn checked_strings_reject_invalid_indices() {
    for indices in [vec![1, 2, 1], vec![-1], vec![128]] {
        // N^{indices}
        assert!(NString::<2>::from_indices(&indices).is_err());
        // Z_{indices}
        assert!(ZString::<2>::from_indices(&indices).is_err());
    }
    // N^{∅} = I
    assert_eq!(NString::<2>::from_indices(&[]).unwrap().0.count(), 0);
    assert_eq!(
        // Z_{{255}}
        ZString::<4>::from_indices(&[255]).unwrap().0.to_indices(),
        vec![255]
    );
}

/// Multiply N strings with repeated indices once and cancel shared Z indices.
#[test]
fn n_and_z_strings_use_different_multiplication() {
    // N^{{1, 2}}
    let n = NString::<2>::from_indices(&[1, 2]).unwrap();
    // N^{{2, 3}}
    let m = NString::<2>::from_indices(&[2, 3]).unwrap();
    assert_eq!(n.multiply(m).0.to_indices(), vec![1, 2, 3]);
    // Z_{{1, 2}}
    let z = ZString::<2>::from_indices(&[1, 2]).unwrap();
    // Z_{{2, 3}}
    let w = ZString::<2>::from_indices(&[2, 3]).unwrap();
    assert_eq!(z.multiply(w).0.to_indices(), vec![1, 3]);
}

/// Expand mixed explicit strings using Nᵢ = (I + C(-)ⁱ)/2 and Zᵢ = -C(-)ⁱ.
#[test]
fn mixed_operators_expand_in_the_core() {
    let input = vec![
        // G(1)_{{0}}^{{1}}
        Operator::G(GOperator {
            sign: 1,
            lower: vec![0],
            upper: vec![1],
        }),
        // N^{{2}}
        Operator::N(NString::from_indices(&[2]).unwrap()),
        // Z_{{3}}
        Operator::Z(ZString::from_indices(&[3]).unwrap()),
    ];
    let expanded = expand_gc(input, Complex::new(2.0, 0.0)).unwrap();
    assert_eq!(expanded.len(), 2);
    assert!(
        expanded
            .iter()
            .all(|term| term.coeff == Complex::new(-1.0, 0.0))
    );
    assert_eq!(expanded[0].ops.len(), 2);
    assert_eq!(expanded[1].ops.len(), 3);
    assert!(
        validate_disjoint(&[
            // N^{{2}}
            Operator::N(NString::from_indices(&[2]).unwrap()),
            // Z_{{2}}
            Operator::Z(ZString::from_indices(&[2]).unwrap())
        ])
        .is_err()
    );
}

/// Preserve the fermionic sign of ordered G input until canonicalization.
#[test]
fn ordered_g_indices_keep_their_reordering_sign() {
    // G(1)_{{2, 0}}^{{1, 3}}
    let mut g = crate::basis::gc_operators::GcOperator::G(GOperator {
        sign: 1,
        lower: vec![2, 0],
        upper: vec![1, 3],
    });
    assert!(crate::basis::gc_canonical::sort_op_and_check_sign_flip(
        &mut g
    ));
    assert_eq!(g.lower(), &[0, 2]);
    assert_eq!(g.upper(), &[1, 3]);
    // C(1)_{{2, 0}}^{{1, 3}}
    let mut c = crate::basis::gc_operators::GcOperator::C(COperator {
        sign: 1,
        lower: vec![2, 0],
        upper: vec![1, 3],
    });
    assert!(!crate::basis::gc_canonical::sort_op_and_check_sign_flip(
        &mut c
    ));
    assert!(crate::basis::gc_canonical::is_canonical_op_string(&[c]));
}

/// Read N/Z index sets across all 4 words, including empty strings.
#[test]
fn n_and_z_indices_are_accessible() {
    // Check both string kinds without converting their indices into ordered G/C lists.
    for indices in [vec![], vec![255, 64, 0, 128]] {
        let expected = SpinOrbitalBitString::<4>::from_indices(&indices);
        for op in [
            // N^{indices}
            Operator::N(NString::from_indices(&indices).unwrap()),
            // Z_{indices}
            Operator::Z(ZString::from_indices(&indices).unwrap()),
        ] {
            assert_eq!(*op.indices(), expected);
        }
    }
}

/// Reject both G/C accessors on N/Z strings and identify the correct accessor.
#[test]
fn n_and_z_reject_lower_and_upper() {
    // Exercise both accessors for each N/Z variant.
    for op in [
        // N^{{0}}
        Operator::N(NString::from_indices(&[0]).unwrap()),
        // Z_{{255}}
        Operator::Z(ZString::from_indices(&[255]).unwrap()),
    ] {
        for accessor in [Operator::lower, Operator::upper] {
            let panic = std::panic::catch_unwind(|| accessor(&op)).unwrap_err();
            assert_eq!(
                panic.downcast_ref::<&str>().copied(),
                Some("N and Z strings do not have lower and upper indices. Use indices() instead.")
            );
        }
    }
}

/// Preserve ordered G/C lists and reject the N/Z accessor with guidance.
#[test]
fn g_and_c_reject_indices() {
    // Check each G/C variant with ordered input that is not sorted.
    for op in [
        Operator::new(true, -1, vec![2, 0], vec![3, 1]),
        Operator::new(false, 1, vec![2, 0], vec![3, 1]),
    ] {
        assert_eq!(op.lower(), &[2, 0]);
        assert_eq!(op.upper(), &[3, 1]);
        let panic = std::panic::catch_unwind(|| op.indices()).unwrap_err();
        assert_eq!(
            panic.downcast_ref::<&str>().copied(),
            Some(
                "G and C operators have separate lower and upper indices. Use lower() and upper() instead."
            )
        );
    }
}

/// Keep N/Z wrappers allocation-free and report the complete-string layouts.
#[test]
fn compact_operator_layouts() {
    use crate::basis::gc_operators::GcOperator;
    use crate::basis::gn::string::GnString;
    use crate::basis::gz::string::GzString;
    use crate::basis::quinary::string::QuinaryString;
    use crate::basis::ternary::string::TernaryString;
    use std::mem::size_of;

    assert_eq!(
        size_of::<NString<4>>(),
        size_of::<SpinOrbitalBitString<4>>()
    );
    assert_eq!(
        size_of::<ZString<4>>(),
        size_of::<SpinOrbitalBitString<4>>()
    );
    eprintln!(
        "bytes: G/C={}, explicit Operator={}, GC enum={}, TernaryString={}, QuinaryString={}, GnString<4>={}, GzString<4>={}",
        size_of::<GOperator<SpinOrbitalBitString<2>>>(),
        size_of::<Operator>(),
        size_of::<GcOperator<SpinOrbitalBitString<2>>>(),
        size_of::<TernaryString>(),
        size_of::<QuinaryString>(),
        size_of::<GnString<4>>(),
        size_of::<GzString<4>>()
    );
}
