use crate::basis::gc_canonical::canonicalize_op_string;
use crate::basis::gc_operators::GcOperator;
use crate::operator::{NString, Operator, ZString};

/// Preserve the kind, sign, and index order when converting explicit G/C operators.
#[test]
fn ordered_conversion_preserves_fermionic_input_order() {
    // Exercise both operator kinds and relative signs before canonicalization.
    for is_g in [true, false] {
        for sign in [-1, 1] {
            let ordered = GcOperator::new(is_g, sign, vec![2, 0], vec![3, 1]);
            let explicit = Operator::from(ordered.clone());
            let converted = GcOperator::try_from(explicit.clone()).unwrap();
            assert_eq!(converted, ordered);
            assert_eq!(converted.lower(), &[2, 0]);
            assert_eq!(converted.upper(), &[3, 1]);
            assert_eq!(Operator::from(converted), explicit);
        }
    }
}

/// Reject N and Z input without changing the rejected operator.
#[test]
fn ordered_conversion_rejects_n_and_z() {
    // Check empty strings and indices spanning the 4-word representation.
    for indices in [vec![], vec![0, 65, 255]] {
        for op in [
            // N^{indices}
            Operator::N(NString::from_indices(&indices).unwrap()),
            // Z_{indices}
            Operator::Z(ZString::from_indices(&indices).unwrap()),
        ] {
            assert_eq!(GcOperator::try_from(op.clone()), Err(op));
        }
    }
}

/// Return the identity prefactor for empty input and evaluate empty G/C operators.
#[test]
fn canonicalization_evaluates_empty_gc_operators() {
    // Empty input represents the identity without an additional prefactor.
    assert_eq!(canonicalize_op_string(Vec::new()), Some((1.0, Vec::new())));

    // Each empty sign +1 operator multiplies the prefactor by 2.
    let g = GcOperator::new(true, 1, Vec::new(), Vec::new());
    let c = GcOperator::new(false, 1, Vec::new(), Vec::new());
    assert_eq!(canonicalize_op_string(vec![g, c]), Some((4.0, Vec::new())));

    // An empty sign -1 operator makes the entire operator string zero.
    for is_g in [true, false] {
        let zero = GcOperator::new(is_g, -1, Vec::new(), Vec::new());
        let other = GcOperator::new(true, 1, vec![0], vec![1]);
        assert!(canonicalize_op_string(vec![other.clone(), zero.clone()]).is_none());
        assert!(canonicalize_op_string(vec![zero, other]).is_none());
    }
}
