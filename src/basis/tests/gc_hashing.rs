use super::*;
use crate::operator::Operator;

/// Hash the complete operator string without separately hashing its operators.
fn hash_op_list(ops: &[Operator]) -> u64 {
    hash_bitop_list(&ops.iter().map(GcOperator::from_op).collect::<Vec<_>>())
}

/// Build an operator from its kind, sign, and lower and upper indices.
fn make_op(op_kind: bool, sign: i8, lower: Vec<i64>, upper: Vec<i64>) -> Operator {
    Operator::new(op_kind, sign, lower, upper)
}

/// Check that empty operator strings have a repeatable hash.
#[test]
fn test_hash_empty_op_list() {
    let h1 = hash_op_list(&[]);
    let h2 = hash_op_list(&[]);
    assert_eq!(h1, h2);
}

/// Check that the chosen distinct operators have different hashes.
#[test]
fn test_hash_different_ops_differ() {
    let op1 = make_op(true, 1, vec![0], vec![1]);
    let op2 = make_op(true, 1, vec![0], vec![2]);
    assert_ne!(hash_op_list(&[op1]), hash_op_list(&[op2]));
}

/// Preserve order, repeated operators, and both spin-orbital words in operator string hashes.
#[test]
fn operator_hashes_preserve_operator_string_structure() {
    let c = GcOperator::<crate::basis::gc_operators::SpinOrbitalBitString>::from_op(&make_op(
        false,
        1,
        vec![0],
        vec![65],
    ));
    let g = GcOperator::<crate::basis::gc_operators::SpinOrbitalBitString>::from_op(&make_op(
        true,
        -1,
        vec![3],
        vec![127],
    ));
    assert_ne!(hash_bitop_list(&[c, g]), hash_bitop_list(&[g, c]));
    assert_ne!(hash_bitop_list(&[c]), hash_bitop_list(&[c, c]));
    assert_ne!(hash_bitop_list(&[]), hash_bitop_list(&[c]));
    let tuples = [c.to_op(), g.to_op()];
    assert_eq!(hash_op_list(&tuples), hash_bitop_list(&[c, g]));
}

/// Preserve the field-by-field operator hash used for hash-partition selection.
#[test]
fn operator_hash_matches_its_tag_sign_and_index_fields() {
    use rustc_hash::FxHasher;
    use std::hash::{Hash, Hasher};

    // Hash a discriminant separately from its payload, with G = 0 and C = 1.
    #[derive(Hash)]
    enum Kind {
        G,
        C,
    }
    #[derive(Hash)]
    struct Input {
        kind: Kind,
        sign: i8,
        lower: crate::basis::gc_operators::SpinOrbitalBitString,
        upper: crate::basis::gc_operators::SpinOrbitalBitString,
    }
    for is_g in [true, false] {
        for sign in [-1, 1] {
            let op = GcOperator::<crate::basis::gc_operators::SpinOrbitalBitString>::from_op(
                &Operator::new(is_g, sign, vec![0, 65], vec![3, 127]),
            );
            let input = Input {
                kind: if is_g { Kind::G } else { Kind::C },
                sign,
                lower: op.lower(),
                upper: op.upper(),
            };
            let mut hasher = FxHasher::default();
            input.hash(&mut hasher);
            assert_eq!(hash_bitop(&op), hasher.finish());
        }
    }
}
