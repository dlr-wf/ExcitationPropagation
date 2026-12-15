//! Compact `op_table` (`FxHashMap<u64,u32>` + rare-collision `op_overflow`) correctness:
//! dedup/merge on the common path, and that a genuine 64-bit hash collision keeps distinct operator
//! strings as separate terms (never silently added, which would corrupt the energy).
use super::*;
use crate::basis::gc_operator_strings::DirectOperatorStrings;
use crate::basis::gc_operator_strings::OperatorStringTable;
use crate::basis::gc_operators::{GcOperator, SpinOrbitalBitString};
use crate::basis::ternary::numeric::NumericHashPartitionTernary;
use crate::basis::ternary::operator_table::{OperatorStringIds, OperatorTable};
use crate::operator::{COperator, GOperator};
use smallvec::SmallVec;

/// Build a symmetric C operator string on the two supplied indices.
fn op(lower: i64, upper: i64) -> SmallVec<[GcOperator<SpinOrbitalBitString>; 2]> {
    // C(1)_{{lower}}^{{upper}}
    [Operator::C(COperator {
        sign: 1,
        lower: vec![lower],
        upper: vec![upper],
    })]
    .iter()
    .map(GcOperator::from_op)
    .collect()
}

/// Check that equal strings share an entry and their coefficients are added.
#[test]
fn insert_or_add_dedups_and_sums() {
    let mut s = NumericTermsGc::<f64>::empty();
    let a = op(1, 2);
    let b = op(3, 4);
    s.insert_or_add(a.clone(), 1.0);
    s.insert_or_add(b.clone(), 2.0);
    s.insert_or_add(a.clone(), 0.5); // merges into a
    assert_eq!(s.n_ops(), 2);
    let ca = s.all_terms().find(|t| t.ops == a).unwrap().coeff;
    let cb = s.all_terms().find(|t| t.ops == b).unwrap().coeff;
    assert_eq!(ca, 1.5);
    assert_eq!(cb, 2.0);
    let NumericTermsGc::Ternary(s) = s else {
        unreachable!()
    };
    assert!(
        s.hash_partitions.iter().all(|sh| sh.op_overflow.is_empty()),
        "no collision -> overflow stays empty"
    );
}

/// Check that unequal strings remain separate when their supplied hashes are equal.
#[test]
fn insert_or_add_resolves_forced_hash_collision() {
    let mut sh = NumericHashPartitionTernary::<f64>::default();
    let a = op(1, 2);
    let b = op(3, 4);
    assert_ne!(a, b);
    let mut operators = OperatorTable::default();
    let a: OperatorStringIds = a.iter().map(|&op| operators.intern(op)).collect();
    let b: OperatorStringIds = b.iter().map(|&op| operators.intern(op)).collect();
    let ha = operators.operator_string_hash(&a);
    sh.insert_or_add_hashed(a.clone(), 1.0, ha); // a at idx 0
    sh.insert_or_add_hashed(b.clone(), 5.0, ha); // distinct op, same hash -> overflow + new term
    assert_eq!(
        sh.terms.len(),
        2,
        "distinct ops sharing a hash must stay separate"
    );
    assert!(sh.op_overflow.contains_key(&ha));
    sh.insert_or_add_hashed(b.clone(), 2.0, ha); // duplicate -> MERGE via overflow, not append
    assert_eq!(sh.terms.len(), 2);
    let cb = sh.terms.iter().find(|t| t.ops == b).unwrap().coeff;
    assert_eq!(cb, 7.0);
    sh.insert_or_add_hashed(a.clone(), 3.0, ha); // a still merges into idx 0
    assert_eq!(sh.terms.len(), 2);
    let ca = sh.terms.iter().find(|t| t.ops == a).unwrap().coeff;
    assert_eq!(ca, 4.0);
}

/// Check rebuilding the operator table preserves lookups.
#[test]
fn rebuild_op_table_preserves_lookup() {
    let mut s = NumericTermsGc::<f64>::empty();
    for i in 0..50i64 {
        s.insert_or_add(op(i, i + 1), i as f64);
    }
    let before = s.n_ops();
    s.rebuild_op_table();
    assert_eq!(s.n_ops(), before);
    for i in 0..50i64 {
        s.insert_or_add(op(i, i + 1), 1.0);
    }
    assert_eq!(s.n_ops(), before, "rebuild must keep all ops findable");
}

/// Preserve term merging after unused operators are removed and IDs change.
#[test]
fn operator_compaction_preserves_operator_string_lookups() {
    let mut table = NumericTermsGc::<f64>::empty();
    let a = op(0, 65);
    let b = op(1, 127);
    table.insert_or_add(a.clone(), 2.0);
    table.insert_or_add(b.clone(), 3.0);
    let NumericTermsGc::Ternary(mut table) = table else {
        unreachable!()
    };
    let table = &mut table;
    for hash_partition in &mut table.hash_partitions {
        hash_partition
            .terms
            .retain(|term| table.operators.resolve(&term.ops) == b);
    }
    table.rebuild_op_table();
    table.compact_operators();
    assert_eq!(table.operators.len(), 1);
    table.insert_or_add(b.clone(), 4.0);
    assert_eq!(table.n_ops(), 1);
    assert_eq!(table.all_terms().next().unwrap().coeff, 7.0);
    table.insert_or_add(a, 5.0);
    assert_eq!(table.n_ops(), 2);
}

/// Fixed strings round trip and distinguish every operator field.
#[test]
fn quinary_fixed_string_hash_and_equality() {
    let mut pool = DirectOperatorStrings;
    // G(-1)_{{1, 65}}^{{5, 90}}
    let g = GcOperator::G(GOperator {
        sign: -1,
        lower: crate::basis::gc_operators::SpinOrbitalBitString::<2>::from_indices(&[1, 65]),
        upper: crate::basis::gc_operators::SpinOrbitalBitString::<2>::from_indices(&[5, 90]),
    });
    // C(1)_{{0}}^{{127}}
    let c = GcOperator::C(COperator {
        sign: 1,
        lower: crate::basis::gc_operators::SpinOrbitalBitString::<2>::from_indices(&[0]),
        upper: crate::basis::gc_operators::SpinOrbitalBitString::<2>::from_indices(&[127]),
    });
    for ops in [vec![], vec![g], vec![c], vec![c, g]] {
        let fixed = pool.encode_operator_string(ops.iter().copied());
        assert_eq!(fixed.operators().collect::<Vec<_>>(), ops);
        assert_eq!(fixed, pool.encode_operator_string(ops.iter().copied()));
    }
    let empty =
        <DirectOperatorStrings as OperatorStringStorage<2>>::encode_operator_string(&mut pool, []);
    assert_eq!(empty.g_sign, 1);
    assert_eq!(empty.c_sign, 1);
    assert_ne!(
        pool.encode_operator_string([g]),
        pool.encode_operator_string([c])
    );
}

/// Changing numeric storage preserves the observable after reducing disjoint C operators.
#[test]
fn numeric_storage_roundtrip_preserves_operator_strings() {
    let a = op(0, 65);
    let b = op(1, 127);
    let combined: SmallVec<[GcOperator<SpinOrbitalBitString>; 2]> =
        a.iter().chain(b.iter()).copied().collect();
    let expected = crate::basis::quinary::algebra::reduce_op_string_bits(&combined);
    let mut table = NumericTermsGc::<f64>::with_basis(Basis::Ternary);
    table.insert_or_add(std::iter::empty(), 2.0);
    table.insert_or_add(combined, 3.0);
    for basis in [Basis::Ternary, Basis::Quinary, Basis::Ternary] {
        table = table.into_basis(basis);
        assert_eq!(table.basis(), basis);
    }
    assert_eq!(table.n_ops(), expected.len() + 1);
    for (prefactor, ops) in expected {
        assert_eq!(
            table.all_terms().find(|t| t.ops == ops).unwrap().coeff,
            3.0 * prefactor
        );
    }
    assert_eq!(
        table.all_terms().find(|t| t.ops.is_empty()).unwrap().coeff,
        2.0
    );
}

/// Symbolic storage changes preserve operator string IDs used by trig expressions.
#[test]
fn symbolic_storage_roundtrip_preserves_ids() {
    let mut table = OperatorStringTable::with_basis(Basis::Quinary);
    let operator_strings = [vec![], decode_ops(&op(0, 65)), decode_ops(&op(1, 127))];
    for (i, ops) in operator_strings.iter().enumerate() {
        assert_eq!(table.intern(ops.clone()), i as u32);
    }
    for basis in [Basis::Ternary, Basis::Quinary] {
        table.set_basis(basis);
        assert_eq!(table.basis(), basis);
        for (i, ops) in operator_strings.iter().enumerate() {
            assert_eq!(table.get(i as u32), *ops);
            assert_eq!(table.intern(ops.clone()), i as u32);
        }
    }
}

/// Quinary numeric terms rebuild shared partition positions after truncation.
#[test]
fn quinary_position_table_growth_and_rebuild() {
    let mut terms = NumericTermsQuinary::<f64>::empty();
    for index in 0..100 {
        terms.insert_or_add(op(index, index + 1), index as f64);
    }
    for partition in &mut terms.hash_partitions {
        partition.filter_terms(|_, coefficient| *coefficient > 50.0);
    }
    for index in 0..100 {
        terms.insert_or_add(op(index, index + 1), 1.0);
    }
    assert_eq!(terms.n_ops(), 100);
    for index in 0..100 {
        let expected = 1.0 + if index > 50 { index as f64 } else { 0.0 };
        assert_eq!(
            terms
                .all_terms()
                .find(|term| term.ops == op(index, index + 1))
                .unwrap()
                .coeff,
            expected
        );
    }
}

/// Complete quinary strings with equal hashes keep separate coefficients.
#[test]
fn quinary_collision_checks_compare_full_operator_strings() {
    use crate::basis::quinary::string::QuinaryString;
    use crate::hash_partition::HashPartitionedTerms;
    use std::hash::{Hash, Hasher};

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct CollidingQuinary(QuinaryString);

    impl Hash for CollidingQuinary {
        /// Give different quinary strings the same hash to exercise complete string equality.
        fn hash<H: Hasher>(&self, state: &mut H) {
            7u64.hash(state);
        }
    }

    // Add both strings repeatedly through the shared partition lookup.
    let a = CollidingQuinary(QuinaryString::<2>::from_operators(op(0, 65)));
    let b = CollidingQuinary(QuinaryString::<2>::from_operators(op(1, 127)));
    let mut terms = HashPartitionedTerms::empty(128);
    for (string, coefficient) in [(a, 1.0), (b, 2.0), (b, 3.0), (a, 4.0)] {
        terms.insert_or_add(string, coefficient);
    }
    assert_eq!(terms.n_ops(), 2);
    assert!(terms.iter().all(|(_, coefficient)| *coefficient == 5.0));
}

/// Numeric quinary routing hashes all fields of each complete string.
#[test]
fn quinary_numeric_hash_uses_complete_fields() {
    use crate::basis::quinary::string::QuinaryString;
    use crate::hash_partition::hash_partition_index;
    use std::hash::{Hash, Hasher};

    // Locate each high-index string using its complete Rust Hash representation.
    let mut terms = NumericTermsQuinary::<f64>::empty();
    for (lower, upper) in [(0, 13), (0, 63), (0, 76), (0, 127)] {
        let ops = op(lower, upper);
        let string = QuinaryString::<2>::from_operators(ops.iter().copied());
        let mut hasher = rustc_hash::FxHasher::default();
        string.hash(&mut hasher);
        terms.insert_or_add(ops, 1.0);
        assert!(
            terms.hash_partitions[hash_partition_index(hasher.finish())]
                .iter()
                .any(|(op, coefficient)| *op == string && *coefficient == 1.0)
        );
    }
}
