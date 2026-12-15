use super::*;
use crate::basis::gc_operators::SpinOrbitalBitString;

/// Build an operator with independently chosen kind, sign, and index sets.
fn operator(
    kind: bool,
    sign: i8,
    lower: &[i64],
    upper: &[i64],
) -> GcOperator<SpinOrbitalBitString> {
    GcOperator::new(
        kind,
        sign,
        SpinOrbitalBitString::from_indices(lower),
        SpinOrbitalBitString::from_indices(upper),
    )
}

/// Reuse operators while preserving operator string order and repetition.
#[test]
fn operators_share_ids_across_distinct_operator_strings() {
    let mut table = OperatorTable::default();
    let c = operator(false, 1, &[0], &[65]);
    let g = operator(true, -1, &[3], &[127]);
    let c_id = table.intern(c);
    let g_id = table.intern(g);
    assert_eq!(table.intern(c), c_id);
    assert_eq!(table.intern(g), g_id);
    assert_eq!(table.operators.len(), 2);
    assert_eq!(table.resolve(&[c_id, g_id]).as_slice(), &[c, g]);
    assert_eq!(table.resolve(&[g_id, c_id, c_id]).as_slice(), &[g, c, c]);
    assert_ne!(
        table.operator_string_hash(&[c_id, g_id]),
        table.operator_string_hash(&[g_id, c_id])
    );
}

/// Keep distinct operators separate when their supplied hashes collide.
#[test]
fn forced_operator_collisions_keep_operators_distinct() {
    let mut table = OperatorTable::default();
    let a = operator(false, 1, &[0], &[65]);
    let variants = [
        a,
        operator(true, 1, &[0], &[65]),
        operator(false, -1, &[0], &[65]),
        operator(false, 1, &[1], &[65]),
        operator(false, 1, &[0], &[66]),
    ];
    for (expected, operator) in variants.into_iter().enumerate() {
        assert_eq!(table.intern_hashed(operator, 42), expected as u32);
    }
    for (expected, operator) in variants.into_iter().enumerate() {
        assert_eq!(table.intern_hashed(operator, 42), expected as u32);
        assert_eq!(table.get(expected as u32), &operator);
    }
    assert_eq!(table.operators.len(), variants.len());
}

/// Preserve operators and operator string hashes when importing pool IDs.
#[test]
fn imported_ids_resolve_to_the_same_operators_and_operator_string_hash() {
    let mut source = OperatorTable::default();
    let mut target = OperatorTable::default();
    let c = operator(false, -1, &[64], &[127]);
    let g = operator(true, 1, &[2], &[4]);
    let ids = [source.intern(c), source.intern(g)];
    target.intern(g);
    let remap = target.import(&source);
    let imported: Vec<_> = ids.iter().map(|&id| remap[id as usize]).collect();
    assert_eq!(source.resolve(&ids), target.resolve(&imported));
    assert_eq!(
        source.operator_string_hash(&ids),
        target.operator_string_hash(&imported)
    );
    assert_eq!(target.operators.len(), 2);
}

/// Release unused operators while preserving the remaining operators and their hashes.
#[test]
fn compaction_remaps_surviving_operators() {
    let mut table = OperatorTable::default();
    table.intern(operator(false, 1, &[0], &[1]));
    let g = operator(true, -1, &[64], &[127]);
    let id = table.intern(g);
    let hash = table.operator_string_hash(&[id]);
    let ids = table.compact(&[false, true]).unwrap();
    assert_eq!(table.len(), 1);
    assert_eq!(table.get(ids[id as usize]), &g);
    assert_eq!(table.operator_string_hash(&[ids[id as usize]]), hash);
    assert!(table.compact(&[true]).is_none());
}

/// Interning preserves cached operator string hashes for empty and repeated operators.
#[test]
fn fused_operator_string_interning_matches_cached_hashes() {
    let mut table = OperatorTable::default();
    let c = operator(false, 1, &[0], &[65]);
    let g = operator(true, -1, &[3], &[127]);
    for operators in [vec![], vec![c], vec![c, g, c], vec![g, c]] {
        let (ids, hash) = table.intern_operator_string(operators.clone());
        assert_eq!(table.resolve(&ids).as_slice(), operators.as_slice());
        assert_eq!(hash, table.operator_string_hash(&ids));
        let (reused, repeated_hash) = table.intern_operator_string(operators);
        assert_eq!(ids, reused);
        assert_eq!(hash, repeated_hash);
    }
    assert_eq!(table.len(), 2);
}

/// Import and compaction reuse the supplied hashes, including forced collisions.
#[test]
fn cached_hashes_survive_import_and_compaction() {
    let a = operator(false, 1, &[0], &[65]);
    let b = operator(true, -1, &[2], &[127]);
    let mut source = OperatorTable::default();
    source.intern_hashed(a, 7);
    source.intern_hashed(b, 7);
    let mut target = OperatorTable::default();
    let ids = target.import(&source);
    assert_eq!(target.hashes, vec![7, 7]);
    assert_eq!(target.get(ids[0]), &a);
    assert_eq!(target.get(ids[1]), &b);
    let remap = target.compact(&[false, true]).unwrap();
    assert_eq!(target.hashes, vec![7]);
    assert_eq!(target.intern_hashed(b, 7), remap[1]);
    assert_eq!(target.len(), 1);
}
