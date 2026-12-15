//! Dense position lookup checks with deliberate full-hash collisions.

use crate::hash_partition::HashPartitionedTerms;
use std::hash::{Hash, Hasher};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CollisionKey(u32);
impl Hash for CollisionKey {
    /// Give every key the same hash so equality must distinguish their contents.
    fn hash<H: Hasher>(&self, state: &mut H) {
        0_u64.hash(state);
    }
}

/// Preserve distinct strings through table growth despite identical complete hashes.
#[test]
fn collisions_merge_only_equal_strings() {
    // Grow a single partition and then update every existing coefficient.
    let mut terms = HashPartitionedTerms::<CollisionKey, f64>::empty(6);
    for index in 0..300 {
        terms.insert_or_add(CollisionKey(index), index as f64 + 1.0);
    }
    for index in 0..300 {
        terms.insert_or_add(CollisionKey(index), 0.5);
    }
    assert_eq!(terms.n_ops(), 300);
    for (key, coefficient) in terms.iter() {
        assert_eq!(*coefficient, key.0 as f64 + 1.5);
    }
}

/// Rebuild moved positions after compaction and permit reinserting removed strings.
#[test]
fn compaction_rebuilds_collision_positions() {
    // Remove alternating strings before updating the surviving entries.
    let mut terms = HashPartitionedTerms::<CollisionKey, f64>::empty(6);
    for index in 0..80 {
        terms.insert_or_add(CollisionKey(index), 1.0);
    }
    for partition in &mut terms.hash_partitions {
        partition.filter_terms(|key, _| key.0 % 2 == 0);
    }
    for index in 0..80 {
        terms.insert_or_add(CollisionKey(index), 2.0);
    }
    assert_eq!(terms.n_ops(), 80);
    for (key, coefficient) in terms.iter() {
        assert_eq!(*coefficient, if key.0 % 2 == 0 { 3.0 } else { 2.0 });
    }
}

/// Compact snapshots keep input coefficients even when merges append and update strings.
#[test]
fn compact_snapshots_survive_append_and_updates() {
    // Force all appended strings into the same vector as the saved source.
    let mut terms = HashPartitionedTerms::<CollisionKey, f64>::empty(6);
    terms.insert_or_add(CollisionKey(1), 0.25);
    let sources = terms.source_snapshot();
    for index in 2..300 {
        terms.insert_or_add(CollisionKey(index), 1.0);
    }
    terms.insert_or_add(CollisionKey(1), 0.75);
    assert_eq!(sources.len(), 1);
    assert_eq!(terms.source_term(&sources, 0), (CollisionKey(1), 0.25));
    assert_eq!(*terms.iter().find(|(key, _)| key.0 == 1).unwrap().1, 1.0);
}

/// Fixed outer partition bits still permit different inner lookup positions.
#[test]
fn position_lookup_mixes_partition_bits() {
    // Vary content-hash bits above the bits selecting the outer hash partition.
    let positions: std::collections::HashSet<_> = (0u64..128)
        .map(|index| super::position_hash((index << 12) | 7) & 4095)
        .collect();
    assert!(positions.len() > 64);
}

/// Consuming worker terms merges collisions correctly and preserves saved source coefficients.
#[test]
fn owned_worker_merging_preserves_coefficients_and_source_positions() {
    // Save a source before colliding worker strings append and update entries.
    let mut terms = HashPartitionedTerms::<CollisionKey, f64>::empty(6);
    terms.insert_or_add(CollisionKey(0), 0.25);
    let sources = terms.source_snapshot();
    let mut locals = Vec::new();
    for worker in 0..4 {
        let mut local = HashPartitionedTerms::empty(6);
        for index in 0..100 {
            local.insert_or_add(CollisionKey(index), worker as f64 + 1.0);
        }
        locals.push(local);
    }

    // Each destination combines all worker coefficients before accepting later insertions.
    terms.merge_locals(locals);
    assert_eq!(terms.n_ops(), 100);
    assert_eq!(terms.source_term(&sources, 0), (CollisionKey(0), 0.25));
    for (key, coefficient) in terms.iter() {
        assert_eq!(*coefficient, 10.0 + if key.0 == 0 { 0.25 } else { 0.0 });
    }
    terms.insert_or_add(CollisionKey(50), 2.0);
    assert_eq!(*terms.iter().find(|(key, _)| key.0 == 50).unwrap().1, 12.0);
}

/// Split snapshots keep positions aligned with saved coefficients across hash partitions.
#[test]
fn split_snapshots_preserve_coefficient_alignment() {
    // Spread distinct strings across partitions before saving their input coefficients.
    let mut terms = HashPartitionedTerms::<u64, f64>::empty(6);
    for key in 0..512 {
        terms.insert_or_add(key, key as f64 + 0.5);
    }
    let sources = terms.source_snapshot();
    assert_eq!(sources.len(), 512);
    assert_eq!(sources.positions.len(), sources.coefficients.len());

    // Change current coefficients and grow partitions without changing the saved inputs.
    for key in 0..1024 {
        terms.insert_or_add(key, 2.0);
    }
    let mut keys = std::collections::HashSet::new();
    for index in 0..sources.len() {
        let (key, coefficient) = terms.source_term(&sources, index);
        assert_eq!(coefficient, key as f64 + 0.5);
        assert!(keys.insert(key));
    }
    assert_eq!(keys.len(), 512);
}
