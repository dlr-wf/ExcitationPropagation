//! Collision, growth, stable-ID, and compaction checks for dense string lookup.

use crate::operator_string_table::DenseStringTable;
use std::hash::{Hash, Hasher};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CollisionString(u32);

impl Hash for CollisionString {
    /// Force collisions so full equality must distinguish each complete string.
    fn hash<H: Hasher>(&self, state: &mut H) {
        0u64.hash(state);
    }
}

/// Appending colliding strings preserves previous IDs and their nonnumeric values.
#[test]
fn collisions_and_growth_preserve_ids_and_values() {
    // Grow the table with expression-like values that do not implement Coeff.
    let mut table = DenseStringTable::default();
    for index in 0..300 {
        assert_eq!(
            table.intern_with(CollisionString(index), || vec![index]),
            index
        );
    }

    // Reusing every string preserves its original value and vector position.
    for index in (0..300).rev() {
        assert_eq!(
            table.intern_with(CollisionString(index), || vec![999]),
            index
        );
        assert_eq!(*table.string(index), CollisionString(index));
    }
    assert_eq!(table.len(), 300);
    assert!(table.iter().all(|(op, value)| value == &[op.0]));
}

/// Compaction rebuilds moved positions before existing and removed strings are inserted.
#[test]
fn filtering_rebuilds_positions_for_expression_values() {
    // Remove alternating entries and then merge values through the lookup table.
    let mut table = DenseStringTable::default();
    for index in 0..80 {
        table.insert(CollisionString(index), vec![index]);
    }
    table.filter_entries(|op, _| op.0 % 2 == 0);
    for index in 0..80 {
        table
            .get_or_insert_default(CollisionString(index))
            .push(100);
    }

    // Existing expression vectors survive and removed strings receive new values.
    assert_eq!(table.len(), 80);
    for (op, value) in table.iter() {
        assert_eq!(
            *value,
            if op.0 % 2 == 0 {
                vec![op.0, 100]
            } else {
                vec![100]
            }
        );
    }
}
