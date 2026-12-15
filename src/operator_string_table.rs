//! Dense operator strings with collision-checked vector-position lookup.

use rayon::prelude::*;
use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};

/// Distinct operator strings and their values, indexed by compact vector positions.
/// Appending strings preserves all existing IDs.
#[derive(Clone, Debug)]
pub(crate) struct DenseStringTable<Op, V> {
    entries: Vec<(Op, V)>,
    positions: hashbrown::HashTable<u32>,
}

impl<Op, V> Default for DenseStringTable<Op, V> {
    /// Create an empty string vector and position table without entry allocations.
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            positions: hashbrown::HashTable::new(),
        }
    }
}

/// Hash every field of `op` used to compare complete operator strings.
fn string_hash<Op: Hash>(op: &Op) -> u64 {
    let mut hasher = FxHasher::default();
    op.hash(&mut hasher);
    hasher.finish()
}

impl<Op: Eq + Hash, V> DenseStringTable<Op, V> {
    /// Return the ID of `op`, appending it with `value` only when absent.
    /// Panics if a new string ID cannot fit in u32.
    pub(crate) fn intern_with(&mut self, op: Op, value: impl FnOnce() -> V) -> u32 {
        // Compare complete strings after matching hashes, including during table growth.
        let entries = &mut self.entries;
        match self.positions.entry(
            string_hash(&op),
            |&id| entries[id as usize].0 == op,
            |&id| string_hash(&entries[id as usize].0),
        ) {
            hashbrown::hash_table::Entry::Occupied(entry) => *entry.get(),
            hashbrown::hash_table::Entry::Vacant(entry) => {
                let id =
                    u32::try_from(entries.len()).expect("operator-string table exceeds u32 IDs");
                entries.push((op, value()));
                entry.insert(id);
                id
            }
        }
    }

    /// Borrow the value of `op`, inserting its default value when absent.
    pub(crate) fn get_or_insert_default(&mut self, op: Op) -> &mut V
    where
        V: Default,
    {
        let id = self.intern_with(op, V::default);
        &mut self.entries[id as usize].1
    }

    /// Replace the value for `op`, appending the string when absent.
    pub(crate) fn insert(&mut self, op: Op, value: V)
    where
        V: Default,
    {
        *self.get_or_insert_default(op) = value;
    }

    /// Keep entries selected by `keep`, applying its value changes before rebuilding moved positions.
    /// Compaction changes IDs, so callers must not save IDs across this operation.
    pub(crate) fn filter_entries(&mut self, mut keep: impl FnMut(&Op, &mut V) -> bool) {
        // Compact values and rebuild string positions only when entries were removed.
        let previous_length = self.entries.len();
        self.entries.retain_mut(|(op, value)| keep(op, value));
        if self.entries.len() == previous_length {
            return;
        }
        let entries = &self.entries;
        self.positions = hashbrown::HashTable::with_capacity(entries.len());
        for (id, (op, _)) in entries.iter().enumerate() {
            self.positions.insert_unique(
                string_hash(op),
                u32::try_from(id).expect("operator-string table exceeds u32 IDs"),
                |&id| string_hash(&entries[id as usize].0),
            );
        }
    }
}

impl<Op, V> DenseStringTable<Op, V> {
    /// Borrow the complete operator string at `id`, which must belong to this table.
    pub(crate) fn string(&self, id: u32) -> &Op {
        &self.entries[id as usize].0
    }

    /// Return the number of distinct strings in the dense vector.
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Visit strings and values in vector order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&Op, &V)> {
        self.entries.iter().map(|(op, value)| (op, value))
    }

    /// Visit values in vector order.
    pub(crate) fn values(&self) -> impl Iterator<Item = &V> {
        self.entries.iter().map(|(_, value)| value)
    }

    /// Visit mutable values in vector order without changing string positions.
    #[cfg(test)]
    pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.entries.iter_mut().map(|(_, value)| value)
    }

    /// Visit complete strings in vector order.
    #[cfg(test)]
    pub(crate) fn keys(&self) -> impl Iterator<Item = &Op> {
        self.entries.iter().map(|(op, _)| op)
    }

    /// Visit strings and values in parallel without changing their positions.
    pub(crate) fn par_iter(&self) -> impl IndexedParallelIterator<Item = (&Op, &V)>
    where
        Op: Sync,
        V: Sync,
    {
        self.entries.par_iter().map(|(op, value)| (op, value))
    }

    /// Visit strings and mutable values in parallel without changing string positions.
    pub(crate) fn par_iter_mut(&mut self) -> impl IndexedParallelIterator<Item = (&Op, &mut V)>
    where
        Op: Send + Sync,
        V: Send,
    {
        self.entries.par_iter_mut().map(|(op, value)| (&*op, value))
    }
}

impl<Op, V> IntoIterator for DenseStringTable<Op, V> {
    type Item = (Op, V);
    type IntoIter = std::vec::IntoIter<Self::Item>;

    /// Consume the table and return strings and values in vector order.
    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl<'a, Op, V> IntoIterator for &'a DenseStringTable<Op, V> {
    type Item = (&'a Op, &'a V);
    type IntoIter = std::iter::Map<std::slice::Iter<'a, (Op, V)>, fn(&'a (Op, V)) -> Self::Item>;

    /// Borrow every string and value in vector order.
    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter().map(|(op, value)| (op, value))
    }
}

impl<Op: Eq + Hash, V: Default> FromIterator<(Op, V)> for DenseStringTable<Op, V> {
    /// Collect strings and values, replacing the value of repeated strings.
    fn from_iter<T: IntoIterator<Item = (Op, V)>>(iter: T) -> Self {
        let mut table = Self::default();
        for (op, value) in iter {
            table.insert(op, value);
        }
        table
    }
}

#[cfg(test)]
#[path = "tests/operator_string_table.rs"]
mod tests;
