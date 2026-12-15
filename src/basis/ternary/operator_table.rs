use crate::basis::gc_operator_strings::OperatorStringStorage;
use crate::basis::gc_operators::SpinOrbitalBitString;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::basis::gc_operators::GcOperator;

use crate::basis::gc_hashing::{hash_bitop, hash_operator_hashes};
use crate::basis::ternary::string::TernaryString;

/// Ordered operator IDs belonging to one operator table.
pub(crate) type OperatorStringIds = SmallVec<[u32; 2]>;

/// Distinct G and C operators, indexed by collision-checked operator hashes.
#[derive(Clone, Debug, Default)]
pub(crate) struct OperatorTable<const W: usize = 2> {
    operators: Vec<GcOperator<SpinOrbitalBitString<W>>>,
    hashes: Vec<u64>,
    index: FxHashMap<u64, u32>,
    overflow: FxHashMap<u64, SmallVec<[u32; 1]>>,
}

impl<const W: usize> OperatorTable<W> {
    /// Intern ordered operators and compute their operator string hash in the same pass.
    pub(crate) fn intern_operator_string(
        &mut self,
        operators: impl IntoIterator<Item = GcOperator<SpinOrbitalBitString<W>>>,
    ) -> (OperatorStringIds, u64) {
        // Intern each operator while hashing the full string in the same order.
        let mut operator_string = OperatorStringIds::new();
        let hash = hash_operator_hashes(operators.into_iter().map(|operator| {
            let hash = hash_bitop(&operator);
            operator_string.push(self.intern_hashed(operator, hash));
            hash
        }));
        (operator_string, hash)
    }

    /// Resolve hash collisions by comparing complete operators before reusing an ID.
    fn intern_hashed(&mut self, operator: GcOperator<SpinOrbitalBitString<W>>, hash: u64) -> u32 {
        // Compare full operators among entries with the same hash before allocating an ID.
        if let Some(&first) = self.index.get(&hash) {
            if self.get(first) == &operator {
                return first;
            }
            if let Some(bucket) = self.overflow.get(&hash) {
                for &id in bucket {
                    if self.get(id) == &operator {
                        return id;
                    }
                }
            }
        }

        // Append a distinct operator and index its hash without changing existing IDs.
        let id = u32::try_from(self.operators.len()).expect("operator table exceeds u32 indices");
        self.operators.push(operator);
        self.hashes.push(hash);
        match self.index.entry(hash) {
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(id);
            }
            std::collections::hash_map::Entry::Occupied(_) => {
                self.overflow.entry(hash).or_default().push(id);
            }
        }
        id
    }

    /// Borrow the operator represented by an ID from this table.
    #[inline]
    pub(crate) fn get(&self, id: u32) -> &GcOperator<SpinOrbitalBitString<W>> {
        &self.operators[id as usize]
    }

    /// Copy the operators in operator string order for use by the algebra.
    #[inline]
    pub(crate) fn resolve(&self, operator_string: &[u32]) -> TernaryString<W> {
        operator_string.iter().map(|&id| *self.get(id)).collect()
    }

    /// Hash an ordered operator string using its individual operator hashes.
    #[inline]
    pub(crate) fn operator_string_hash(&self, operator_string: &[u32]) -> u64 {
        hash_operator_hashes(operator_string.iter().map(|&id| self.hashes[id as usize]))
    }

    /// Replace each operator ID with its entry in the supplied destination mapping.
    pub(crate) fn remap(operator_string: &mut OperatorStringIds, ids: &[u32]) {
        for id in operator_string {
            *id = ids[*id as usize];
        }
    }
    /// Mark each shared operator ID referenced by the string as live.
    pub(crate) fn mark_live(operator_string: &OperatorStringIds, live: &mut [bool]) {
        for &id in operator_string {
            live[id as usize] = true;
        }
    }

    /// Copy distinct operators into this table and map the source IDs to their new IDs.
    pub(crate) fn import(&mut self, source: &Self) -> Vec<u32> {
        source
            .operators
            .iter()
            .zip(&source.hashes)
            .map(|(&operator, &hash)| self.intern_hashed(operator, hash))
            .collect()
    }

    /// Remove unreferenced operators and return the replacement IDs when any were removed.
    pub(crate) fn compact(&mut self, live: &[bool]) -> Option<Vec<u32>> {
        // Skip compaction when every shared operator remains referenced.
        if live.iter().all(|&used| used) {
            return None;
        }

        // Rebuild the shared table and map the remaining IDs to their new positions.
        let mut replacement = Self::default();
        let mut ids = vec![u32::MAX; self.operators.len()];
        for (old, &operator) in self.operators.iter().enumerate() {
            if live[old] {
                ids[old] = replacement.intern_hashed(operator, self.hashes[old]);
            }
        }
        *self = replacement;
        Some(ids)
    }

    /// Count the distinct operators in this table.
    pub(crate) fn len(&self) -> usize {
        self.operators.len()
    }
}

#[cfg(test)]
#[path = "tests/operator_table_test_support.rs"]
mod test_support;

#[cfg(test)]
#[path = "tests/operator_table.rs"]
mod tests;

impl<const W: usize> OperatorStringStorage<W> for OperatorTable<W> {
    type OperatorString = OperatorStringIds;

    /// Intern `operators` and return their ordered string of shared IDs.
    fn encode_operator_string(
        &mut self,
        operators: impl IntoIterator<Item = GcOperator<SpinOrbitalBitString<W>>>,
    ) -> OperatorStringIds {
        OperatorTable::<W>::intern_operator_string(self, operators).0
    }
    /// Iterate full operators by looking up the string's IDs in their stored order.
    fn iter<'a>(
        &'a self,
        operator_string: &'a OperatorStringIds,
    ) -> impl Iterator<Item = GcOperator<SpinOrbitalBitString<W>>> + Clone {
        operator_string.iter().map(|&id| *self.get(id))
    }
}
