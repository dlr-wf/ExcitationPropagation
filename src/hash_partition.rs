use crate::coefficient::Coeff;
use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};

/// Number of hash partitions used to group numeric terms by operator-string hash.
/// Each partition groups terms whose operator-string hashes have the same lowest bits.
/// Matching operator strings always enter the same partition, where their coefficients are added.
/// Different partitions can be processed independently by parallel workers.
/// This count must be a power of 2 because the lowest hash bits select the partition.
pub(crate) const HASH_PARTITIONS: usize = 4096;

/// Route a content hash to one of the power-of-two hash partitions.
#[inline]
pub(crate) fn hash_partition_index(hash: u64) -> usize {
    // The partition count is a power of 2, so its low hash bits select the partition.
    (hash as usize) & (HASH_PARTITIONS - 1)
}

/// Dense operator strings and coefficients indexed by compact vector positions.
#[derive(Clone, Debug)]
pub(crate) struct HashPartition<Op, C> {
    terms: Vec<(Op, C)>,
    positions: hashbrown::HashTable<u32>,
}

impl<Op, C> Default for HashPartition<Op, C> {
    /// Create an empty term vector and position table without entry allocations.
    fn default() -> Self {
        Self {
            terms: Vec::new(),
            positions: hashbrown::HashTable::new(),
        }
    }
}

impl<Op, C> HashPartition<Op, C> {
    /// Visit each string and coefficient in dense vector order without copying them.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&Op, &C)> {
        self.terms.iter().map(|(op, coefficient)| (op, coefficient))
    }

    /// Return the number of strings in this hash partition.
    pub(crate) fn len(&self) -> usize {
        self.terms.len()
    }
}

/// Return the FxHasher hash of operator string `op` for selecting its outer hash partition.
fn content_hash<Op: Hash>(op: &Op) -> u64 {
    let mut hasher = FxHasher::default();
    op.hash(&mut hasher);
    hasher.finish()
}

/// Mix the operator-string content hash `hash` for lookup within its selected hash partition.
fn position_hash(hash: u64) -> u64 {
    // The outer partition fixes the lowest content-hash bits, so mix them before lookup.
    let mut hasher = FxHasher::default();
    hash.hash(&mut hasher);
    hasher.finish()
}

impl<Op: Eq + Hash, C: Coeff> HashPartition<Op, C> {
    /// Add `coefficient` to the term with operator string `op`, or append a new term when `op` is absent.
    /// Use `hash`, equal to `content_hash(&op)`, for its position lookup.
    /// Panics if a new term position cannot fit in u32.
    #[inline]
    fn insert_or_add_hashed(&mut self, op: Op, coefficient: C, hash: u64) {
        // Compare actual strings through their vector positions, including hash collisions.
        let terms = &mut self.terms;
        match self.positions.entry(
            position_hash(hash),
            |&index| terms[index as usize].0 == op,
            |&index| position_hash(content_hash(&terms[index as usize].0)),
        ) {
            hashbrown::hash_table::Entry::Occupied(entry) => {
                let coefficient_slot = &mut terms[*entry.get() as usize].1;
                *coefficient_slot = coefficient_slot.add(coefficient);
            }
            hashbrown::hash_table::Entry::Vacant(entry) => {
                let index =
                    u32::try_from(terms.len()).expect("hash partition exceeds u32 positions");
                terms.push((op, coefficient));
                entry.insert(index);
            }
        }
    }

    /// Rebuild positions to match the current dense vector after its entries move.
    fn rebuild_positions(&mut self) {
        // Recompute hashes because no hash is saved beside each term.
        let terms = &self.terms;
        let mut positions = hashbrown::HashTable::with_capacity(terms.len());
        for (index, (op, _)) in terms.iter().enumerate() {
            positions.insert_unique(
                position_hash(content_hash(op)),
                u32::try_from(index).expect("hash partition exceeds u32 positions"),
                |&index| position_hash(content_hash(&terms[index as usize].0)),
            );
        }
        self.positions = positions;
    }

    /// Keep terms for which `keep` returns true, applying any coefficient changes made by `keep`.
    /// Compact the vector and rebuild positions when terms are removed.
    /// The predicate cannot change operator strings.
    pub(crate) fn filter_terms(&mut self, mut keep: impl FnMut(&Op, &mut C) -> bool) {
        // Compact the vector before rebuilding references to moved entries.
        let previous_length = self.terms.len();
        self.terms
            .retain_mut(|(op, coefficient)| keep(op, coefficient));
        if self.terms.len() != previous_length {
            self.rebuild_positions();
        }
    }
}

/// Numeric terms grouped by content hash, with dense strings in every partition.
#[derive(Clone, Debug)]
pub(crate) struct HashPartitionedTerms<Op, C> {
    pub hash_partitions: Vec<HashPartition<Op, C>>,
    pub n_spin_orbitals: usize,
}

impl<Op: Eq + Hash, C: Coeff> HashPartitionedTerms<Op, C> {
    /// Create empty terms for `n_spin_orbitals` spin orbitals.
    pub(crate) fn empty(n_spin_orbitals: usize) -> Self {
        Self {
            hash_partitions: (0..HASH_PARTITIONS)
                .map(|_| HashPartition::default())
                .collect(),
            n_spin_orbitals,
        }
    }

    /// Add `coeff` to the coefficient of `op`, inserting the string when absent.
    #[inline]
    pub(crate) fn insert_or_add(&mut self, op: Op, coeff: C) {
        let hash = content_hash(&op);
        let index = hash_partition_index(hash);
        self.hash_partitions[index].insert_or_add_hashed(op, coeff, hash);
    }

    /// Return the number of distinct strings across all hash partitions.
    pub(crate) fn n_ops(&self) -> usize {
        self.hash_partitions.iter().map(HashPartition::len).sum()
    }

    /// Truncate zero coefficients and rebuild positions in affected hash partitions.
    pub(crate) fn remove_zeros(&mut self) {
        for partition in &mut self.hash_partitions {
            partition.filter_terms(|_, coefficient| *coefficient != C::default());
        }
    }
}

/// Compact source positions and saved coefficients for 1 numeric propagation step.
#[derive(Clone, Debug)]
pub(crate) struct NumericSources<C> {
    positions: Vec<(u32, u32)>,
    coefficients: Vec<C>,
}

impl<C> NumericSources<C> {
    /// Return the number of source strings whose input coefficients were saved.
    pub(crate) fn len(&self) -> usize {
        self.positions.len()
    }
}

impl<Op: Copy + Eq + Hash + Send + Sync, C: Coeff> HashPartitionedTerms<Op, C> {
    /// Save current string positions and coefficients without copying operator strings.
    /// Strings must remain at these positions until all sources have been processed.
    pub(crate) fn source_snapshot(&self) -> NumericSources<C> {
        use rayon::prelude::*;

        // Collect compact positions without copying the strings or their coefficients.
        let positions: Vec<(u32, u32)> = self
            .hash_partitions
            .par_iter()
            .enumerate()
            .flat_map_iter(|(partition, terms)| {
                let length =
                    u32::try_from(terms.terms.len()).expect("hash partition exceeds u32 positions");
                (0..length).map(move |position| (partition as u32, position))
            })
            .collect();

        // Fill saved coefficients through an indexed pass with a known output length.
        let coefficients = positions
            .par_iter()
            .map(|&(partition, position)| {
                self.hash_partitions[partition as usize].terms[position as usize].1
            })
            .collect();
        NumericSources {
            positions,
            coefficients,
        }
    }

    /// Copy the operator string at `index` in `sources` and return its saved input coefficient.
    /// The snapshot must belong to these terms before any compaction moves strings.
    #[inline]
    pub(crate) fn source_term(&self, sources: &NumericSources<C>, index: usize) -> (Op, C) {
        let (partition, position) = sources.positions[index];
        let op = self.hash_partitions[partition as usize].terms[position as usize].0;
        (op, sources.coefficients[index])
    }

    /// Consume `locals`, adding their coefficients to matching strings or appending absent strings.
    /// Merge corresponding partitions in parallel and release each worker partition after merging it.
    pub(crate) fn merge_locals(&mut self, locals: Vec<Self>) {
        use rayon::prelude::*;

        // Group owned worker partitions by destination so each can be released after merging.
        let mut partitions_by_destination: Vec<Vec<HashPartition<Op, C>>> = (0..HASH_PARTITIONS)
            .map(|_| Vec::with_capacity(locals.len()))
            .collect();
        for local in locals {
            for (index, partition) in local.hash_partitions.into_iter().enumerate() {
                partitions_by_destination[index].push(partition);
            }
        }

        // Merge each destination independently and release its temporary terms on the same worker.
        self.hash_partitions
            .par_iter_mut()
            .zip(partitions_by_destination.into_par_iter())
            .for_each(|(partition, source_partitions)| {
                for source in source_partitions {
                    for (op, coefficient) in source.terms {
                        partition.insert_or_add_hashed(op, coefficient, content_hash(&op));
                    }
                }
            });
    }
}

#[cfg(test)]
#[path = "tests/hash_partition_test_support.rs"]
mod test_support;

#[cfg(test)]
#[path = "tests/hash_partition.rs"]
mod tests;
