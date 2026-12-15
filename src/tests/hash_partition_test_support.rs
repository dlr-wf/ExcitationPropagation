//! Read access to canonical terms used by tests.

use std::hash::Hash;

use super::HashPartitionedTerms;
use crate::coefficient::Coeff;

impl<Op: Eq + Hash, C: Coeff> HashPartitionedTerms<Op, C> {
    /// Visit operators and their coefficients.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&Op, &C)> {
        self.hash_partitions.iter().flat_map(|s| s.iter())
    }
}

impl<Op: Copy + Eq + Hash + Send + Sync, C: Coeff> HashPartitionedTerms<Op, C> {
    /// Copy current strings and coefficients so merged branches cannot affect this propagation input.
    pub(crate) fn snapshot(&self) -> Vec<(Op, C)> {
        use rayon::prelude::*;
        self.hash_partitions
            .par_iter()
            .flat_map_iter(|p| p.terms.iter().copied())
            .collect()
    }
}
