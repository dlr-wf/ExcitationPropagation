use crate::basis::gc_operators::SpinOrbitalBitString;
use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};

use crate::basis::gc_operators::GcOperator;

// Use the 64-bit FNV-1a offset and prime to combine ordered operator contents.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 1_099_511_628_211;

/// Hash one G or C operator using its kind, sign, and both index sets.
#[inline]
pub(crate) fn hash_bitop<const W: usize>(op: &GcOperator<SpinOrbitalBitString<W>>) -> u64 {
    let mut hasher = FxHasher::default();
    op.hash(&mut hasher);
    hasher.finish()
}

/// Combine operator hashes in operator string order, including repeated operators.
#[inline]
pub(crate) fn hash_operator_hashes(hashes: impl Iterator<Item = u64>) -> u64 {
    hashes.fold(FNV_OFFSET, |h, operator_hash| {
        (h ^ operator_hash).wrapping_mul(FNV_PRIME)
    })
}

#[cfg(test)]
#[path = "tests/gc_hashing.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/gc_hashing_test_support.rs"]
mod test_support;
#[cfg(test)]
pub(crate) use test_support::hash_bitop_list;
