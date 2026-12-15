//! Complete-string hashing used by tests of the GC representations.

use super::{FNV_OFFSET, FNV_PRIME, GcOperator};
use crate::basis::gc_operators::SpinOrbitalBitString;

/// Hash kind, sign, and index sets in operator string order without operator hashes.
pub(crate) fn hash_bitop_list(ops: &[GcOperator<SpinOrbitalBitString>]) -> u64 {
    // Combine complete operator contents without using the production operator hashes.
    let mut h = FNV_OFFSET;
    for op in ops {
        h ^= (!op.is_g()) as u64;
        h = h.wrapping_mul(FNV_PRIME);
        h ^= (op.sign() as i64 + 1) as u64;
        h = h.wrapping_mul(FNV_PRIME);
        for &w in op.lower().0.iter().chain(op.upper().0.iter()) {
            h ^= w;
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    h
}
