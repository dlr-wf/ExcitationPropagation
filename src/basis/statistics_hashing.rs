//! Hash helpers for approximate distinct-operator counts in the diagnostics.

/// Mix all input bits into a 64-bit hash.
#[inline]
pub(super) fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x
}

/// Hash one operator's index set. The seed differs between `lower` and `upper` at the call site, so
/// the combination is not symmetric under swapping them.
#[inline]
pub(super) fn hash_spin_orbital_bits(m: &[u64], seed: u64) -> u64 {
    let mut h = seed;
    for w in m.iter() {
        h = mix64(h ^ w).wrapping_add(0x9e37_79b9_7f4a_7c15);
    }
    h
}
