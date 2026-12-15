use super::*;

/// Check `cross_inv` against a direct count over all index pairs for sparse, dense, and empty sets.
#[test]
fn test_cross_inv_matches_pair_count() {
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for case in 0..5_000 {
        let percent = [0, 2, 10, 50, 100][case % 5];
        let a = random_set::<3>(&mut next, percent);
        let b = random_set::<3>(&mut next, percent);
        let expected = a
            .iter_bits()
            .map(|i| b.iter_bits().filter(|&j| i > j).count() as u32)
            .sum::<u32>();
        assert_eq!(a.cross_inv(b), expected, "mismatch for a={a:?} b={b:?}");
    }
}

/// Include each index below `64 * W` with probability `percent` / 100.
fn random_set<const W: usize>(
    next: &mut impl FnMut() -> u64,
    percent: u64,
) -> SpinOrbitalBitString<W> {
    let indices: Vec<i64> = (0..64 * W as i64)
        .filter(|_| next() % 100 < percent)
        .collect();
    SpinOrbitalBitString::from_indices(&indices)
}

/// Preserve indices when widening and narrowing a bit string that fits.
#[test]
fn resizing_preserves_indices() {
    let original = SpinOrbitalBitString::<2>::from_indices(&[0, 63, 64, 127]);
    assert_eq!(original.resized::<4>().resized::<2>(), original);
}

/// Reject narrowing when it would discard a spin-orbital index.
#[test]
#[should_panic(expected = "spin-orbital indices exceed the selected word count")]
fn resizing_rejects_lost_indices() {
    SpinOrbitalBitString::<4>::from_indices(&[128]).resized::<2>();
}
