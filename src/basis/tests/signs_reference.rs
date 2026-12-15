//! Simple reference sign and swap-count functions used by tests.

use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use rustc_hash::FxHashMap;

/// μ_p^q = (-1)^{ Σ_{n≥1} |p_n| · Σ_{m<n} |q_m| }
pub(crate) fn mu_prefactor_two_idx(p: &[&[i64]], q: &[&[i64]]) -> i32 {
    if p.len() != q.len() {
        return 0;
    }
    let mut exponent: usize = 0;
    for n in 1..p.len() {
        for m in 0..n {
            exponent += p[n].len() * q[m].len();
        }
    }
    if exponent % 2 == 0 { 1 } else { -1 }
}

/// η_{p,r}^{q,s} = -(-1)^{ (|p|+|q|)(|r|+|s|) - |(p∪q) ∩ (r∪s)| }
pub(crate) fn eta_prefactor(p: &[i64], q: &[i64], r: &[i64], s: &[i64]) -> i32 {
    let p_u_q: Vec<i64> = p.iter().chain(q.iter()).copied().collect();
    let r_u_s: Vec<i64> = r.iter().chain(s.iter()).copied().collect();
    let last_term = p_u_q.iter().filter(|x| r_u_s.contains(x)).count();
    let exponent = (p.len() + q.len()) * (r.len() + s.len()) - last_term;
    let base: i32 = if exponent % 2 == 0 { 1 } else { -1 };
    -base
}

/// Number of pairwise swaps (inversions) needed to convert `a` into `b`.
pub(crate) fn n_pairwise_swaps(a: &[i64], b: &[i64]) -> i32 {
    let n = a.len();
    if n != b.len() || n <= 1 {
        return 0;
    }
    let pos: FxHashMap<i64, usize> = a.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let mapped: Vec<usize> = b.iter().map(|v| pos[v]).collect();
    let mut inversions = 0i32;
    for i in 0..n - 1 {
        for j in i + 1..n {
            if mapped[i] > mapped[j] {
                inversions += 1;
            }
        }
    }
    inversions
}

/// Like `n_pairwise_swaps` but handles duplicate elements in `a`.
pub(crate) fn n_pairwise_swaps_w_duplicates(mut a: Vec<i64>, b: &[i64]) -> i32 {
    let mut swaps = 0i32;
    loop {
        let mut found = false;
        let mut seen: FxHashMap<i64, usize> = FxHashMap::default();
        let mut break_i = 0usize;
        let mut break_j = 0usize;
        for (j, &x) in a.iter().enumerate() {
            if let Some(&i) = seen.get(&x) {
                swaps += (j - i - 1) as i32;
                break_i = i;
                break_j = j;
                found = true;
                break;
            }
            seen.insert(x, j);
        }
        if found {
            a.remove(break_j);
            a.remove(break_i);
        } else {
            break;
        }
    }
    swaps + n_pairwise_swaps(&a, b)
}

/// Return the index-crossing sign for merging the ordered G operators, or zero for unequal lengths.
/// For equally long lists, compute μ = (-1)^(Σ_{0 <= m < n < len(p)} |p[n]| * |q[m]|).
/// Here p[n] and q[n] are the lower and upper index sets of operator n, and |x| counts indices.
/// Empty lists give μ = 1.
pub(crate) fn mu_prefactor_bits<const W: usize>(
    p: &[SpinOrbitalBitString<W>],
    q: &[SpinOrbitalBitString<W>],
) -> i32 {
    if p.len() != q.len() {
        return 0;
    }
    let mut exponent: usize = 0;
    for n in 1..p.len() {
        for m in 0..n {
            exponent += (p[n].count() * q[m].count()) as usize;
        }
    }
    if exponent % 2 == 0 { 1 } else { -1 }
}

/// Return the sign ±1 from cancelling the excitation indices against the overlapping G operators.
/// `overlapping` yields the oriented `(lower, upper)` index sets of each overlapping G operator, and `p` and `q` are their unions.
/// The source order lists `exc_upper`, `exc_lower`, every upper set, and every lower set.
/// The output order lists `exc_upper \ p`, every upper set without `exc_lower`, `exc_lower \ q`, and every lower set without `exc_upper`.
/// Compute (-1)^(Inv(source) + Inv(output)), where Inv(x) = Σ_{i < j} [x[i] > x[j]].
/// Form each sequence by listing the indices of each set in ascending order, keeping the set order above.
/// The brackets equal 1 when their condition holds and 0 otherwise, so equal indices add no crossings.
pub(crate) fn g_overlap_crossing_sign<const W: usize>(
    exc_lower: SpinOrbitalBitString<W>,
    exc_upper: SpinOrbitalBitString<W>,
    overlapping: impl Iterator<Item = (SpinOrbitalBitString<W>, SpinOrbitalBitString<W>)> + Clone,
) -> i32 {
    // Collect the union of the overlapping lower and upper index sets.
    let (p, q) = overlapping.clone().fold(
        (SpinOrbitalBitString::empty(), SpinOrbitalBitString::empty()),
        |(p, q), (lower, upper)| (p.or(lower), q.or(upper)),
    );

    // List the index sets of the source order and of the output order.
    let source = [exc_upper, exc_lower]
        .into_iter()
        .chain(overlapping.clone().map(|(_, upper)| upper))
        .chain(overlapping.clone().map(|(lower, _)| lower));
    let output = std::iter::once(exc_upper.andnot(p))
        .chain(
            overlapping
                .clone()
                .map(|(_, upper)| upper.andnot(exc_lower)),
        )
        .chain(std::iter::once(exc_lower.andnot(q)))
        .chain(overlapping.map(|(lower, _)| lower.andnot(exc_upper)));

    // Count the swaps that sort each order into ascending order.
    // Each cancelled index pair adds an even number of swaps, so only the parity of the sum matters.
    // Only the parity of each index count in the earlier sets matters, so combine them with xor.
    let mut swaps = 0;
    let mut earlier = SpinOrbitalBitString::empty();
    for set in source {
        swaps += earlier.cross_inv(set);
        earlier = earlier.xor(set);
    }
    let mut earlier = SpinOrbitalBitString::empty();
    for set in output {
        swaps += earlier.cross_inv(set);
        earlier = earlier.xor(set);
    }
    if swaps % 2 == 0 { 1 } else { -1 }
}
