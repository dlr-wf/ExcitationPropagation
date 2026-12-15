//! Expand operator strings into the GN basis.

use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use smallvec::SmallVec;

/// Expand the unoccupied-index conditions `u` using `N̄^u = Σ_{w ⊆ u} (−1)^{|w|} N^w`.
/// Return `(prefactor, indices)` for each N string, including the empty and full subsets of `u`.
/// An empty `u` returns the identity with prefactor 1.0.
pub(crate) fn expand_nbar<const W: usize>(
    u: SpinOrbitalBitString<W>,
) -> SmallVec<[(f64, SpinOrbitalBitString<W>); 8]> {
    u.subsets()
        .map(|w| {
            let sign = if w.count() % 2 == 1 { -1.0 } else { 1.0 };
            (sign, w)
        })
        .collect()
}

/// Expand the C operator with relative sign `lambda`, lower indices `p`, and upper indices `q` into N strings.
/// Use `C(λ)_p^q = N^q N̄^p + λ N^p N̄^q` and return `(prefactor, indices)` for each N string.
/// Requires disjoint `p` and `q` and `lambda` equal to +1 or -1.
/// Empty index sets give the identity with prefactor 2.0 for +1 and no contributions for -1.
pub(crate) fn expand_c<const W: usize>(
    lambda: i8,
    p: SpinOrbitalBitString<W>,
    q: SpinOrbitalBitString<W>,
) -> SmallVec<[(f64, SpinOrbitalBitString<W>); 8]> {
    // The 2 occupation patterns require the lower and upper indices to be disjoint.
    debug_assert!(!p.overlaps(q));
    let lam = lambda as f64;
    let mut out: SmallVec<[(f64, SpinOrbitalBitString<W>); 8]> = SmallVec::new();
    // Expand both occupation patterns without counting their common full set twice.
    for u in p.proper_subsets() {
        let sign = if u.count() % 2 == 1 { -1.0 } else { 1.0 };
        out.push((sign, q.or(u)));
    }
    for v in q.proper_subsets() {
        let sign = if v.count() % 2 == 1 { -1.0 } else { 1.0 };
        out.push((lam * sign, p.or(v)));
    }
    // Combine the 2 full-set contributions before adding the final N string.
    let bracket_p = if p.count() % 2 == 1 { -1.0 } else { 1.0 };
    let bracket_q = if q.count() % 2 == 1 { -1.0 } else { 1.0 };
    let bracket = bracket_p + lam * bracket_q;
    if bracket != 0.0 {
        out.push((bracket, p.or(q)));
    }
    out
}
