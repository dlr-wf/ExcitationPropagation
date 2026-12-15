//! Expand operator strings into the GZ basis.

use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use smallvec::SmallVec;

/// Expand the C operator with relative sign `lambda`, lower indices `p`, and upper indices `q` into Z strings.
/// Use `C(λ)_p^q = N^q N̄^p + λ N^p N̄^q` and return `(prefactor, indices)` for each Z string.
/// Requires disjoint `p` and `q` and `lambda` equal to +1 or -1.
/// Empty index sets give the identity with prefactor 2.0 for +1 and no contributions for -1.
pub(crate) fn expand_c_to_z<const W: usize>(
    lambda: i8,
    p: SpinOrbitalBitString<W>,
    q: SpinOrbitalBitString<W>,
) -> SmallVec<[(f64, SpinOrbitalBitString<W>); 8]> {
    // The 2 occupation patterns require the lower and upper indices to be disjoint.
    debug_assert!(!p.overlaps(q));
    let indices = p.or(q);
    let n = indices.count();
    // The 2 occupation patterns cancel subsets with the wrong parity.
    let pre = (2.0f64).powi(1 - n as i32);
    let mut out: SmallVec<[(f64, SpinOrbitalBitString<W>); 8]> = SmallVec::new();
    for w in indices.subsets() {
        let w_even = w.count() % 2 == 0;
        if w_even != (lambda == 1) {
            continue;
        }
        let sign = if w.and(q).count() % 2 == 1 { -1.0 } else { 1.0 };
        out.push((pre * sign, w));
    }
    out
}
