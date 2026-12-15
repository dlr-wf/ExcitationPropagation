use crate::operator::GOperator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
#[inline]
/// Return the real phase prefactor for multiplying 2 disjoint G operators.
/// `alpha` and `beta` are the first and second operators' relative signs, each +1 or -1.
/// `q_len` and `b_len` count their respective upper indices, whose crossings also affect the phase.
pub(crate) fn g_pair_phase(alpha: i8, beta: i8, q_len: usize, b_len: usize) -> f64 {
    let e = crate::basis::signs::heaviside(-(alpha as i32))
        + crate::basis::signs::heaviside(-(beta as i32))
        - crate::basis::signs::heaviside(-((alpha * beta) as i32));
    // The exponent is even because each G sign is +1 or -1, so this phase is real.
    debug_assert!(e % 2 == 0, "G·G phase exponent must be even, got {e}");
    let i_pow = if (e / 2).rem_euclid(2) == 1 {
        -1.0
    } else {
        1.0
    };
    let qs = if (q_len * b_len) % 2 == 1 { -1.0 } else { 1.0 };
    i_pow * qs
}

/// Expand the operator string `a` followed by `b` into 2 individual G operators.
/// Each returned pair contains a real prefactor and its G operator, including index-reordering signs.
/// Requires disjoint indices across both operators and relative signs +1 or -1.
pub(crate) fn g_times_g<const W: usize>(
    a: GOperator<SpinOrbitalBitString<W>>,
    b: GOperator<SpinOrbitalBitString<W>>,
) -> [(f64, GOperator<SpinOrbitalBitString<W>>); 2] {
    let GOperator {
        sign: alpha,
        lower: p,
        upper: q,
    } = a;
    let GOperator {
        sign: beta,
        lower: x,
        upper: y,
    } = b;
    let gamma = alpha * beta;
    let phase = g_pair_phase(alpha, beta, q.count() as usize, y.count() as usize);
    let r1 = p.cross_inv(x) + q.cross_inv(y);
    let s1 = if r1 % 2 == 1 { -1.0 } else { 1.0 };
    let r2 = p.cross_inv(y) + q.cross_inv(x);
    let s2 = if r2 % 2 == 1 { -1.0 } else { 1.0 };
    [
        (
            phase * s1,
            // G(gamma)_{(p ∪ x)}^{(q ∪ y)}
            GOperator {
                sign: gamma,
                lower: p.or(x),
                upper: q.or(y),
            },
        ),
        (
            phase * (beta as f64) * s2,
            // G(gamma)_{(p ∪ y)}^{(q ∪ x)}
            GOperator {
                sign: gamma,
                lower: p.or(y),
                upper: q.or(x),
            },
        ),
    ]
}

/// Orient `lower` and `upper` so `lower` contains their smallest spin-orbital index.
/// Return whether swapping the index sets changes the coefficient sign for relative sign `sign`.
/// Leave both index sets unchanged and return false when both are empty.
pub(crate) fn canon_orient_indices<const W: usize>(
    sign: i8,
    lower: &mut SpinOrbitalBitString<W>,
    upper: &mut SpinOrbitalBitString<W>,
) -> bool {
    if lower.is_empty() && upper.is_empty() {
        return false;
    }
    let swap = lower.is_empty() || upper.min() < lower.min();
    if swap {
        std::mem::swap(lower, upper);
    }
    swap && sign == -1
}

/// Orient the G index sets and return the required coefficient sign.
/// Set the sign to +1 when both index sets are empty, so an absent G operator has one form.
#[inline]
pub(crate) fn orient_g<const W: usize>(
    op: GOperator<SpinOrbitalBitString<W>>,
) -> (f64, GOperator<SpinOrbitalBitString<W>>) {
    let GOperator {
        mut sign,
        mut lower,
        mut upper,
    } = op;
    let flip = canon_orient_indices(sign, &mut lower, &mut upper);
    if lower.is_empty() && upper.is_empty() {
        sign = 1;
    }
    let prefactor = if flip { -1.0 } else { 1.0 };
    // G(sign)_{lower}^{upper}
    (prefactor, GOperator { sign, lower, upper })
}
