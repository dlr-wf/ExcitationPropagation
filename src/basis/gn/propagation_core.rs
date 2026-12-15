//! Propagation branches for one GN operator string and one excitation.

use crate::basis::signs::heaviside;
use crate::operator::{GOperator, NString};

use crate::basis::g::g_times_g;
use crate::basis::g::orient_g;
use crate::basis::gn::algebra::expand_c;
use crate::basis::gn::algebra::expand_nbar;
use crate::basis::gn::string::GnString;
use crate::basis::signs::{
    double_angle_imaginary_exp, eta_prefactor_bits, parity_of_reorderings,
    single_angle_imaginary_exp,
};
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::trig::{EvolutionMode, RightExponentialSign, TrigKind};
use num_complex::Complex;

/// Apply the G orientation sign, then pass a nonzero propagation branch to `sink`.
/// Set the G sign to +1 when the string has only N operators so equal strings hash identically.
#[inline]
fn pass_branch<const W: usize>(
    sink: &mut impl FnMut(TrigKind, Complex<f64>, GnString<W>),
    kind: TrigKind,
    mut coeff: Complex<f64>,
    g: GOperator<SpinOrbitalBitString<W>>,
    n: NString<W>,
) {
    // Truncate exact cancellations before constructing the output operator string.
    if coeff == Complex::new(0.0, 0.0) {
        return;
    }
    // Apply the G orientation sign and normalize the absent G operator.
    let (
        orientation,
        GOperator {
            sign: g_sign,
            lower: g_lower,
            upper: g_upper,
        },
    ) = orient_g(g);
    if orientation < 0.0 {
        coeff = -coeff;
    }
    // Check the operator-string invariants before passing the branch to the caller.
    let op = GnString {
        g_lower,
        g_upper,
        n,
        g_sign,
    };
    op.debug_check();
    sink(kind, coeff, op);
}

/// Generate the branches from propagating `term` through the validated excitation `excitation`.
/// Pass each nonzero propagation branch to `sink` with its trig_function kind, prefactor,
/// and complete operator string, without evaluating an angle.
/// Use `evolution_mode` to select the sign of the right exponential in the branch formulas.
/// Skip strings without overlap in unitary propagation and strings annihilated from both sides in either mode.
/// The caller keeps the original input contribution separately and evaluates the trig_functions.
pub(crate) fn propagate_operator_string_gn<const W: usize>(
    term: &GnString<W>,
    excitation: GOperator<SpinOrbitalBitString<W>>,
    evolution_mode: EvolutionMode,
    sink: &mut impl FnMut(TrigKind, Complex<f64>, GnString<W>),
) {
    // Read the excitation's sign and spin-orbital indices.
    let GOperator {
        sign: generator_sign,
        lower: exc_a,
        upper: exc_b,
    } = excitation;

    // Resolve excitation overlap with N indices before handling G indices.
    let n = term.n.0;
    let n_hit_a = n.overlaps(exc_a);
    let n_hit_b = n.overlaps(exc_b);
    if n_hit_a && n_hit_b {
        // Occupied N indices on both sides block both excitation directions.
        return;
    }
    // Write the excitation G(σ)_{exc_a}^{exc_b} as σ G(σ)_{a}^{b} with a = exc_b and b = exc_a
    // when N overlaps exc_b, so that N overlaps only a.
    let flip = n_hit_b;
    let (a, b) = if flip { (exc_b, exc_a) } else { (exc_a, exc_b) };
    let sigma = generator_sign as i32; // The swapped direction is accounted for by sin_sign.
    // Only the sine trig_functions are odd in the angle, so only sine branches get the prefactor σ.
    let sin_sign = if flip { generator_sign as f64 } else { 1.0 };
    let n_overlaps = n_hit_a || n_hit_b; // The shared N indices now belong to a.

    // Resolve the input G operator's overlap and orient its indices against the excitation.
    let has_g = term.has_g();
    let mut prefactor = Complex::new(1.0, 0.0);
    let mut g_overlaps = false;
    let (mut p_idc, mut q_idc) = (term.g_lower, term.g_upper);
    if has_g {
        let lo_x_lo = term.g_lower.overlaps(a);
        let lo_x_hi = term.g_lower.overlaps(b);
        let hi_x_lo = term.g_upper.overlaps(a);
        let hi_x_hi = term.g_upper.overlaps(b);
        // Following overlap patterns make every propagation branch zero.
        if (lo_x_lo && lo_x_hi)
            || (lo_x_lo && hi_x_lo)
            || (hi_x_lo && hi_x_hi)
            || (lo_x_hi && hi_x_hi)
        {
            return;
        }
        let parallel = lo_x_lo || hi_x_hi;
        g_overlaps = lo_x_lo || lo_x_hi || hi_x_lo || hi_x_hi;
        // For parallel overlaps we swap lower and upper indices, using G(α)_{q}^{p} = α G(α)_{p}^{q}.
        if parallel {
            prefactor *= term.g_sign as f64;
            core::mem::swap(&mut p_idc, &mut q_idc);
        }
    }
    // Skip strings without overlap when the right exponential has a minus sign.
    let right_sign = evolution_mode.right_exponential_sign() as i32; // ε
    if !g_overlaps && !n_overlaps && right_sign == RightExponentialSign::Minus as i32 {
        return;
    }

    // Keep a non-overlapping G operator separate from the indices used by the branch formulas.
    let spectator_g = if g_overlaps { None } else { term.g_operator() };
    if !g_overlaps {
        p_idc = SpinOrbitalBitString::empty();
        q_idc = SpinOrbitalBitString::empty();
    }
    let alpha = if g_overlaps { term.g_sign as i32 } else { 1 };
    let sum_h_alpha = if g_overlaps { heaviside(-alpha) } else { 0 };

    // Use the overlapping N indices as the C upper indices s with r = ∅ in the branch formulas.
    // When N overlaps, the branches use only the N^{upper} N̄^{lower} part of each formula's
    // C(λ)_{lower}^{upper} = N^{upper} N̄^{lower} + λ N^{lower} N̄^{upper}.
    let s_idc = if n_overlaps {
        n
    } else {
        SpinOrbitalBitString::empty()
    };
    let spectator_n = if n_overlaps {
        SpinOrbitalBitString::empty()
    } else {
        n
    };

    // Choose double-angle branches for full G overlap or no G overlap.
    // Case 1: a ⊆ q and b ⊆ p
    let case1 = g_overlaps && a.subset_of(q_idc) && b.subset_of(p_idc);
    // Case 2: No G operator overlaps, including strings without any overlap.
    let case2 = !g_overlaps;

    if case1 || case2 {
        // Calculate the double-angle prefactors using the excitation and input signs.
        let eta_xy = eta_prefactor_bits(a, b, p_idc, q_idc); // η_{a,p}^{b,q}. Is always -1 in case 1 for particle-number preserving excitations 
        let (pre_sin2, pre_cos2) =
            double_angle_imaginary_exp(sigma, sum_h_alpha, alpha, eta_xy, right_sign);

        if case1 {
            // Case 1: a ⊆ q and b ⊆ p
            // G and N indices are disjoint in a GN string, so N cannot overlap a ⊆ q or b ⊆ p.
            debug_assert!(!n_overlaps);
            let q_wo_a = q_idc.andnot(a); // q \ a
            let p_wo_b = p_idc.andnot(b); // p \ b
            let both_empty = q_wo_a.is_empty() && p_wo_b.is_empty();

            // Reorder the input G indices into the cosine GG branch.
            // π( Γ_p^q, Γ_b^a Γ_{p \ b}^{q \ a} )
            let cos_reordering_sign = parity_of_reorderings([q_idc, p_idc], [a, b, q_wo_a, p_wo_b]);
            let mut c2_coeff = pre_cos2 * prefactor * cos_reordering_sign as f64;

            // Cancel the shared indices for the sine G branch.
            // π( Γ_a^b Γ_p^q, Γ_{p \ b}^{q \ a} )
            let sin_reordering_sign = parity_of_reorderings([b, a, q_idc, p_idc], [q_wo_a, p_wo_b]);
            let mut s2_coeff = pre_sin2 * prefactor * sin_reordering_sign as f64 * sin_sign;

            let c2g1_sign = (-right_sign * sigma * eta_xy) as i8; // -εσ η_{a,p}^{b,q}
            let c2g2_sign = (right_sign * sigma * alpha) as i8; // εσα

            if !both_empty {
                // q \ a != ∅ or p \ b != ∅:  G(εσα)_{p \ b}^{q \ a} is a G operator without empty index sets
                // cos(2θ)-1 term, first G operator: G(-εσ η_{a,p}^{b,q})_{b}^{a}
                let (g1_orientation, g1) = orient_g(GOperator {
                    sign: c2g1_sign,
                    lower: b,
                    upper: a,
                });
                // cos(2θ)-1 term, second G operator: G(εσα)_{p \ b}^{q \ a}
                let (g2_orientation, g2) = orient_g(GOperator {
                    sign: c2g2_sign,
                    lower: p_wo_b,
                    upper: q_wo_a,
                });
                // Both G operators are expected to have as many lower as upper indices.
                debug_assert_eq!(g1.lower.count(), g1.upper.count());
                debug_assert_eq!(g2.lower.count(), g2.upper.count());
                let c2_oriented_coeff = c2_coeff * g1_orientation * g2_orientation;
                // Multiply G(-εσ η_{a,p}^{b,q})_{b}^{a} and G(εσα)_{p \ b}^{q \ a} into single G operators.
                for (product_prefactor, g_product) in g_times_g(g1, g2) {
                    // N^{spectator_n}
                    pass_branch(
                        sink,
                        TrigKind::C2,
                        c2_oriented_coeff * product_prefactor,
                        g_product,
                        NString(spectator_n),
                    );
                }
                // Expand the sin(2θ) term's C operator C(-ε η_{a,p}^{b,q})_{a}^{b} into N strings N^{n_indices}.
                for (expansion_prefactor, n_indices) in expand_c((-right_sign * eta_xy) as i8, a, b)
                {
                    pass_branch(
                        sink,
                        TrigKind::S2,
                        s2_coeff * expansion_prefactor,
                        // sin(2θ) term, G operator: G(εσα)_{p \ b}^{q \ a}
                        GOperator {
                            sign: c2g2_sign,
                            lower: p_wo_b,
                            upper: q_wo_a,
                        },
                        // N^{n_indices ∪ spectator_n}
                        NString(n_indices.or(spectator_n)),
                    );
                }
            } else {
                // q \ a = ∅ and p \ b = ∅:  G(sign)_{p \ b}^{q \ a} is a G operator with empty index sets and is 2 (0) for sign +1 (-1)
                let empty_g_value = if c2g2_sign == 1 { 2.0 } else { 0.0 };
                c2_coeff *= empty_g_value;
                s2_coeff *= empty_g_value;
                pass_branch(
                    sink,
                    TrigKind::C2,
                    c2_coeff,
                    // cos(2θ)-1 term, first G operator: G(-εσ η_{a,p}^{b,q})_{b}^{a}
                    GOperator {
                        sign: c2g1_sign,
                        lower: b,
                        upper: a,
                    },
                    // N^{spectator_n}
                    NString(spectator_n),
                );
                // Expand the sin(2θ) term's C operator C(-ε η_{a,p}^{b,q})_{a}^{b} into N strings N^{n_indices}.
                for (expansion_prefactor, n_indices) in expand_c((-right_sign * eta_xy) as i8, a, b)
                {
                    pass_branch(
                        sink,
                        TrigKind::S2,
                        s2_coeff * expansion_prefactor,
                        // G(1)_{∅}^{∅}
                        GOperator {
                            sign: 1,
                            lower: SpinOrbitalBitString::empty(),
                            upper: SpinOrbitalBitString::empty(),
                        },
                        // N^{n_indices ∪ spectator_n}
                        NString(n_indices.or(spectator_n)),
                    );
                }
            }
        } else {
            // Case 2: No G operator overlaps with the excitation generator.
            // Keep N indices outside the generator and apply the empty C prefactor when N has no overlap.
            let c_prefactor = if n_overlaps { 1.0 } else { 2.0 };
            let c_hi = s_idc.andnot(a); // s\a (c_lo = r\b ≡ ∅)
            let n_out = c_hi.or(spectator_n); // (s \ a) ∪ spectator_n
            // No overlapping G indices are reordered in the cosine branch.
            let cos_reordering_sign = 1;
            let c2_coeff =
                pre_cos2 * prefactor * c_prefactor * (sigma * cos_reordering_sign) as f64;

            // The sine G branch keeps the generator index order.
            let sin_reordering_sign = 1;
            let s2_coeff =
                pre_sin2 * prefactor * c_prefactor * sin_reordering_sign as f64 * sin_sign;
            // Expand the cos(2θ)-1 term's first C operator C(ε)_{a}^{b} into N strings N^{n_indices}.
            for (expansion_prefactor, n_indices) in expand_c(right_sign as i8, a, b) {
                match spectator_g {
                    None => pass_branch(
                        sink,
                        TrigKind::C2,
                        c2_coeff * expansion_prefactor,
                        // G(1)_{∅}^{∅}
                        GOperator {
                            sign: 1,
                            lower: SpinOrbitalBitString::empty(),
                            upper: SpinOrbitalBitString::empty(),
                        },
                        // N^{n_indices ∪ (s \ a) ∪ spectator_n}
                        NString(n_indices.or(n_out)),
                    ),
                    Some(g_spectator) => pass_branch(
                        sink,
                        TrigKind::C2,
                        c2_coeff * expansion_prefactor,
                        g_spectator,
                        // N^{n_indices ∪ (s \ a) ∪ spectator_n}
                        NString(n_indices.or(n_out)),
                    ),
                }
            }
            let s2_g_sign = (right_sign * sigma) as i8; // εσ
            match spectator_g {
                None => pass_branch(
                    sink,
                    TrigKind::S2,
                    s2_coeff,
                    // sin(2θ) term, G operator: G(εσ)_{a}^{b}
                    GOperator {
                        sign: s2_g_sign,
                        lower: a,
                        upper: b,
                    },
                    // N^{(s \ a) ∪ spectator_n}
                    NString(n_out),
                ),
                Some(g_spectator) => {
                    // sin(2θ) term, G operator: G(εσ)_{a}^{b}
                    let (g1_orientation, sine_g1) = orient_g(GOperator {
                        sign: s2_g_sign,
                        lower: a,
                        upper: b,
                    });
                    let (g2_orientation, sine_g2) = orient_g(g_spectator);
                    // Both G operators are expected to have as many lower as upper indices.
                    debug_assert_eq!(sine_g1.lower.count(), sine_g1.upper.count());
                    debug_assert_eq!(sine_g2.lower.count(), sine_g2.upper.count());
                    let s2_oriented_coeff = s2_coeff * g1_orientation * g2_orientation;
                    // Multiply G(εσ)_{a}^{b} and the non-overlapping input G operator into single G operators.
                    for (product_prefactor, g_product) in g_times_g(sine_g1, sine_g2) {
                        // N^{(s \ a) ∪ spectator_n}
                        pass_branch(
                            sink,
                            TrigKind::S2,
                            s2_oriented_coeff * product_prefactor,
                            g_product,
                            NString(n_out),
                        );
                    }
                }
            }
        }
    } else {
        // Case 3: Everything that case 1 and 2 do not cover
        let (pre_cos, pre_sin) = single_angle_imaginary_exp(sigma, sum_h_alpha, alpha, right_sign);
        let nbar_c1_g = b.andnot(p_idc); // b \ p
        let n_c1_g = a.andnot(q_idc); // a \ q
        let n_c1_marg = s_idc.andnot(a); // s \ a, empty unless N overlaps
        // The cosine branch keeps the single overlapping G operator's index order.
        // π( Γ_p^q, Γ_p^q ) = 1
        let cos_reordering_sign = parity_of_reorderings([q_idc, p_idc], [q_idc, p_idc]);
        let c1_coeff = pre_cos * prefactor * cos_reordering_sign as f64;
        if n_overlaps {
            // Use the N^{(a \ q) ∪ (s \ a)} N̄^{b \ p} part of the cos(θ)-1 term's C operator
            // C(β)_{b \ p}^{(a \ q) ∪ (s \ a)} and expand N̄^{b \ p} into N strings N^{n_indices}.
            for (expansion_prefactor, n_indices) in expand_nbar(nbar_c1_g) {
                pass_branch(
                    sink,
                    TrigKind::C1,
                    c1_coeff * expansion_prefactor,
                    // cos(θ)-1 term, G operator: G(α)_{p}^{q}
                    GOperator {
                        sign: alpha as i8,
                        lower: p_idc,
                        upper: q_idc,
                    },
                    // N^{a \ q}
                    NString(n_c1_g)
                        // N^{s \ a}
                        .multiply(NString(n_c1_marg))
                        // N^{spectator_n}
                        .multiply(NString(spectator_n))
                        // N^{n_indices}
                        .multiply(NString(n_indices)),
                );
            }
        } else {
            // Expand the cos(θ)-1 term's C operator C(1)_{b \ p}^{a \ q} into N strings N^{n_indices}.
            for (expansion_prefactor, n_indices) in expand_c(1, nbar_c1_g, n_c1_g) {
                pass_branch(
                    sink,
                    TrigKind::C1,
                    c1_coeff * expansion_prefactor,
                    // cos(θ)-1 term, G operator: G(α)_{p}^{q}
                    GOperator {
                        sign: alpha as i8,
                        lower: p_idc,
                        upper: q_idc,
                    },
                    // N^{spectator_n}
                    NString(spectator_n).multiply(
                        // N^{n_indices}
                        NString(n_indices),
                    ),
                );
            }
        }
        let eta_pq = eta_prefactor_bits(a, b, p_idc, q_idc); // η_{a,p}^{b,q}
        let b_wo_p = b.andnot(p_idc);
        let a_wo_q = a.andnot(q_idc);
        let q_wo_a = q_idc.andnot(a);
        let p_wo_b = p_idc.andnot(b);
        let new_upper = b_wo_p.or(q_wo_a); // (b \ p) ∪ (q \ a)
        let new_lower = a_wo_q.or(p_wo_b); // (a \ q) ∪ (p \ b)

        // Count the fermionic sign of the single-angle sine branch.
        // π( Γ_a^b Γ_p^q, Γ_{(a \ q) ∪ (p \ b)}^{(b \ p) ∪ (q \ a)} )
        let sin_reordering_sign =
            parity_of_reorderings([b, a, q_idc, p_idc], [new_upper, new_lower]) as f64;

        // Combine the sine prefactor and the reordered G indices for the output branches.
        let s1_coeff = pre_sin * sin_reordering_sign * prefactor * sin_sign;
        let sin_g_sign = (right_sign * sigma * alpha) as i8; // εσα
        let nbar_s1_g = a.and(q_idc); // a ∩ q
        let n_s1_g = b.and(p_idc); // b ∩ p
        let n_s1_marg = s_idc.andnot(a); // s \ a, empty unless N overlaps
        if n_overlaps {
            // Use the N^{(b ∩ p) ∪ (s \ a)} N̄^{a ∩ q} part of the sin(θ) term's C operator
            // C(-εβ η_{a,p}^{b,q})_{a ∩ q}^{(b ∩ p) ∪ (s \ a)} and expand N̄^{a ∩ q} into N strings N^{n_indices}.
            for (expansion_prefactor, n_indices) in expand_nbar(nbar_s1_g) {
                pass_branch(
                    sink,
                    TrigKind::S1,
                    s1_coeff * expansion_prefactor,
                    // sin(θ) term, G operator: G(εσα)_{(a \ q) ∪ (p \ b)}^{(b \ p) ∪ (q \ a)}
                    GOperator {
                        sign: sin_g_sign,
                        lower: new_lower,
                        upper: new_upper,
                    },
                    // N^{b ∩ p}
                    NString(n_s1_g)
                        // N^{s \ a}
                        .multiply(NString(n_s1_marg))
                        // N^{spectator_n}
                        .multiply(NString(spectator_n))
                        // N^{n_indices}
                        .multiply(NString(n_indices)),
                );
            }
        } else {
            // Expand the sin(θ) term's C operator C(-ε η_{a,p}^{b,q})_{a ∩ q}^{b ∩ p} into N strings N^{n_indices}.
            for (expansion_prefactor, n_indices) in
                expand_c((-right_sign * eta_pq) as i8, nbar_s1_g, n_s1_g)
            {
                pass_branch(
                    sink,
                    TrigKind::S1,
                    s1_coeff * expansion_prefactor,
                    // sin(θ) term, G operator: G(εσα)_{(a \ q) ∪ (p \ b)}^{(b \ p) ∪ (q \ a)}
                    GOperator {
                        sign: sin_g_sign,
                        lower: new_lower,
                        upper: new_upper,
                    },
                    // N^{spectator_n}
                    NString(spectator_n).multiply(
                        // N^{n_indices}
                        NString(n_indices),
                    ),
                );
            }
        }
    }
}
