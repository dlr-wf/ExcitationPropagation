//! Direct propagation of reduced quinary operator strings.

use crate::basis::g::g_times_g;
use crate::basis::quinary::string::QuinaryString;
use crate::basis::signs::{
    double_angle_imaginary_exp, eta_prefactor_bits, heaviside, parity_of_reorderings,
    single_angle_imaginary_exp,
};
use crate::operator::{COperator, GOperator};
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::trig::{EvolutionMode, RightExponentialSign, TrigKind};
use num_complex::Complex;

/// Orient `op` and apply its orientation sign to the branch prefactor `coeff`.
/// For an empty G operator, multiply `coeff` by 2 for sign +1 or 0 for sign -1 and return `None` instead.
fn normalize_g<const W: usize>(
    mut op: GOperator<SpinOrbitalBitString<W>>,
    coeff: &mut Complex<f64>,
) -> Option<GOperator<SpinOrbitalBitString<W>>> {
    // Include an empty operator in the coefficient instead of saving it in the string.
    if op.lower.is_empty() && op.upper.is_empty() {
        *coeff *= if op.sign == 1 { 2.0 } else { 0.0 };
        return None;
    }

    // Apply the coefficient sign required by G-operator orientation.
    if crate::basis::g::canon_orient_indices(op.sign, &mut op.lower, &mut op.upper) {
        *coeff *= -1.0;
    }
    Some(op)
}

/// Orient `op` and apply its orientation sign to the branch prefactor `coeff`.
/// For an empty C operator, multiply `coeff` by 2 for sign +1 or 0 for sign -1 and return `None` instead.
fn normalize_c<const W: usize>(
    mut op: COperator<SpinOrbitalBitString<W>>,
    coeff: &mut Complex<f64>,
) -> Option<COperator<SpinOrbitalBitString<W>>> {
    // Include an empty operator in the coefficient instead of saving it in the string.
    if op.lower.is_empty() && op.upper.is_empty() {
        *coeff *= if op.sign == 1 { 2.0 } else { 0.0 };
        return None;
    }

    // Apply the coefficient sign required by C-operator orientation.
    if crate::basis::g::canon_orient_indices(op.sign, &mut op.lower, &mut op.upper) {
        *coeff *= -1.0;
    }
    Some(op)
}

/// Expand the operator string of disjoint C operators `a` and `b` into 2 C operators with their prefactors.
fn c_pair<const W: usize>(
    a: COperator<SpinOrbitalBitString<W>>,
    b: COperator<SpinOrbitalBitString<W>>,
) -> [(f64, COperator<SpinOrbitalBitString<W>>); 2] {
    // Leave out index-crossing signs because C operators commute.
    let sign = a.sign * b.sign;
    [
        (
            1.0,
            // C(sign)_{(a.lower ∪ b.lower)}^{(a.upper ∪ b.upper)}
            COperator {
                sign,
                lower: a.lower.or(b.lower),
                upper: a.upper.or(b.upper),
            },
        ),
        (
            b.sign as f64,
            // C(sign)_{(a.lower ∪ b.upper)}^{(a.upper ∪ b.lower)}
            COperator {
                sign,
                lower: a.lower.or(b.upper),
                upper: a.upper.or(b.lower),
            },
        ),
    ]
}

/// Normalize the optional operators `g` and `c`, applying their scalar values and signs to `coeff`.
/// Pass a nonzero prefactor with trig_function `kind` and the resulting quinary string to `sink`.
fn pass_branch<const W: usize>(
    kind: TrigKind,
    mut coeff: Complex<f64>,
    g: Option<GOperator<SpinOrbitalBitString<W>>>,
    c: Option<COperator<SpinOrbitalBitString<W>>>,
    sink: &mut impl FnMut(TrigKind, Complex<f64>, QuinaryString<W>),
) {
    // Include empty operators in the prefactor and save at most 1 G and 1 C operator.
    let mut ops = QuinaryString::<W>::default();
    if let Some(g) = g.and_then(|op| normalize_g(op, &mut coeff)) {
        ops.g_lower = g.lower;
        ops.g_upper = g.upper;
        ops.g_sign = g.sign;
    }
    if let Some(c) = c.and_then(|op| normalize_c(op, &mut coeff)) {
        ops.c_lower = c.lower;
        ops.c_upper = c.upper;
        ops.c_sign = c.sign;
    }
    // Pass nonzero branches to the caller after normalizing both operators.
    if coeff.norm_sqr() != 0.0 {
        sink(kind, coeff, ops);
    }
}

/// Generate the branches from propagating `obs` through the validated excitation `exc`.
/// Pass each nonzero propagation branch to `sink` with its trig_function kind, prefactor,
/// and complete quinary operator string, without evaluating an angle.
/// Use `evolution_mode` to select the sign of the right exponential in the branch formulas.
/// Skip strings without overlap in unitary propagation and strings annihilated from both sides in either mode.
/// The caller keeps the original input contribution separately and evaluates the trig_functions.
pub(crate) fn propagate_operator_string_quinary<const W: usize>(
    obs: QuinaryString<W>,
    exc: &GOperator<SpinOrbitalBitString<W>>,
    evolution_mode: EvolutionMode,
    sink: &mut impl FnMut(TrigKind, Complex<f64>, QuinaryString<W>),
) {
    // Read the excitation indices and sign.
    let exc_lower = exc.lower;
    let exc_upper = exc.upper;
    let generator_sign = exc.sign as i32;
    let mut prefactor = Complex::new(1.0, 0.0);

    // Resolve the input G operator's overlap and orient its indices against the excitation.
    let (mut p_idc, mut q_idc) = (obs.g_lower, obs.g_upper);
    let lo_x_lo = p_idc.overlaps(exc_lower);
    let lo_x_hi = p_idc.overlaps(exc_upper);
    let hi_x_lo = q_idc.overlaps(exc_lower);
    let hi_x_hi = q_idc.overlaps(exc_upper);
    // Following overlap patterns make every propagation branch zero.
    if (lo_x_lo && lo_x_hi) || (lo_x_lo && hi_x_lo) || (hi_x_lo && hi_x_hi) || (lo_x_hi && hi_x_hi)
    {
        return;
    }
    let g_overlaps = lo_x_lo || lo_x_hi || hi_x_lo || hi_x_hi;
    // For parallel overlaps we swap lower and upper indices, using G(α)_{q}^{p} = α G(α)_{p}^{q}.
    if lo_x_lo || hi_x_hi {
        prefactor *= obs.g_sign as f64;
        core::mem::swap(&mut p_idc, &mut q_idc);
    }

    // Keep a non-overlapping G operator separate from the indices used by the branch formulas.
    let spectator_g = if g_overlaps { None } else { obs.g_operator() };
    let alpha = if g_overlaps { obs.g_sign as i32 } else { 1 };
    let sum_h_alpha = if g_overlaps { heaviside(-alpha) } else { 0 };
    if !g_overlaps {
        p_idc = SpinOrbitalBitString::empty();
        q_idc = SpinOrbitalBitString::empty();
    }

    // Resolve the input C operator's overlap and orient its indices against the excitation.
    let (mut r_idc, mut s_idc) = (obs.c_lower, obs.c_upper);
    let lo_x_lo = r_idc.overlaps(exc_lower);
    let lo_x_hi = r_idc.overlaps(exc_upper);
    let hi_x_lo = s_idc.overlaps(exc_lower);
    let hi_x_hi = s_idc.overlaps(exc_upper);
    // Following overlap patterns make every propagation branch zero.
    if (lo_x_lo && lo_x_hi) || (lo_x_lo && hi_x_lo) || (hi_x_lo && hi_x_hi) || (lo_x_hi && hi_x_hi)
    {
        return;
    }
    let c_overlaps = lo_x_lo || lo_x_hi || hi_x_lo || hi_x_hi;
    // For parallel overlaps we swap lower and upper indices, using C(β)_{s}^{r} = β C(β)_{r}^{s}.
    if lo_x_lo || hi_x_hi {
        prefactor *= obs.c_sign as f64;
        core::mem::swap(&mut r_idc, &mut s_idc);
    }

    // Keep a non-overlapping C operator separate and summarize the overlapping C sign.
    let spectator_c = if c_overlaps { None } else { obs.c_operator() };
    let beta = if c_overlaps { obs.c_sign as i32 } else { 1 }; // For case 3: If no C operator overlaps with the excitation generator, β=1.

    let overlapping_c = if c_overlaps {
        // C(obs.c_sign)_{r_idc}^{s_idc}
        Some(COperator {
            sign: obs.c_sign,
            lower: r_idc,
            upper: s_idc,
        })
    } else {
        r_idc = SpinOrbitalBitString::empty();
        s_idc = SpinOrbitalBitString::empty();
        None
    };

    // Skip strings without overlap when the right exponential has a minus sign.
    let right_sign = evolution_mode.right_exponential_sign() as i32; // ε
    if !g_overlaps && !c_overlaps && right_sign == RightExponentialSign::Minus as i32 {
        return;
    }

    // Choose the double-angle cases from the G overlap, or the single-angle case otherwise.
    // Case 1: a ⊆ q and b ⊆ p where a (b) are the lower (upper) indices of the excitation generator
    let case1 = g_overlaps && exc_lower.subset_of(q_idc) && exc_upper.subset_of(p_idc);
    // Case 2: No G operator overlaps, including strings without any overlap.
    let case2 = !g_overlaps;

    if case1 || case2 {
        // Calculate the signs and half prefactors for the double-angle branches.
        let eta_xy = eta_prefactor_bits(exc_lower, exc_upper, p_idc, q_idc); // η_{a,p}^{b,q}. Is always -1 in case 1 for particle-number preserving excitations 
        let (pre_sin2, pre_cos2) =
            double_angle_imaginary_exp(generator_sign, sum_h_alpha, alpha, eta_xy, right_sign);

        if case1 {
            // Case 1: a ⊆ q and b ⊆ p where a (b) are the lower (upper) indices of the excitation generator
            let q_wo_a = q_idc.andnot(exc_lower); // q \ a
            let p_wo_b = p_idc.andnot(exc_upper); // p \ b
            // Reorder the input G strings into the cosine GG branch.
            // π( Γ_p^q, Γ_b^a Γ_{p \ b}^{q \ a} )
            let cos_sign = parity_of_reorderings(
                [q_idc, p_idc],
                [exc_lower, exc_upper].into_iter().chain([q_wo_a, p_wo_b]),
            );
            let mut c2_coeff = pre_cos2 * prefactor * cos_sign as f64;

            // Cancel the generator indices and order the remaining sine G indices.
            // π( Γ_a^b Γ_p^q, Γ_{p \ b}^{q \ a} )
            let sin_sign = parity_of_reorderings(
                [exc_upper, exc_lower].into_iter().chain([q_idc, p_idc]),
                [q_wo_a, p_wo_b],
            );
            let mut s2_coeff = pre_sin2 * prefactor * sin_sign as f64;

            let c2g1_sign = (-right_sign * generator_sign * eta_xy) as i8; // -εσ η_{a,p}^{b,q}
            let c2g2_sign = (right_sign * generator_sign * alpha) as i8; // εσα
            // cos(2θ)-1 term, first G operator: G(-εσ η_{a,p}^{b,q})_{b}^{a}
            let c2_g1_op = GOperator {
                sign: c2g1_sign,
                lower: exc_upper,
                upper: exc_lower,
            };
            // sin(2θ) term, C operator: C(-ε η_{a,p}^{b,q})_{a}^{b}
            let s2_c_op = COperator {
                sign: (-right_sign * eta_xy) as i8,
                lower: exc_lower,
                upper: exc_upper,
            };

            // Only a C operator can be non-overlapping when the G operator overlaps in this case.
            // Reduce the cosine C operator together with any non-overlapping input C operator.
            let no_overlap_c = match spectator_g {
                None => spectator_c,
                Some(_) => {
                    unreachable!("the G operator overlaps in this propagation case")
                }
            };
            // cos(2θ)-1 term, second G operator and sin(2θ) term, G operator: G(εσα)_{p \ b}^{q \ a}
            let g2_op = GOperator {
                sign: c2g2_sign,
                lower: p_wo_b,
                upper: q_wo_a,
            };
            let c2_g1 = normalize_g(c2_g1_op, &mut c2_coeff);
            let c2_g2 = normalize_g(g2_op, &mut c2_coeff);
            let c2_c = match overlapping_c {
                Some(c) => normalize_c(c, &mut c2_coeff),
                None => no_overlap_c,
            };
            // Expand the cosine GG contribution directly into reduced G operators.
            // Multiply G(-εσ η_{a,p}^{b,q})_{b}^{a} and G(εσα)_{p \ b}^{q \ a} when neither is empty.
            match (c2_g1, c2_g2) {
                (Some(g1), Some(g2)) => {
                    for (prefactor, g) in g_times_g(g1, g2) {
                        pass_branch(TrigKind::C2, c2_coeff * prefactor, Some(g), c2_c, sink);
                    }
                }
                (g1, g2) => pass_branch(TrigKind::C2, c2_coeff, g1.or(g2), c2_c, sink),
            }

            let s2_g = normalize_g(g2_op, &mut s2_coeff);
            let s2_c = normalize_c(s2_c_op, &mut s2_coeff);
            // Combine the sine C operator with any non-overlapping input C operator.
            // Multiply C(-ε η_{a,p}^{b,q})_{a}^{b} and the non-overlapping input C operator when neither is empty.
            match (s2_c, no_overlap_c) {
                (Some(c1), Some(c2)) => {
                    for (prefactor, c) in c_pair(c1, c2) {
                        pass_branch(TrigKind::S2, s2_coeff * prefactor, s2_g, Some(c), sink);
                    }
                }
                (c1, c2) => pass_branch(TrigKind::S2, s2_coeff, s2_g, c1.or(c2), sink),
            }
        } else {
            // Case 2: No G operator overlaps with the excitation generator.
            let c_lo = r_idc.andnot(exc_upper); // r \ b
            let c_hi = s_idc.andnot(exc_lower); // s \ a

            // The C-only cosine branch has no G indices to reorder.
            let cos_sign = 1;
            let mut c2_coeff = pre_cos2 * prefactor * (generator_sign * cos_sign) as f64;

            // The sine branch keeps the generator indices in their original order.
            let sin_sign = 1;
            let mut s2_coeff = pre_sin2 * prefactor * sin_sign as f64;

            // cos(2θ)-1 term, first C operator: C(ε)_{a}^{b}
            let c2_c_op = COperator {
                sign: right_sign as i8,
                lower: exc_lower,
                upper: exc_upper,
            };
            // sin(2θ) term, G operator: G(εσ)_{a}^{b}
            let s2_g_op = GOperator {
                sign: (right_sign * generator_sign) as i8,
                lower: exc_lower,
                upper: exc_upper,
            };

            // cos(2θ)-1 term, second C operator and sin(2θ) term, C operator: C(εβ)_{r \ b}^{s \ a}
            let c2_c2_op = COperator {
                sign: (right_sign * beta) as i8,
                lower: c_lo,
                upper: c_hi,
            };
            let c1 = normalize_c(c2_c_op, &mut c2_coeff);
            // Keep the non-overlapping C operator when the second C operator is empty.
            let c2 = normalize_c(c2_c2_op, &mut c2_coeff).or(spectator_c);
            // Expand the cosine CC contribution directly into reduced C operators.
            // Multiply C(ε)_{a}^{b} and C(εβ)_{r \ b}^{s \ a} when neither is empty.
            match (c1, c2) {
                (Some(c1), Some(c2)) => {
                    for (prefactor, c) in c_pair(c1, c2) {
                        pass_branch(
                            TrigKind::C2,
                            c2_coeff * prefactor,
                            spectator_g,
                            Some(c),
                            sink,
                        );
                    }
                }
                (c1, c2) => pass_branch(TrigKind::C2, c2_coeff, spectator_g, c1.or(c2), sink),
            }
            let s2_g = normalize_g(s2_g_op, &mut s2_coeff);
            let s2_c = normalize_c(c2_c2_op, &mut s2_coeff).or(spectator_c);
            // Combine the sine G operator with the non-overlapping input G operator.
            // Multiply G(εσ)_{a}^{b} and the non-overlapping input G operator when neither is empty.
            match (s2_g, spectator_g) {
                (Some(g1), Some(g2)) => {
                    for (prefactor, g) in g_times_g(g1, g2) {
                        pass_branch(TrigKind::S2, s2_coeff * prefactor, Some(g), s2_c, sink);
                    }
                }
                (g1, g2) => pass_branch(TrigKind::S2, s2_coeff, g1.or(g2), s2_c, sink),
            }
        }
    } else {
        // Case 3: Everything that case 1 and 2 do not cover
        let (pre_cos, pre_sin) =
            single_angle_imaginary_exp(generator_sign, sum_h_alpha, alpha, right_sign);

        // Keep the input G indices in their order for the cosine branch.
        let c_lower_c1 = exc_upper.andnot(p_idc).or(r_idc.andnot(exc_upper)); // (b\p) ∪ (r\b)
        let c_upper_c1 = exc_lower.andnot(q_idc).or(s_idc.andnot(exc_lower)); // (a\q) ∪ (s\a)

        let cos_g_sign = alpha as i8;
        let cos_c_sign = beta as i8;
        let mut c1_coeff = pre_cos * prefactor;

        // cos(θ)-1 term, G operator: G(α)_{p}^{q}
        let c1_g_op = GOperator {
            sign: cos_g_sign,
            lower: p_idc,
            upper: q_idc,
        };
        // cos(θ)-1 term, C operator: C(β)_{(b \ p) ∪ (r \ b)}^{(a \ q) ∪ (s \ a)}
        let c1_c_op = COperator {
            sign: cos_c_sign,
            lower: c_lower_c1,
            upper: c_upper_c1,
        };

        // Reduce the cosine C operator together with the non-overlapping input C operator.
        // Multiply C(β)_{(b \ p) ∪ (r \ b)}^{(a \ q) ∪ (s \ a)} and the non-overlapping input C operator when neither is empty.
        let no_overlap_c = spectator_c;
        let c1_g = normalize_g(c1_g_op, &mut c1_coeff);
        let c1_c = normalize_c(c1_c_op, &mut c1_coeff);
        match (c1_c, no_overlap_c) {
            (Some(c1), Some(c2)) => {
                for (prefactor, c) in c_pair(c1, c2) {
                    pass_branch(TrigKind::C1, c1_coeff * prefactor, c1_g, Some(c), sink);
                }
            }
            (c1, c2) => pass_branch(TrigKind::C1, c1_coeff, c1_g, c1.or(c2), sink),
        }
        let eta_pq = eta_prefactor_bits(exc_lower, exc_upper, p_idc, q_idc); // η_{a,p}^{b,q}

        // Construct the remaining G indices after cancelling against the generator.
        let new_upper = exc_upper.andnot(p_idc).or(q_idc.andnot(exc_lower)); // (b \ p) ∪ (q \ a)
        let new_lower = exc_lower.andnot(q_idc).or(p_idc.andnot(exc_upper)); // (a \ q) ∪ (p \ b)

        // Reorder and cancel the original generator and G strings into the sine branch.
        // π( Γ_a^b Γ_p^q, Γ_{(a \ q) ∪ (p \ b)}^{(b \ p) ∪ (q \ a)} )
        let sin_sign = parity_of_reorderings(
            [exc_upper, exc_lower].into_iter().chain([q_idc, p_idc]),
            [new_upper, new_lower],
        );

        // Build the single-angle sine branch with its G and C signs.
        let sin_g_sign = (right_sign * generator_sign * alpha) as i8; // εσα
        let sin_c_sign = (-right_sign * beta * eta_pq) as i8; // -εβ η_{a,p}^{b,q}
        let mut s1_coeff = pre_sin * prefactor * sin_sign as f64;

        let c_lower_s1 = exc_lower.and(q_idc).or(r_idc.andnot(exc_upper)); // (a∩q) ∪ (r\b)
        let c_upper_s1 = exc_upper.and(p_idc).or(s_idc.andnot(exc_lower)); // (b∩p) ∪ (s\a)

        // sin(θ) term, G operator: G(εσα)_{(a \ q) ∪ (p \ b)}^{(b \ p) ∪ (q \ a)}
        let s1_g_op = GOperator {
            sign: sin_g_sign,
            lower: new_lower,
            upper: new_upper,
        };

        // Reduce the sine C operator together with the non-overlapping input C operator.
        // sin(θ) term, C operator: C(-εβ η_{a,p}^{b,q})_{(a ∩ q) ∪ (r \ b)}^{(b ∩ p) ∪ (s \ a)}
        let s1_c_op = COperator {
            sign: sin_c_sign,
            lower: c_lower_s1,
            upper: c_upper_s1,
        };
        let s1_g = normalize_g(s1_g_op, &mut s1_coeff);
        let s1_c = normalize_c(s1_c_op, &mut s1_coeff);
        match (s1_c, no_overlap_c) {
            (Some(c1), Some(c2)) => {
                for (prefactor, c) in c_pair(c1, c2) {
                    pass_branch(TrigKind::S1, s1_coeff * prefactor, s1_g, Some(c), sink);
                }
            }
            (c1, c2) => pass_branch(TrigKind::S1, s1_coeff, s1_g, c1.or(c2), sink),
        }
    }
}

#[cfg(test)]
#[path = "tests/propagation_core.rs"]
mod tests;
