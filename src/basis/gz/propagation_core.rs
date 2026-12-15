//! Propagation branches for one GZ operator string and one excitation.

use crate::basis::signs::heaviside;
use crate::operator::{GOperator, ZString};

use crate::basis::g::g_times_g;
use crate::basis::g::orient_g;
use crate::basis::gz::algebra::expand_c_to_z;
use crate::basis::gz::string::GzString;
use crate::basis::signs::{
    double_angle_imaginary_exp, eta_prefactor_bits, parity_of_reorderings,
    single_angle_imaginary_exp,
};
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::trig::{EvolutionMode, RightExponentialSign, TrigKind};
use num_complex::Complex;

/// Apply the G orientation sign, then pass a nonzero propagation branch to `sink`.
/// Set the G sign to +1 when the string has only Z operators so equal strings hash identically.
#[inline]
#[allow(clippy::too_many_arguments)]
fn pass_branch<const W: usize>(
    sink: &mut impl FnMut(TrigKind, Complex<f64>, GzString<W>),
    kind: TrigKind,
    mut coeff: Complex<f64>,
    g: GOperator<SpinOrbitalBitString<W>>,
    z: ZString<W>,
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
    let op = GzString {
        g_lower,
        g_upper,
        z,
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
pub(crate) fn propagate_operator_string_gz<const W: usize>(
    term: &GzString<W>,
    excitation: GOperator<SpinOrbitalBitString<W>>,
    evolution_mode: EvolutionMode,
    sink: &mut impl FnMut(TrigKind, Complex<f64>, GzString<W>),
) {
    // Read the excitation's sign and spin-orbital indices.
    let GOperator {
        sign: generator_sign,
        lower: exc_a,
        upper: exc_b,
    } = excitation;

    // Resolve excitation overlap with the G and Z index sets.
    let (a, b) = (exc_a, exc_b);
    let sigma = generator_sign as i32;
    let has_g = term.has_g();
    let mut g_parallel = false;
    let mut g_overlaps = false;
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
        g_parallel = lo_x_lo || hi_x_hi;
        g_overlaps = lo_x_lo || lo_x_hi || hi_x_lo || hi_x_hi;
    }
    let z_a = term.z.0.and(a); // Z indices shared with `a`.
    let z_b = term.z.0.and(b); // Z indices shared with b.
    let z_spec = term.z.0.andnot(a).andnot(b); // Z indices outside the excitation.
    let z_overlaps = !z_a.is_empty() || !z_b.is_empty();
    // Skip strings without overlap when the right exponential has a minus sign.
    let right_sign = evolution_mode.right_exponential_sign() as i32; // ε
    if !g_overlaps && !z_overlaps && right_sign == RightExponentialSign::Minus as i32 {
        return;
    }

    // For parallel overlaps we swap lower and upper indices, using G(α)_{q}^{p} = α G(α)_{p}^{q}.
    let mut prefactor = Complex::new(1.0, 0.0);
    let (mut p_idc, mut q_idc) = (term.g_lower, term.g_upper);
    if g_parallel {
        prefactor *= term.g_sign as f64;
        core::mem::swap(&mut p_idc, &mut q_idc);
    }
    // Keep a non-overlapping G operator separate from the indices used by the branch formulas.
    let spectator_g = if g_overlaps { None } else { term.g_operator() };
    if !g_overlaps {
        p_idc = SpinOrbitalBitString::empty();
        q_idc = SpinOrbitalBitString::empty();
    }

    // Use the overlapping Z indices as the C indices r = Z ∩ b and s = Z ∩ a of the branch formulas,
    // with the prefactor (-1)^{|s|} and β = (-1)^{|r| + |s|}.
    if z_a.count() % 2 == 1 {
        prefactor = -prefactor;
    }
    let r_idc = z_b; // r = Z ∩ b
    let s_idc = z_a; // s = Z ∩ a
    let beta = if (r_idc.count() + s_idc.count()) % 2 == 0 {
        1i32
    } else {
        -1i32
    };
    let r_wo_b = r_idc.andnot(b); // r \ b
    let s_wo_a = s_idc.andnot(a); // s \ a
    // r ⊆ b and s ⊆ a, so both differences are empty.
    debug_assert!(
        r_wo_b.is_empty() && s_wo_a.is_empty(),
        "a Z-string's overlapping indices lie inside a ∪ b by construction"
    );

    let alpha = if g_overlaps { term.g_sign as i32 } else { 1 };
    let sum_h_alpha = if g_overlaps { heaviside(-alpha) } else { 0 };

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
            // G and Z indices are disjoint in a GZ string, so Z cannot overlap a ⊆ q or b ⊆ p and β = 1.
            debug_assert!(!z_overlaps && beta == 1);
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
            let mut s2_coeff = pre_sin2 * prefactor * sin_reordering_sign as f64;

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
                    // Z_{z_spec}
                    pass_branch(
                        sink,
                        TrigKind::C2,
                        c2_oriented_coeff * product_prefactor,
                        g_product,
                        ZString(z_spec),
                    );
                }
                // Expand the sin(2θ) term's C operator C(-ε η_{a,p}^{b,q})_{a}^{b} into Z strings Z_{z_indices}.
                for (expansion_prefactor, z_indices) in
                    expand_c_to_z((-right_sign * eta_xy) as i8, a, b)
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
                        // Z_{z_indices}
                        ZString(z_indices).multiply(
                            // Z_{z_spec}
                            ZString(z_spec),
                        ),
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
                    // Z_{z_spec}
                    ZString(z_spec),
                );
                // Expand the sin(2θ) term's C operator C(-ε η_{a,p}^{b,q})_{a}^{b} into Z strings Z_{z_indices}.
                for (expansion_prefactor, z_indices) in
                    expand_c_to_z((-right_sign * eta_xy) as i8, a, b)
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
                        // Z_{z_indices}
                        ZString(z_indices).multiply(
                            // Z_{z_spec}
                            ZString(z_spec),
                        ),
                    );
                }
            }
        } else {
            // Case 2: No G operator overlaps with the excitation generator.
            // Expand the second C operator C(εβ)_{r \ b}^{s \ a} of both terms into Z strings Z_{c_z_indices}.
            // Both index sets are empty, so this is 2 for εβ = +1 and makes both terms 0 for εβ = -1.
            let c_z_expansion = expand_c_to_z((right_sign * beta) as i8, r_wo_b, s_wo_a);
            if c_z_expansion.is_empty() {
                return;
            }
            // No overlapping G indices are reordered in the cosine branch.
            let cos_reordering_sign = 1;
            let c2_coeff = pre_cos2 * prefactor * (sigma * cos_reordering_sign) as f64;

            // The sine G branch keeps the generator index order.
            let sin_reordering_sign = 1;
            let s2_coeff = pre_sin2 * prefactor * sin_reordering_sign as f64;
            let s2_g_sign = (right_sign * sigma) as i8; // εσ

            for &(c_expansion_prefactor, c_z_indices) in c_z_expansion.iter() {
                // Multiplying Z strings cancels their shared indices.
                let c_and_spectator_z = c_z_indices.xor(z_spec); // c_z_indices △ z_spec
                // Expand the cos(2θ)-1 term's first C operator C(ε)_{a}^{b} into Z strings Z_{z_indices}.
                for (expansion_prefactor, z_indices) in expand_c_to_z(right_sign as i8, a, b) {
                    let cos_z_indices = z_indices.xor(c_and_spectator_z); // z_indices △ c_z_indices △ z_spec
                    match spectator_g {
                        None => pass_branch(
                            sink,
                            TrigKind::C2,
                            c2_coeff * c_expansion_prefactor * expansion_prefactor,
                            // G(1)_{∅}^{∅}
                            GOperator {
                                sign: 1,
                                lower: SpinOrbitalBitString::empty(),
                                upper: SpinOrbitalBitString::empty(),
                            },
                            // Z_{z_indices △ c_z_indices △ z_spec}
                            ZString(cos_z_indices),
                        ),
                        Some(g_spectator) => pass_branch(
                            sink,
                            TrigKind::C2,
                            c2_coeff * c_expansion_prefactor * expansion_prefactor,
                            g_spectator,
                            // Z_{z_indices △ c_z_indices △ z_spec}
                            ZString(cos_z_indices),
                        ),
                    }
                }
                match spectator_g {
                    None => pass_branch(
                        sink,
                        TrigKind::S2,
                        s2_coeff * c_expansion_prefactor,
                        // sin(2θ) term, G operator: G(εσ)_{a}^{b}
                        GOperator {
                            sign: s2_g_sign,
                            lower: a,
                            upper: b,
                        },
                        // Z_{c_z_indices △ z_spec}
                        ZString(c_and_spectator_z),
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
                        let s2_oriented_coeff =
                            s2_coeff * c_expansion_prefactor * g1_orientation * g2_orientation;
                        // Multiply G(εσ)_{a}^{b} and the non-overlapping input G operator into single G operators.
                        for (product_prefactor, g_product) in g_times_g(sine_g1, sine_g2) {
                            // Z_{c_z_indices △ z_spec}
                            pass_branch(
                                sink,
                                TrigKind::S2,
                                s2_oriented_coeff * product_prefactor,
                                g_product,
                                ZString(c_and_spectator_z),
                            );
                        }
                    }
                }
            }
        }
    } else {
        // Case 3: Everything that case 1 and 2 do not cover
        let (pre_cos, pre_sin) = single_angle_imaginary_exp(sigma, sum_h_alpha, alpha, right_sign);
        let c1_lower = b.andnot(p_idc).or(r_wo_b); // (b \ p) ∪ (r \ b)
        let c1_upper = a.andnot(q_idc).or(s_wo_a); // (a \ q) ∪ (s \ a)
        // The cosine branch keeps the single overlapping G operator's index order.
        // π( Γ_p^q, Γ_p^q ) = 1
        let cos_reordering_sign = parity_of_reorderings([q_idc, p_idc], [q_idc, p_idc]);
        let c1_coeff = pre_cos * prefactor * cos_reordering_sign as f64;
        // Expand the cos(θ)-1 term's C operator C(β)_{(b \ p) ∪ (r \ b)}^{(a \ q) ∪ (s \ a)} into Z strings Z_{z_indices}.
        for (expansion_prefactor, z_indices) in expand_c_to_z(beta as i8, c1_lower, c1_upper) {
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
                // Z_{z_indices}
                ZString(z_indices).multiply(
                    // Z_{z_spec}
                    ZString(z_spec),
                ),
            );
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
        let s1_coeff = pre_sin * sin_reordering_sign * prefactor;
        let sin_g_sign = (right_sign * sigma * alpha) as i8; // εσα
        let s1_lower = a.and(q_idc).or(r_wo_b); // (a ∩ q) ∪ (r \ b)
        let s1_upper = b.and(p_idc).or(s_wo_a); // (b ∩ p) ∪ (s \ a)
        // Expand the sin(θ) term's C operator C(-εβ η_{a,p}^{b,q})_{(a ∩ q) ∪ (r \ b)}^{(b ∩ p) ∪ (s \ a)} into Z strings Z_{z_indices}.
        for (expansion_prefactor, z_indices) in
            expand_c_to_z((-right_sign * beta * eta_pq) as i8, s1_lower, s1_upper)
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
                // Z_{z_indices}
                ZString(z_indices).multiply(
                    // Z_{z_spec}
                    ZString(z_spec),
                ),
            );
        }
    }
}
