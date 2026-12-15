use crate::basis::gc_operators::SpinOrbitalBitString;
use crate::operator::{COperator, GOperator};
use num_complex::Complex;

use crate::basis::signs::eta_prefactor_bits;

use crate::basis::gc_canonical::{canon_orient, insert_in_sorted_bits};
use crate::basis::gc_operators::GcOperator;
use crate::basis::signs::{
    double_angle_imaginary_exp, heaviside, parity_of_reorderings, single_angle_imaginary_exp,
};
use crate::basis::ternary::string::TernaryString;
use crate::coefficient::Coeff;
use crate::trig::{EvolutionMode, RightExponentialSign, TrigKind};

/// Remove empty operators from `operators`, multiplying `prefactor` by 2 for each sign +1.
/// Skip the branch for an empty sign -1 operator or a squared prefactor magnitude below 1e-10.
/// Pass `kind`, the adjusted prefactor, and the remaining operators to `sink` as an owned string.
fn pass_branch<const W: usize>(
    kind: TrigKind,
    mut prefactor: Complex<f64>,
    operators: TernaryString<W>,
    sink: &mut impl FnMut(TrigKind, Complex<f64>, TernaryString<W>),
) {
    // Replace empty operators with their scalar values before checking the branch magnitude.
    let mut result: TernaryString<W> = TernaryString::<W>::new();
    for op in operators {
        if op.lower().is_empty() && op.upper().is_empty() {
            if op.sign() == 1 {
                prefactor *= 2.0;
            } else {
                return;
            }
        } else {
            result.push(op);
        }
    }

    // Skip branches with a negligible prefactor before passing ownership to the callback.
    if prefactor.norm_sqr() < 1e-10 {
        return;
    }
    sink(kind, prefactor, result);
}

/// Orient `op` with `canon_orient` and insert it into `ops` using `insert_in_sorted_bits`.
/// Multiply `coeff` by -1 when the orientation changes the operator's coefficient sign.
#[inline]
pub(in crate::basis) fn push_op<const W: usize>(
    ops: &mut TernaryString<W>,
    coeff: &mut Complex<f64>,
    mut op: GcOperator<SpinOrbitalBitString<W>>,
) {
    // Apply the orientation sign before inserting the operator in canonical order.
    let flip = canon_orient(&mut op);
    if flip {
        *coeff *= -1.0;
    }
    insert_in_sorted_bits(ops, op);
}

/// Swap a copied `operator`'s index sets when either overlaps the same side of `excitation`.
/// Return the oriented copy and its relative sign after a swap, or the unchanged copy and 1.
fn orient_for_excitation<const W: usize>(
    mut operator: GcOperator<SpinOrbitalBitString<W>>,
    excitation: &GOperator<SpinOrbitalBitString<W>>,
) -> (GcOperator<SpinOrbitalBitString<W>>, i32) {
    // Parallel overlaps must face the opposite excitation indices in the branch formulas.
    if !operator.lower().overlaps(excitation.lower) && !operator.upper().overlaps(excitation.upper)
    {
        return (operator, 1);
    }

    // Swapping the index sets contributes the operator's relative sign to the prefactor.
    let orientation_prefactor = operator.sign() as i32;
    match &mut operator {
        GcOperator::G(op) => std::mem::swap(&mut op.lower, &mut op.upper),
        GcOperator::C(op) => std::mem::swap(&mut op.lower, &mut op.upper),
    }
    (operator, orientation_prefactor)
}

/// Generate the branches from propagating `operators` through the validated excitation `excitation`.
/// Leave the input unchanged and pass each branch to `sink` with its trig_function kind,
/// prefactor, and owned operator string, skipping squared prefactor magnitudes below 1e-10.
/// Use `evolution_mode` to select the sign of the right exponential in the branch formulas.
/// Skip strings without overlap in unitary propagation and strings annihilated from both sides in either mode.
/// The caller keeps the original input contribution separately and evaluates the trig_functions.
pub(crate) fn propagate_operator_string_ternary<const W: usize>(
    operators: &TernaryString<W>,
    excitation: &GOperator<SpinOrbitalBitString<W>>,
    evolution_mode: EvolutionMode,
    sink: &mut impl FnMut(TrigKind, Complex<f64>, TernaryString<W>),
) {
    // Read the excitation indices and sign.
    let exc_lower = excitation.lower;
    let exc_upper = excitation.upper;
    let generator_sign = excitation.sign as i32;

    // Summarize overlapping G and C indices and their signs without collecting operator lists.
    let mut prefactor = Complex::new(1.0, 0.0);
    let mut alpha = 1; // α = ∏_n α_n. Product of the overlapping G operator signs
    let mut sum_h_alpha = 0; // ∑_n H(-α_n)
    // β = ∏_n β_n. Product of the overlapping C operator signs.
    // For case 3: If no C operator overlaps with the excitation generator, β=1.
    let mut beta = 1;
    let mut has_overlap = false;
    let mut has_g_overlap = false;
    let mut p_idc = SpinOrbitalBitString::<W>::empty();
    let mut q_idc = SpinOrbitalBitString::<W>::empty();
    let mut r_idc = SpinOrbitalBitString::<W>::empty();
    let mut s_idc = SpinOrbitalBitString::<W>::empty();
    for &operator in operators {
        let lo_x_lo = operator.lower().overlaps(exc_lower);
        let lo_x_hi = operator.lower().overlaps(exc_upper);
        let hi_x_lo = operator.upper().overlaps(exc_lower);
        let hi_x_hi = operator.upper().overlaps(exc_upper);

        // These overlaps make every propagation branch zero.
        if (lo_x_lo && lo_x_hi)
            || (lo_x_lo && hi_x_lo)
            || (hi_x_lo && hi_x_hi)
            || (lo_x_hi && hi_x_hi)
        {
            return;
        }
        if !(lo_x_lo || lo_x_hi || hi_x_lo || hi_x_hi) {
            continue;
        }

        // Apply each orientation sign once, even though later iterators repeat the orientation.
        has_overlap = true;
        let (operator, orientation_prefactor) = orient_for_excitation(operator, excitation);
        prefactor *= orientation_prefactor as f64;
        if operator.is_g() {
            has_g_overlap = true;
            let sign = operator.sign() as i32;
            alpha *= sign;
            sum_h_alpha += heaviside(-sign);
            p_idc = p_idc.or(operator.lower()); // p = ∪_n p_n
            q_idc = q_idc.or(operator.upper()); // q = ∪_n q_n
        } else {
            beta *= operator.sign() as i32;
            r_idc = r_idc.or(operator.lower()); // r = ∪_n r_n
            s_idc = s_idc.or(operator.upper()); // s = ∪_n s_n
        }
    }

    // Skip strings without overlap when the right exponential has a minus sign.
    let right_sign = evolution_mode.right_exponential_sign() as i32; // ε
    if !has_overlap && right_sign == RightExponentialSign::Minus as i32 {
        return;
    }

    // Revisit overlapping operators in their input order.
    let excitation_indices = exc_lower.or(exc_upper);
    let overlapping_g_operators = operators
        .iter()
        .copied()
        .filter(|op| op.is_g() && op.lower().or(op.upper()).overlaps(excitation_indices))
        .map(|op| orient_for_excitation(op, excitation).0);
    let overlapping_c_operators = operators
        .iter()
        .copied()
        .filter(|op| !op.is_g() && op.lower().or(op.upper()).overlaps(excitation_indices))
        .map(|op| orient_for_excitation(op, excitation).0);

    // Copy operators without overlap unchanged when constructing each output string.
    let operators_without_overlap = operators
        .iter()
        .copied()
        .filter(|op| !op.lower().or(op.upper()).overlaps(excitation_indices));

    // Case 1: a ⊆ q and b ⊆ p where a (b) are the lower (upper) indices of the excitation generator
    let case1 = has_g_overlap && exc_lower.subset_of(q_idc) && exc_upper.subset_of(p_idc);
    // Case 2: No G operator overlaps, including strings without any overlap.
    let case2 = !has_g_overlap;

    if case1 || case2 {
        // Calculate the signs and half prefactors for the double-angle branches.
        let eta_ap_bq = eta_prefactor_bits(exc_lower, exc_upper, p_idc, q_idc); // η_{a,p}^{b,q}. Is always -1 in case 1 for particle-number preserving excitations 
        let (pre_sin2, pre_cos2) =
            double_angle_imaginary_exp(generator_sign, sum_h_alpha, alpha, eta_ap_bq, right_sign);

        // Case 1: a ⊆ q and b ⊆ p where a (b) are the lower (upper) indices of the excitation generator
        let (c2_coeff, c2_ops, s2_coeff, s2_ops) = if case1 {
            let q_wo_a = q_idc.andnot(exc_lower); // q \ a
            let p_wo_b = p_idc.andnot(exc_upper); // p \ b
            let q_wo_a_and_p_wo_b_empty = q_wo_a.is_empty() && p_wo_b.is_empty();
            // Reorder the input G strings into the cosine GG branch.
            // π( ∏_n Γ_{p_n}^{q_n}, Γ_b^a Γ_{p \ b}^{q \ a} )
            let cos_sign = parity_of_reorderings(
                overlapping_g_operators
                    .clone()
                    .flat_map(|op| [op.upper(), op.lower()]),
                [exc_lower, exc_upper].into_iter().chain([q_wo_a, p_wo_b]),
            );
            let mut c2_coeff = pre_cos2 * prefactor * cos_sign as f64;

            // Cancel the generator indices and order the remaining sine G indices.
            // π( Γ_a^b ∏_n Γ_{p_n}^{q_n}, Γ_{p \ b}^{q \ a} )
            let sin_sign = parity_of_reorderings(
                [exc_upper, exc_lower].into_iter().chain(
                    overlapping_g_operators
                        .clone()
                        .flat_map(|op| [op.upper(), op.lower()]),
                ),
                [q_wo_a, p_wo_b],
            );
            let mut s2_coeff = pre_sin2 * prefactor * sin_sign as f64;

            let c2g1_sign = (-right_sign * generator_sign * eta_ap_bq) as i8; // -εσ η_{a,p}^{b,q}
            let c2g2_and_s2g_sign = (right_sign * generator_sign * alpha) as i8; // εσα
            // cos(2θ)-1 term, first G operator: G(-εσ η_{a,p}^{b,q})_{b}^{a}
            let c2_g1_op = GcOperator::G(GOperator {
                sign: c2g1_sign,
                lower: exc_upper,
                upper: exc_lower,
            });
            // sin(2θ) term, C operator: C(-ε η_{a,p}^{b,q})_{a}^{b}
            let s2_c_op = GcOperator::C(COperator {
                sign: (-right_sign * eta_ap_bq) as i8,
                lower: exc_lower,
                upper: exc_upper,
            });

            let (c2_ops, s2_ops) = if !q_wo_a_and_p_wo_b_empty {
                // q \ a != ∅ or p \ b != ∅:  G(...)_{p \ b}^{q \ a} is a G operator without empty index sets
                let mut c2_ops: TernaryString<W> = operators_without_overlap.clone().collect();
                push_op(&mut c2_ops, &mut c2_coeff, c2_g1_op);
                // cos(2θ)-1 term, second G operator AND sin(2θ) term, G operator: G(εσα)_{p \ b}^{q \ a}
                let c2g2_and_s2g = GcOperator::G(GOperator {
                    sign: c2g2_and_s2g_sign,
                    lower: p_wo_b,
                    upper: q_wo_a,
                });
                push_op(&mut c2_ops, &mut c2_coeff, c2g2_and_s2g);
                for entry in overlapping_c_operators.clone() {
                    push_op(&mut c2_ops, &mut c2_coeff, entry);
                }

                let mut s2_ops: TernaryString<W> = operators_without_overlap.clone().collect();
                push_op(&mut s2_ops, &mut s2_coeff, c2g2_and_s2g);
                push_op(&mut s2_ops, &mut s2_coeff, s2_c_op);
                (c2_ops, s2_ops)
            } else {
                // q \ a = ∅ and p \ b = ∅:  G(sign)_{p \ b}^{q \ a} is a G operator with empty index sets and is 2 (0) for sign +1 (-1)
                c2_coeff *= if c2g2_and_s2g_sign == 1 { 2.0 } else { 0.0 };
                let mut c2_ops: TernaryString<W> = operators_without_overlap.clone().collect();
                push_op(&mut c2_ops, &mut c2_coeff, c2_g1_op);
                for entry in overlapping_c_operators.clone() {
                    push_op(&mut c2_ops, &mut c2_coeff, entry);
                }
                s2_coeff *= if c2g2_and_s2g_sign == 1 { 2.0 } else { 0.0 };

                let mut s2_ops: TernaryString<W> = operators_without_overlap.clone().collect();
                push_op(&mut s2_ops, &mut s2_coeff, s2_c_op);
                (c2_ops, s2_ops)
            };

            (c2_coeff, c2_ops, s2_coeff, s2_ops)
        } else {
            // Case 2: No G operator overlaps with the excitation generator.
            let c_lo = r_idc.andnot(exc_upper); // r \ b
            let c_hi = s_idc.andnot(exc_lower); // s \ a

            let mut c2_coeff = 0.5 * prefactor;
            let mut s2_coeff = pre_sin2 * prefactor;

            // cos(2θ)-1 term, first C operator: C(ε)_{b}^{a}
            let c2_c1_op = GcOperator::C(COperator {
                sign: right_sign as i8,
                lower: exc_upper,
                upper: exc_lower,
            });
            // sin(2θ) term, G operator: G(εσ)_{a}^{b}
            let s2_g_op = GcOperator::G(GOperator {
                sign: (right_sign * generator_sign) as i8,
                lower: exc_lower,
                upper: exc_upper,
            });

            let c2c2_and_s2c_sign = (right_sign * beta) as i8; // εβ

            let c_lo_and_c_hi_empty = c_lo.is_empty() && c_hi.is_empty();
            let (c2_ops, s2_ops) = if !c_lo_and_c_hi_empty {
                // r \ b != ∅ or s \ a != ∅:  C(...)_{r \ b}^{s \ a} is a C operator without empty index sets
                // cos(2θ)-1 term, second C operator: C(εβ)_{r \ b}^{s \ a}
                let c2_c2_op = GcOperator::C(COperator {
                    sign: c2c2_and_s2c_sign,
                    lower: c_lo,
                    upper: c_hi,
                });
                let s2_c2_op = c2_c2_op;

                let mut c2_ops: TernaryString<W> = operators_without_overlap.clone().collect();
                push_op(&mut c2_ops, &mut c2_coeff, c2_c1_op);
                push_op(&mut c2_ops, &mut c2_coeff, c2_c2_op);

                let mut s2_ops: TernaryString<W> = operators_without_overlap.clone().collect();
                push_op(&mut s2_ops, &mut s2_coeff, s2_g_op);
                push_op(&mut s2_ops, &mut s2_coeff, s2_c2_op);
                (c2_ops, s2_ops)
            } else {
                // r \ b = ∅ and s \ a = ∅:  C(sign)_{r \ b}^{s \ a} is a C operator with empty index sets and is 2 (0) for sign +1 (-1)
                c2_coeff *= if c2c2_and_s2c_sign == 1 { 2.0 } else { 0.0 };
                s2_coeff *= if c2c2_and_s2c_sign == 1 { 2.0 } else { 0.0 };
                let mut c2_ops: TernaryString<W> = operators_without_overlap.clone().collect();
                push_op(&mut c2_ops, &mut c2_coeff, c2_c1_op);
                let mut s2_ops: TernaryString<W> = operators_without_overlap.clone().collect();
                push_op(&mut s2_ops, &mut s2_coeff, s2_g_op);
                (c2_ops, s2_ops)
            };

            (c2_coeff, c2_ops, s2_coeff, s2_ops)
        };

        // Normalize and pass the double-angle branches.
        pass_branch(TrigKind::C2, c2_coeff, c2_ops, sink);
        pass_branch(TrigKind::S2, s2_coeff, s2_ops, sink);
    } else {
        // Case 3: Everything that case 1 and 2 do not cover
        let (pre_cos, pre_sin) =
            single_angle_imaginary_exp(generator_sign, sum_h_alpha, alpha, right_sign);

        // π( ∏_n Γ_{p_n}^{q_n}, Γ_p^q )
        let cos_reordering_sign = parity_of_reorderings(
            overlapping_g_operators
                .clone()
                .flat_map(|op| [op.upper(), op.lower()]),
            [q_idc, p_idc],
        );

        let c_lower_c1 = exc_upper.andnot(p_idc).or(r_idc.andnot(exc_upper)); // (b\p) ∪ (r\b)
        let c_upper_c1 = exc_lower.andnot(q_idc).or(s_idc.andnot(exc_lower)); // (a\q) ∪ (s\a)

        let cos_g_sign = alpha as i8;
        let cos_c_sign = beta as i8;
        let mut c1_coeff = pre_cos * prefactor * cos_reordering_sign as f64;

        // cos(θ)-1 term, G operator: G(α)_{p}^{q}
        let c1_g_op = GcOperator::G(GOperator {
            sign: cos_g_sign,
            lower: p_idc,
            upper: q_idc,
        });
        // cos(θ)-1 term, C operator: C(β)_{(b \ p) ∪ (r \ b)}^{(a \ q) ∪ (s \ a)}
        let c1_c_op = GcOperator::C(COperator {
            sign: cos_c_sign,
            lower: c_lower_c1,
            upper: c_upper_c1,
        });

        let mut c1_ops: TernaryString<W> = operators_without_overlap.clone().collect();
        push_op(&mut c1_ops, &mut c1_coeff, c1_g_op);
        push_op(&mut c1_ops, &mut c1_coeff, c1_c_op);
        let eta_ap_bq = eta_prefactor_bits(exc_lower, exc_upper, p_idc, q_idc); // η_{a,p}^{b,q}

        // Construct the remaining G indices after cancelling against the generator.
        let g_upper_s1 = exc_upper.andnot(p_idc).or(q_idc.andnot(exc_lower)); // (b\p) ∪ (q\a)
        let g_lower_s1 = exc_lower.andnot(q_idc).or(p_idc.andnot(exc_upper)); // (a\q) ∪ (p\b)

        // π( Γ_a^b ∏_n Γ_{p_n}^{q_n}, Γ_{(a\q)∪(p\b)}^{(b\p)∪(q\a)} )
        let sin_reordering_sign = parity_of_reorderings(
            [exc_upper, exc_lower].into_iter().chain(
                overlapping_g_operators
                    .clone()
                    .flat_map(|op| [op.upper(), op.lower()]),
            ),
            [g_upper_s1, g_lower_s1],
        );

        // Build the single-angle sine branch with its G and C signs.
        let sin_g_sign = (right_sign * generator_sign * alpha) as i8; // εσα
        let sin_c_sign = (-right_sign * beta * eta_ap_bq) as i8; // -εβ η_{a,p}^{b,q}
        let mut s1_coeff = pre_sin * prefactor * sin_reordering_sign as f64;

        let c_lower_s1 = exc_lower.and(q_idc).or(r_idc.andnot(exc_upper)); // (a∩q) ∪ (r\b)
        let c_upper_s1 = exc_upper.and(p_idc).or(s_idc.andnot(exc_lower)); // (b∩p) ∪ (s\a)

        // sin(θ) term, G operator: G(εσα)_{(a \ q) ∪ (p \ b)}^{(b \ p) ∪ (q \ a)}
        let s1_g_op = GcOperator::G(GOperator {
            sign: sin_g_sign,
            lower: g_lower_s1,
            upper: g_upper_s1,
        });

        let c_lower_s1_and_c_upper_s1_empty = c_lower_s1.is_empty() && c_upper_s1.is_empty();
        let s1_ops = if !c_lower_s1_and_c_upper_s1_empty {
            // (a∩q) ∪ (r\b) != ∅ or (b∩p) ∪ (s\a) != ∅:  C(...)_{(a ∩ q) ∪ (r \ b)}^{(b ∩ p) ∪ (s \ a)} is a C operator without empty index sets
            // sin(θ) term, C operator: C(-εβ η_{a,p}^{b,q})_{(a ∩ q) ∪ (r \ b)}^{(b ∩ p) ∪ (s \ a)}
            let s1_c_op = GcOperator::C(COperator {
                sign: sin_c_sign,
                lower: c_lower_s1,
                upper: c_upper_s1,
            });
            let mut s1_ops: TernaryString<W> = operators_without_overlap.clone().collect();
            push_op(&mut s1_ops, &mut s1_coeff, s1_g_op);
            push_op(&mut s1_ops, &mut s1_coeff, s1_c_op);
            s1_ops
        } else {
            // (a∩q) ∪ (r\b) = ∅ and (b∩p) ∪ (s\a) = ∅:  C(sign)_{(a ∩ q) ∪ (r \ b)}^{(b ∩ p) ∪ (s \ a)} is a C operator with empty index sets and is 2 (0) for sign +1 (-1)
            s1_coeff *= if sin_c_sign == 1 { 2.0 } else { 0.0 };
            let mut s1_ops: TernaryString<W> = operators_without_overlap.clone().collect();
            push_op(&mut s1_ops, &mut s1_coeff, s1_g_op);
            s1_ops
        };

        // Normalize and pass the single-angle branches.
        pass_branch(TrigKind::C1, c1_coeff, c1_ops, sink);
        pass_branch(TrigKind::S1, s1_coeff, s1_ops, sink);
    }
}
