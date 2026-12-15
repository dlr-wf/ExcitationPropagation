use std::collections::HashMap;

use crate::basis::gc_operators::{GcOperator, SpinOrbitalBitString};
use crate::operator::COperator;

use crate::coefficient::Coeff;

use crate::basis::gc_term_tables::SymbolicTermsGc;

use crate::basis::gc_term_tables::NumericTermsGc;

use crate::trig::TRIG_ROOT;

pub(crate) struct EnergyWithStatsGc {
    pub energy: f64,
    pub energy_by_string_length: HashMap<usize, f64>,
    pub energy_by_total_weight: HashMap<usize, f64>,
    pub energy_by_length_minus_weight: HashMap<i64, f64>,
    pub constant_energy_by_string_length: HashMap<usize, f64>,
    pub constant_energy_by_total_weight: HashMap<usize, f64>,
    pub constant_energy_by_length_minus_weight: HashMap<i64, f64>,
    pub parameter_dependent_energy_by_string_length: HashMap<usize, f64>,
    pub parameter_dependent_energy_by_total_weight: HashMap<usize, f64>,
    pub parameter_dependent_energy_by_length_minus_weight: HashMap<i64, f64>,
}

/// Evaluate a C operator on the reference occupations using its sign and spin-orbital indices.
pub(super) fn eval_c_operator<const W: usize>(
    op: &COperator<SpinOrbitalBitString<W>>,
    mo_occ: &[f64],
) -> f64 {
    // Handle the empty C operator as the sum of 2 signed identity contributions.
    if op.upper.is_empty() && op.lower.is_empty() {
        return if op.sign == 1 { 2.0 } else { 0.0 };
    }

    // Evaluate the 2 C occupation patterns and combine them with the operator sign.
    let res1: f64 = op.upper.iter_bits().map(|p| mo_occ[p]).product::<f64>()
        * op.lower
            .iter_bits()
            .map(|p| 1.0 - mo_occ[p])
            .product::<f64>();
    let res2: f64 = op
        .upper
        .iter_bits()
        .map(|p| 1.0 - mo_occ[p])
        .product::<f64>()
        * op.lower.iter_bits().map(|p| mo_occ[p]).product::<f64>();
    res1 + op.sign as f64 * res2
}

/// Evaluate stored symbolic coefficients on the reference, treating every trig_function as one.
pub(crate) fn symbolic_hf_energy_gc<C: Coeff, const W: usize>(
    merged: &SymbolicTermsGc<C, W>,
    mo_occ: &[f64],
    core_constant: f64,
) -> f64 {
    if let SymbolicTermsGc::<C, W>::Quinary(quinary) = merged {
        let mut energy = core_constant;
        for (&string, pairs) in &quinary.terms {
            if string.g_operator().is_none() {
                let expectation = string
                    .c_operator()
                    .map_or(1.0, |c| eval_c_operator(&c, mo_occ));
                energy += pairs.iter().map(|(_, c)| c.re()).sum::<f64>() * expectation;
            }
        }
        return energy;
    }

    // Sum the C-string reference expectations with the core constant.
    let mut energy = core_constant;
    for term in merged.iter() {
        let ops = term.operators.iter().copied();
        if ops.clone().any(|op| op.is_g()) {
            continue;
        }
        let coeff_sum: f64 = term.coeffs.iter().map(|c| c.re()).sum();
        let operator_expectation = ops
            .clone()
            .fold(1.0, |acc, op| acc * eval_single_op_bits(&op, mo_occ));
        energy += coeff_sum * operator_expectation;
    }
    energy
}

/// Evaluate a compact G or C operator on the reference occupations without allocating index lists.
fn eval_single_op_bits<const W: usize>(
    op: &GcOperator<SpinOrbitalBitString<W>>,
    mo_occ: &[f64],
) -> f64 {
    match op {
        GcOperator::G(_) => 0.0,
        GcOperator::C(c) => eval_c_operator(c, mo_occ),
    }
}

/// Evaluate ⟨Φ₀|H|Φ₀⟩ directly from a `NumericTermsGc`, without converting back to `SymbolicTermsGc`,
/// and additionally return `Σ |contribution|` over the terms that actually contributed.
pub(crate) fn numeric_hf_energy_with_cancellation_gc<C: Coeff, const W: usize>(
    terms: &NumericTermsGc<C, W>,
    mo_occ: &[f64],
    core_constant: f64,
) -> (f64, f64) {
    match terms {
        NumericTermsGc::<C, W>::Ternary(t) => {
            crate::basis::ternary::energy::numeric_hf_energy_with_cancellation(
                t,
                mo_occ,
                core_constant,
            )
        }
        NumericTermsGc::<C, W>::Quinary(t) => {
            crate::basis::quinary::energy::numeric_hf_energy_with_cancellation(
                t,
                mo_occ,
                core_constant,
            )
        }
    }
}

/// Evaluate symbolic terms at the supplied angles and reference occupations.
pub(crate) fn symbolic_energy_gc<C: Coeff, const W: usize>(
    merged: &SymbolicTermsGc<C, W>,
    params: &[f64],
    mo_occ: &[f64],
    core_constant: f64,
) -> f64 {
    if let SymbolicTermsGc::<C, W>::Quinary(quinary) = merged {
        let trig_values = merged.trig().parameter_values(params);
        let mut energy = core_constant;
        for (&string, pairs) in &quinary.terms {
            if string.g_operator().is_none() {
                let expectation = string
                    .c_operator()
                    .map_or(1.0, |c| eval_c_operator(&c, mo_occ));
                let coefficient: f64 = pairs
                    .iter()
                    .map(|(&leaf, c)| {
                        c.re()
                            * quinary
                                .trig
                                .evaluate_expression_with_trig_values(leaf, &trig_values)
                    })
                    .sum();
                energy += coefficient * expectation;
            }
        }
        return energy;
    }

    // Evaluate each trig_function once per parameter for reuse across terms.
    let trig_values = merged.trig().parameter_values(params);

    // Sum the C-string reference expectations with the core constant.
    let mut energy = core_constant;
    for term in merged.iter() {
        let ops = term.operators.iter().copied();
        if ops.clone().any(|op| op.is_g()) {
            continue;
        }
        let weighted_coeff: f64 = term
            .coeffs
            .iter()
            .zip(term.trig_leaves.iter())
            .map(|(c, &leaf)| {
                c.re()
                    * merged
                        .trig()
                        .evaluate_expression_with_trig_values(leaf, &trig_values)
            })
            .sum();
        let operator_expectation = ops
            .clone()
            .fold(1.0, |acc, op| acc * eval_single_op_bits(&op, mo_occ));
        energy += weighted_coeff * operator_expectation;
    }
    energy
}

/// Evaluate the symbolic energy at the supplied angles and occupations, grouped by operator size.
pub(crate) fn symbolic_energy_with_stats_gc<C: Coeff, const W: usize>(
    merged: &SymbolicTermsGc<C, W>,
    params: &[f64],
    mo_occ: &[f64],
    core_constant: f64,
) -> EnergyWithStatsGc {
    // Evaluate each trig_function once per parameter for reuse across terms.
    let trig_values = merged.trig().parameter_values(params);

    // Sum the C-string reference expectations with the core constant.
    let mut energy = core_constant;
    let mut energy_by_string_length: HashMap<usize, f64> = HashMap::new();
    let mut energy_by_total_weight: HashMap<usize, f64> = HashMap::new();
    let mut energy_by_length_minus_weight: HashMap<i64, f64> = HashMap::new();
    let mut constant_energy_by_string_length: HashMap<usize, f64> = HashMap::new();
    let mut constant_energy_by_total_weight: HashMap<usize, f64> = HashMap::new();
    let mut constant_energy_by_length_minus_weight: HashMap<i64, f64> = HashMap::new();
    let mut parameter_dependent_energy_by_string_length: HashMap<usize, f64> = HashMap::new();
    let mut parameter_dependent_energy_by_total_weight: HashMap<usize, f64> = HashMap::new();
    let mut parameter_dependent_energy_by_length_minus_weight: HashMap<i64, f64> = HashMap::new();

    for term in merged.iter() {
        let ops = term.operators.iter().copied();
        if ops.clone().any(|op| op.is_g()) {
            continue;
        }
        let mut constant_contrib = 0.0;
        let mut param_dependent_contrib = 0.0;
        let _weighted_coeff: f64 = term
            .coeffs
            .iter()
            .zip(term.trig_leaves.iter())
            .map(|(c, &leaf)| {
                let term_is_constant = leaf == TRIG_ROOT;
                let energy_tmp = c.re()
                    * merged
                        .trig()
                        .evaluate_expression_with_trig_values(leaf, &trig_values);
                if term_is_constant {
                    constant_contrib += energy_tmp;
                } else {
                    param_dependent_contrib += energy_tmp;
                }
                energy_tmp
            })
            .sum();
        let operator_expectation = ops
            .clone()
            .fold(1.0, |acc, op| acc * eval_single_op_bits(&op, mo_occ));
        param_dependent_contrib *= operator_expectation;
        constant_contrib *= operator_expectation;
        let contribution = constant_contrib + param_dependent_contrib;
        energy += contribution;

        // Group contributions by string length, total index count, and their difference.
        let l = ops.clone().count();
        let w: usize = ops
            .map(|op| (op.lower().count() + op.upper().count()) as usize)
            .sum();
        let lmw = l as i64 - w as i64;

        *energy_by_string_length.entry(l).or_insert(0.0) += contribution;
        *energy_by_total_weight.entry(w).or_insert(0.0) += contribution;
        *energy_by_length_minus_weight.entry(lmw).or_insert(0.0) += contribution;
        *constant_energy_by_string_length.entry(l).or_insert(0.0) += constant_contrib;
        *constant_energy_by_total_weight.entry(w).or_insert(0.0) += constant_contrib;
        *constant_energy_by_length_minus_weight
            .entry(lmw)
            .or_insert(0.0) += constant_contrib;
        *parameter_dependent_energy_by_string_length
            .entry(l)
            .or_insert(0.0) += param_dependent_contrib;
        *parameter_dependent_energy_by_total_weight
            .entry(w)
            .or_insert(0.0) += param_dependent_contrib;
        *parameter_dependent_energy_by_length_minus_weight
            .entry(lmw)
            .or_insert(0.0) += param_dependent_contrib;
    }

    // Return the energy and its constant and angle-dependent contribution tables.
    EnergyWithStatsGc {
        energy,
        energy_by_string_length,
        energy_by_total_weight,
        energy_by_length_minus_weight,
        constant_energy_by_string_length,
        constant_energy_by_total_weight,
        constant_energy_by_length_minus_weight,
        parameter_dependent_energy_by_string_length,
        parameter_dependent_energy_by_total_weight,
        parameter_dependent_energy_by_length_minus_weight,
    }
}

#[cfg(test)]
#[path = "tests/gc_energy_test_support.rs"]
mod test_support;
#[cfg(test)]
pub(crate) use test_support::numeric_hf_energy_gc;

#[cfg(test)]
#[path = "tests/gc_energy.rs"]
mod tests;
