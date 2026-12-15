//! Evaluate symbolic G/C coefficients to obtain numeric terms.

use crate::basis::gc_term_tables::SymbolicTermsGc;
use crate::coefficient::Coeff;

/// Evaluate every symbolic expression at the supplied angles.
pub(crate) fn evaluate<C: Coeff, const W: usize>(
    terms: &SymbolicTermsGc<C, W>,
    parameters: &[f64],
) -> Result<crate::basis::gc_term_tables::NumericTermsGc<C, W>, String> {
    if let SymbolicTermsGc::<C, W>::Quinary(quinary) = terms {
        let mut out = crate::basis::gc_term_tables::NumericTermsGc::<C, W>::with_basis(
            crate::basis::Basis::Quinary,
        );
        for (string, coefficient) in quinary.evaluate(parameters).map_err(str::to_owned)? {
            out.insert_or_add(string.operators(), coefficient);
        }
        return Ok(out);
    }

    use crate::basis::gc_term_tables::NumericTermsGc;
    // Precompute trig_function values once for each supplied parameter.
    let trig_values = terms.trig().parameter_values(parameters);
    if trig_values.iter().any(|values| !values.is_finite()) {
        return Err("evaluated trig_functions must be finite".into());
    }
    // Evaluate and merge coefficients without changing the operator basis.
    let mut out = NumericTermsGc::<C, W>::with_basis(terms.basis());
    for term in terms.iter() {
        let mut sum = C::default();
        for (&coefficient, &leaf) in term.coeffs.iter().zip(term.trig_leaves) {
            let mut trig_value = 1.0;
            for trig_function in terms.trig().materialize(leaf) {
                let values = trig_values
                    .get(trig_function.param() as usize)
                    .ok_or_else(|| format!("missing parameter {}", trig_function.param()))?;
                trig_value *= values.get(trig_function.kind());
            }
            sum = sum.add(coefficient.mul_real(trig_value));
        }
        if sum.norm_sqr() != 0.0 {
            out.insert_or_add(term.operators, sum);
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "tests/gc_symbolic_dooming_reference.rs"]
mod dooming_reference;
#[cfg(test)]
use dooming_reference::term_is_doomed_gc;

#[cfg(test)]
#[path = "tests/gc_symbolic_test_support.rs"]
mod test_support;
#[cfg(test)]
pub(crate) use test_support::{
    filter_empty_ops, prop_terms_from_op_strings, propagate_terms_gc,
    propagate_terms_with_truncation_gc,
};

#[cfg(test)]
#[path = "tests/gc_symbolic.rs"]
mod tests;
