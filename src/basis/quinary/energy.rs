//! Reference energy evaluation for quinary terms.

use super::numeric::NumericTermsQuinary;
use crate::basis::gc_energy::eval_c_operator;
use crate::coefficient::Coeff;

/// Sum reference energy contributions and their absolute values, adding the core constant.
/// Occupations contain 0.0 or 1.0 for each spin orbital.
pub(crate) fn numeric_hf_energy_with_cancellation<C: Coeff, const W: usize>(
    terms: &NumericTermsQuinary<C, W>,
    mo_occ: &[f64],
    core_constant: f64,
) -> (f64, f64) {
    // Sum hash partitions independently and add the core constant to the energy.
    crate::energy::sum_hash_partitions(
        &terms.hash_partitions,
        core_constant,
        |hash_partition, accumulator| {
            for (ops, coefficient) in hash_partition.iter() {
                // A quinary string containing a G operator has zero reference expectation.
                if ops.g_operator().is_some() {
                    continue;
                }

                // Evaluate the single C operator, using 1.0 for the identity string.
                let operator_expectation = ops
                    .c_operator()
                    .map_or(1.0, |c| eval_c_operator(&c, mo_occ));

                // Add the coefficient-weighted expectation to both contribution sums.
                accumulator.add(coefficient.re() * operator_expectation);
            }
        },
    )
}
