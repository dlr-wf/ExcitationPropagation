//! Reference energy evaluation for ternary terms.

use super::numeric::NumericTermsTernary;
use crate::basis::gc_energy::eval_c_operator;
use crate::basis::gc_operator_strings::OperatorStringStorage;
use crate::basis::gc_operators::GcOperator;
use crate::coefficient::Coeff;

/// Sum reference energy contributions and their absolute values, adding the core constant.
/// Occupations contain 0.0 or 1.0 for each spin orbital.
pub(crate) fn numeric_hf_energy_with_cancellation<C: Coeff, const W: usize>(
    terms: &NumericTermsTernary<C, W>,
    mo_occ: &[f64],
    core_constant: f64,
) -> (f64, f64) {
    // Sum hash partitions independently and add the core constant to the energy.
    crate::energy::sum_hash_partitions(
        &terms.hash_partitions,
        core_constant,
        |hash_partition, accumulator| {
            'terms: for term in &hash_partition.terms {
                // Resolve the operator IDs and skip strings containing a G operator.
                let mut operator_expectation = 1.0;
                for op in terms.operators.iter(&term.ops) {
                    match op {
                        GcOperator::G(_) => continue 'terms,
                        GcOperator::C(c) => {
                            operator_expectation *= eval_c_operator(&c, mo_occ);
                        }
                    }
                }

                // Add the coefficient-weighted expectation to both contribution sums.
                accumulator.add(term.coeff.re() * operator_expectation);
            }
        },
    )
}
