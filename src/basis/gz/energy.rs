//! Hartree-Fock energy evaluation for the minimal G/Z (parity) basis.

use crate::basis::gz::numeric::NumericTermsGz;
use crate::coefficient::Coeff;
use crate::energy::sum_hash_partitions;

/// Return the reference energy and the sum of absolute electronic term contributions.
/// `mo_occ` contains 0.0 or 1.0 for each spin orbital in the terms' spin-block order, and `core_constant` is added to the energy.
/// Panics if an operator index is outside `mo_occ`.
/// The absolute sum excludes `core_constant` and terms with zero reference expectation.
pub(crate) fn numeric_hf_energy_with_cancellation_gz<C: Coeff, const W: usize>(
    terms: &NumericTermsGz<C, W>,
    mo_occ: &[f64],
    core_constant: f64,
) -> (f64, f64) {
    // Sum each hash partition independently, counting only terms with nonzero expectation.
    sum_hash_partitions(
        &terms.hash_partitions,
        core_constant,
        |hash_partition, accumulator| {
            for (op, coeff) in hash_partition.iter() {
                if op.has_g() {
                    continue;
                }
                let operator_expectation: f64 =
                    op.z.0.iter_bits().map(|i| 1.0 - 2.0 * mo_occ[i]).product();
                let x = coeff.re() * operator_expectation;
                accumulator.add(x);
            }
        },
    )
}

#[cfg(test)]
#[path = "tests/energy_test_support.rs"]
mod test_support;
#[cfg(test)]
pub(crate) use test_support::numeric_hf_energy_gz;

#[cfg(test)]
#[path = "tests/energy.rs"]
mod tests;
