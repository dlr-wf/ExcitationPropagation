use crate::basis::gn::numeric::NumericTermsGn;
use crate::coefficient::Coeff;
use crate::energy::sum_hash_partitions;

/// Return the reference energy and the sum of absolute electronic term contributions.
/// `mo_occ` contains 0.0 or 1.0 for each spin orbital in the terms' spin-block order, and `core_constant` is added to the energy.
/// Panics if an operator index is outside `mo_occ`.
/// The absolute sum excludes `core_constant` and terms with zero reference expectation.
pub(crate) fn numeric_hf_energy_with_cancellation_gn<C: Coeff, const W: usize>(
    terms: &NumericTermsGn<C, W>,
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
                let operator_expectation: f64 = op.n.0.iter_bits().map(|i| mo_occ[i]).product();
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
pub(crate) use test_support::numeric_hf_energy_gn;

#[cfg(test)]
#[path = "tests/energy.rs"]
mod tests;
