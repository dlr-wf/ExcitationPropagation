//! Energy helpers used by tests.

use super::numeric_hf_energy_with_cancellation_gz;
use crate::basis::gz::numeric::NumericTermsGz;
use crate::coefficient::Coeff;

/// Evaluate the real reference expectation from [`NumericTermsGz`] and add `core_constant`.
/// `mo_occ` contains 0.0 or 1.0 for each spin orbital in the terms' spin-block order.
/// Panics if an operator index is outside `mo_occ`.
pub(crate) fn numeric_hf_energy_gz<C: Coeff, const W: usize>(
    terms: &NumericTermsGz<C, W>,
    mo_occ: &[f64],
    core_constant: f64,
) -> f64 {
    numeric_hf_energy_with_cancellation_gz(terms, mo_occ, core_constant).0
}
