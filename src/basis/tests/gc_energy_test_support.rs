//! Energy helpers used by tests.

use super::numeric_hf_energy_with_cancellation_gc;
use crate::basis::gc_term_tables::NumericTermsGc;
use crate::coefficient::Coeff;

/// Evaluate ⟨Φ₀|H|Φ₀⟩ directly from a `NumericTermsGc`, without converting back to `SymbolicTermsGc`.
pub(crate) fn numeric_hf_energy_gc<C: Coeff>(
    terms: &NumericTermsGc<C>,
    mo_occ: &[f64],
    core_constant: f64,
) -> f64 {
    numeric_hf_energy_with_cancellation_gc(terms, mo_occ, core_constant).0
}
