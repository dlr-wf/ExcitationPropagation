//! Hamiltonian construction helpers used by tests.

use num_complex::Complex;
use numpy::ndarray::{ArrayView2, ArrayView4};

use super::from_raw_terms_gn;
use crate::basis::gn::numeric::NumericTermsGn;
use crate::coefficient::Coeff;
use crate::hamiltonian::{Integrals, hamiltonian_raw_terms};

/// Build [`NumericTermsGn`] terms directly from one- and two-electron integrals.
/// The arrays have shapes `(n, n)` and `(n, n, n, n)` over `n` spatial orbitals.
/// `two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂`, equal to `(ps|qr)`.
/// Indices `p,s` share one electron coordinate and spin label, and `q,r` share the other.
/// Set `n_spin_orbitals` to `2*n` with spin 0 before spin 1, within the chosen bit-string word count.
pub(crate) fn from_integrals_gn<C: Coeff, const W: usize>(
    h_pq: &ArrayView2<Complex<f64>>,
    h_pqrs: &ArrayView4<Complex<f64>>,
    n_spin_orbitals: usize,
) -> NumericTermsGn<C, W> {
    // Build the real and imaginary Hamiltonian contributions before basis conversion.
    let raw = hamiltonian_raw_terms(&Integrals::Restricted {
        h_pq: h_pq.view(),
        h_pqrs: h_pqrs.view(),
    });
    from_raw_terms_gn(raw, n_spin_orbitals)
}
