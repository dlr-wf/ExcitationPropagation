//! Hamiltonian construction helpers used by tests.

use num_complex::Complex;
use numpy::ndarray::{ArrayView2, ArrayView4};

use super::from_integrals_gc;
use crate::basis::gc_term_tables::SymbolicTermsGc;
use crate::coefficient::Coeff;

/// Build Ternary symbolic Hamiltonian terms from one- and two-electron integrals.
pub(crate) fn from_integrals_ternary_gc<C: Coeff>(
    h_pq: &ArrayView2<Complex<f64>>,
    h_pqrs: &ArrayView4<Complex<f64>>,
) -> SymbolicTermsGc<C> {
    from_integrals_gc(h_pq, h_pqrs, crate::basis::Basis::Ternary)
}
