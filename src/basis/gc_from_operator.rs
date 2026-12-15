//! Encode explicit Hamiltonian contributions as ternary or quinary terms.

use crate::basis::Basis;
use crate::basis::gc_term_tables::SymbolicTermsGc;
use crate::coefficient::Coeff;
use crate::hamiltonian::{Integrals, hamiltonian_raw_terms};
use crate::operator::{Operator, OperatorStringWithCoeff};
use num_complex::Complex;
use numpy::ndarray::{ArrayView2, ArrayView4};

/// Build symbolic Hamiltonian operator strings in the selected GC storage basis.
/// The arrays have shapes `(n, n)` and `(n, n, n, n)` over `n` spatial orbitals and `2*n` spin orbitals.
/// `two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂`, equal to `(ps|qr)`.
/// Indices `p,s` share one electron coordinate and spin label, and `q,r` share the other.
pub(crate) fn from_integrals_gc<C: Coeff, const W: usize>(
    h_pq: &ArrayView2<Complex<f64>>,
    h_pqrs: &ArrayView4<Complex<f64>>,
    basis: crate::basis::Basis,
) -> SymbolicTermsGc<C, W> {
    from_raw_terms_gc(
        hamiltonian_raw_terms(&Integrals::Restricted {
            h_pq: h_pq.view(),
            h_pqrs: h_pqrs.view(),
        }),
        basis,
    )
}

/// Select the concrete basis constructor for explicit Hamiltonian contributions.
pub(crate) fn from_raw_terms_gc<C: Coeff, const W: usize>(
    terms: Vec<OperatorStringWithCoeff>,
    basis: crate::basis::Basis,
) -> SymbolicTermsGc<C, W> {
    // Select the representation before assembling concrete terms.
    match basis {
        crate::basis::Basis::Quinary => crate::basis::quinary::from_operator::from_raw_terms(terms),
        _ => crate::basis::ternary::from_operator::from_raw_terms(terms),
    }
}

/// Canonicalize raw Hamiltonian terms and merge them in the selected GC storage.
pub(super) fn encode_raw_terms<C: Coeff, const W: usize>(
    terms_wo_trig: Vec<OperatorStringWithCoeff>,
    basis: crate::basis::Basis,
) -> SymbolicTermsGc<C, W> {
    // Canonicalize each raw contribution and combine equal operator strings.
    let mut result = SymbolicTermsGc::<C, W>::from_constant_strings_with_basis(
        terms_wo_trig
            .into_iter()
            .map(|x| (x.ops, C::from_complex(x.coeff))),
        basis,
    );
    result.remove_zeros();
    result
}

#[cfg(test)]
#[path = "tests/gc_hamiltonian_test_support.rs"]
mod test_support;
#[cfg(test)]
pub(crate) use test_support::from_integrals_ternary_gc;

#[cfg(test)]
#[path = "tests/gc_hamiltonian.rs"]
mod tests;

/// Canonicalize constant operator strings and merge them in the selected GC storage.
pub(crate) fn prop_terms_from_op_strings_with_basis<C: Coeff, const W: usize>(
    strings: impl IntoIterator<Item = (Vec<Operator>, C)>,
    basis: Basis,
) -> SymbolicTermsGc<C, W> {
    SymbolicTermsGc::<C, W>::from_constant_strings_with_basis(strings, basis)
}
