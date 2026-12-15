//! Propagation of operator strings through excitation operators.

use crate::basis::gc_truncation::TruncationModeGc;
use crate::ci::space::CiView;
use crate::operator::{GOperator, Operator};
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::truncation::CoefficientTruncationMode;

use crate::coefficient::Coeff;

use crate::basis::Basis;
use crate::basis::gc_term_tables::NumericTermsGc;
use crate::truncation::DoomMode;

#[cfg(test)]
#[path = "gc_reference.rs"]
mod reference;
#[cfg(test)]
use reference::prop_operator_string;

use crate::basis::ternary::propagation_core::propagate_operator_string_ternary;

pub(crate) use crate::basis::gc_ci::*;
pub(crate) use crate::basis::gc_truncation::*;

/// Propagate numeric terms in place, merging operator strings from propagation branches.
/// Each propagation branch first passes weight truncation by `truncation`, then dooming by `doom`, then coefficient truncation by `coeff_truncation`.
pub(crate) fn propagate_terms_gc<C: Coeff>(
    merged: NumericTermsGc<C>,
    exc: Operator,
    param_value: f64,
    coeff_truncation: CoefficientTruncationMode,
    future_generators: Option<&[GOperator<SpinOrbitalBitString<2>>]>,
    occupied_orbitals: Option<&[u16]>,
    ci: Option<CiView<'_, 2>>,
    ci_coeff: Option<CiView<'_, 2>>,
    basis: Basis,
    doom: DoomMode,
    truncation: TruncationModeGc,
) -> NumericTermsGc<C> {
    let exc = exc.to_g_operator();
    let occupied: Option<Vec<i64>> =
        occupied_orbitals.map(|indices| indices.iter().map(|&index| index as i64).collect());
    match merged.into_basis(basis) {
        NumericTermsGc::Ternary(terms) => {
            NumericTermsGc::Ternary(crate::basis::ternary::numeric::propagate_terms_through_exc(
                terms,
                exc,
                param_value,
                coeff_truncation,
                future_generators,
                occupied.as_deref(),
                ci.or(ci_coeff),
                doom,
                truncation,
                crate::trig::EvolutionMode::Unitary,
            ))
        }
        NumericTermsGc::Quinary(terms) => {
            NumericTermsGc::Quinary(crate::basis::quinary::numeric::propagate_terms_through_exc(
                terms,
                exc,
                param_value,
                coeff_truncation,
                future_generators,
                occupied.as_deref(),
                ci.or(ci_coeff),
                doom,
                truncation,
                crate::trig::EvolutionMode::Unitary,
            ))
        }
    }
}

#[cfg(test)]
#[path = "gc_bits_diff_tests.rs"]
mod bits_diff_tests;

#[cfg(test)]
#[path = "gc_majorana_weight_paired_tests.rs"]
mod majorana_weight_paired_tests;

#[cfg(test)]
#[path = "gc_coeff_truncation_tests.rs"]
mod gc_coeff_truncation_tests;

#[cfg(test)]
#[path = "gc_ci_doom_tests.rs"]
mod ci_doom_tests;
