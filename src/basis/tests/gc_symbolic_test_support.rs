//! Symbolic propagation helpers used by tests.

use num_complex::Complex;

use crate::basis::Basis;
use crate::basis::gc_from_operator::prop_terms_from_op_strings_with_basis;
use crate::basis::gc_term_tables::SymbolicTermsGc;
use crate::coefficient::Coeff;
use crate::operator::Operator;
use crate::truncation::CoefficientTruncationMode;

/// Apply the scalar values of empty G and C operators to the prefactor, returning None for a zero result.
pub(crate) fn filter_empty_ops(
    mut coeff: Complex<f64>,
    ops: Vec<Operator>,
) -> Option<(Complex<f64>, Vec<Operator>)> {
    let mut result_ops: Vec<Operator> = Vec::new();
    for op in ops {
        if op.lower().is_empty() && op.upper().is_empty() {
            if op.sign() == 1 {
                coeff *= 2.0; // identity acts as prefactor 2
            } else {
                return None; // C- of nothing = 0
            }
        } else {
            result_ops.push(op);
        }
    }
    if coeff.norm_sqr() == 0.0 {
        return None;
    }
    Some((coeff, result_ops))
}

/// Canonicalize input operator strings and merge matching constant symbolic terms.
pub(crate) fn prop_terms_from_op_strings<C: Coeff>(
    strings: impl IntoIterator<Item = (Vec<Operator>, C)>,
) -> SymbolicTermsGc<C> {
    prop_terms_from_op_strings_with_basis::<_, 2>(strings, Basis::Ternary)
}

/// Propagate all terms through one excitation operator, interning the results into the shared trig
/// trie / operator table and folding them into `merged`.
#[cfg(test)]
pub(crate) fn propagate_terms_gc<C: Coeff>(
    merged: SymbolicTermsGc<C>,
    exc: Operator,
    param_idx: u16,
    coeff_truncation: CoefficientTruncationMode,
    basis: Basis,
) -> SymbolicTermsGc<C> {
    propagate_terms_with_truncation_gc(
        merged,
        exc,
        param_idx,
        coeff_truncation,
        basis,
        crate::basis::gc_truncation::TruncationModeGc::NoTruncation,
    )
}

/// Select concrete symbolic G/C terms before entering the propagation procedure.
pub(crate) fn propagate_terms_with_truncation_gc<C: Coeff>(
    mut merged: SymbolicTermsGc<C>,
    exc: Operator,
    param_idx: u16,
    coeff_truncation: CoefficientTruncationMode,
    basis: Basis,
    truncation: crate::basis::gc_truncation::TruncationModeGc,
) -> SymbolicTermsGc<C> {
    let exc = exc.to_g_operator();
    if basis == Basis::Quinary && merged.basis() != basis {
        merged = crate::basis::quinary::algebra::reduce_prop_terms(&merged, 0.0);
    } else {
        merged = merged.to_basis(basis);
    }
    match &mut merged {
        SymbolicTermsGc::Ternary(typed) => {
            crate::basis::ternary::symbolic::propagate_terms_through_exc(
                typed,
                exc,
                param_idx,
                coeff_truncation,
                None,
                None,
                None,
                crate::truncation::DoomMode::Off,
                truncation,
                crate::trig::EvolutionMode::Unitary,
            )
        }
        SymbolicTermsGc::Quinary(typed) => {
            crate::basis::quinary::symbolic::propagate_terms_through_exc(
                typed,
                exc,
                param_idx,
                coeff_truncation,
                None,
                None,
                None,
                crate::truncation::DoomMode::Off,
                truncation,
                crate::trig::EvolutionMode::Unitary,
            )
        }
    }
    .expect("validated symbolic GC propagation");
    merged
}
