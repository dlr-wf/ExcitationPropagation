//! Reference symbolic propagation used for quinary tests.

use crate::basis::gc_operator_strings::{DirectOperatorStrings, SymbolicOperatorStrings};
use crate::basis::gc_symbolic::merge_pending_contributions;
use crate::basis::gc_term_tables::{PendingTerm, SymbolicTermGc, SymbolicTermsStorageGc};
use crate::basis::gc_truncation::TruncationModeGc;
use crate::basis::quinary::propagation_core::propagate_operator_string_quinary;
use crate::basis::quinary::string::QuinaryString;
use crate::ci::space::CiView;
use crate::coefficient::Coeff;
use crate::operator::GOperator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::trig::TrigFunction;
use crate::truncation::{CoefficientTruncationMode, DoomMode};
use rayon::prelude::*;

/// Symbolic quinary terms with a fixed operator-string representation.
#[derive(Clone, Debug)]
pub(crate) struct ReferenceSymbolicTermsQuinary<C: Coeff>(
    pub(crate) SymbolicTermsStorageGc<C, DirectOperatorStrings>,
);

/// Truncate reference terms ruled out by future generators, occupations, or CI determinants.
fn truncate_doomed_terms<C: Coeff>(
    terms: &mut SymbolicTermsStorageGc<C, DirectOperatorStrings>,
    future: &[GOperator<SpinOrbitalBitString<2>>],
    occupied_orbitals: &[i64],
    ci: Option<&CiView<'_, 2>>,
) {
    use crate::basis::gc_ci::{CiDoomingCacheGc, term_is_doomed_ci_gc};
    use crate::basis::gc_truncation::{DoomingIndexSetsGc, term_is_doomed_gc};

    // Prepare the index sets and determinant cache for the checks.
    let occupied: Vec<u16> = occupied_orbitals
        .iter()
        .map(|&index| index as u16)
        .collect();
    let index_sets = DoomingIndexSetsGc::build(Some(future), Some(&occupied)).unwrap();
    let mut memo = CiDoomingCacheGc::default();

    // Check the quinary string for each reference term.
    terms.terms.retain(|term| {
        let ops = terms.ops.get_quinary(term.ops_id);
        !term_is_doomed_gc(&ops, &index_sets)
            && ci.is_none_or(|view| !term_is_doomed_ci_gc(&ops, view, &mut memo))
    });
}

/// Produce reduced symbolic propagation branches for one quinary term.
fn propagate_single_term_through_exc<C: Coeff>(
    term: &SymbolicTermGc<C>,
    ops_table: &SymbolicOperatorStrings<DirectOperatorStrings>,
    exc: &GOperator<crate::basis::gc_operators::SpinOrbitalBitString>,
    param_idx: u16,
    coeff_truncation: CoefficientTruncationMode,
    truncation: TruncationModeGc,
) -> Vec<PendingTerm<C, QuinaryString>> {
    // Generate reduced operator branches and attach the new trig_function to each expression.
    let mut pending = Vec::new();
    propagate_operator_string_quinary(
        ops_table.get_quinary(term.ops_id),
        exc,
        crate::trig::EvolutionMode::Unitary,
        &mut |kind, prefactor, string| {
            // Apply weight truncation to the reduced branch when selected.
            if truncation.is_term_truncated(&string) {
                return;
            }
            // Validate real coefficients and record the angle dependence without evaluating it.
            C::validate_prefactor(prefactor);
            let trig = TrigFunction::new(kind, param_idx);
            // Apply coefficient truncation to each new expression prefactor before merging.
            let expression_contributions: Vec<_> = term
                .coeffs
                .iter()
                .zip(&term.trig_leaves)
                .filter_map(|(coeff, &leaf)| {
                    let coeff = coeff.mul_prefactor(prefactor);
                    (!coeff_truncation.is_branch_truncated(&string, coeff.norm_sqr()))
                        .then_some((leaf, trig, coeff))
                })
                .collect();
            if !expression_contributions.is_empty() {
                pending.push(PendingTerm {
                    ops: string,
                    expression_contributions,
                });
            }
        },
    );
    pending
}

/// Propagate symbolic terms through an excitation, truncating new prefactors before merging.
pub(crate) fn propagate_reference_terms<C: Coeff>(
    terms: &mut ReferenceSymbolicTermsQuinary<C>,
    exc: GOperator<crate::basis::gc_operators::SpinOrbitalBitString>,
    param_idx: u16,
    coeff_truncation: CoefficientTruncationMode,
    future_generators: Option<&[GOperator<SpinOrbitalBitString<2>>]>,
    occupied_orbitals: Option<&[i64]>,
    ci: Option<CiView<'_, 2>>,
    doom: DoomMode,
    truncation: TruncationModeGc,
) -> Result<(), &'static str> {
    // Read the input operator table without changing it while workers generate branches.
    let merged = &mut terms.0;
    let ops_table = &merged.ops;

    // Generate new trig-expression contributions independently for each input term.
    let pending = merged
        .terms
        .par_iter()
        .filter(|term| {
            ops_table
                .get_quinary(term.ops_id)
                .operators()
                .next()
                .is_some()
        })
        .flat_map(|term| {
            propagate_single_term_through_exc(
                term,
                ops_table,
                &exc,
                param_idx,
                coeff_truncation,
                truncation,
            )
        })
        .collect();

    // Merge matching operator strings and expression contributions.
    merge_pending_contributions(merged, pending);

    // Apply dooming to all terms when a dooming mode is selected.
    if doom != DoomMode::Off {
        truncate_doomed_terms(
            merged,
            future_generators.unwrap_or_default(),
            occupied_orbitals.unwrap_or_default(),
            ci.as_ref(),
        );
    }
    Ok(())
}
