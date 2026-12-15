//! Symbolic propagation in the ternary basis.

use crate::basis::gc_symbolic::merge_pending_contributions;
use crate::basis::gc_term_tables::SymbolicTermsStorageGc;
use crate::basis::ternary::operator_table::OperatorTable;
use crate::ci::space::CiView;
use crate::coefficient::Coeff;
use crate::operator::GOperator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::trig::EvolutionMode;

use crate::basis::gc_operator_strings::SymbolicOperatorStrings;
use crate::basis::gc_term_tables::{PendingTerm, SymbolicTermGc};
use crate::basis::gc_truncation::TruncationModeGc;
use crate::trig::TrigFunction;
use crate::truncation::CoefficientTruncationMode;
use crate::truncation::DoomMode;
use rayon::prelude::*;

/// Symbolic ternary terms with a fixed operator-string representation.
#[derive(Clone, Debug)]
pub(crate) struct SymbolicTermsTernary<C: Coeff, const W: usize = 2>(
    pub(crate) SymbolicTermsStorageGc<C, OperatorTable<W>, W>,
);

/// Truncate symbolic ternary terms ruled out by `future` and `occupied_orbitals`.
/// If `ci_view` is provided, also truncate terms ruled out by its determinants.
fn truncate_doomed_terms<C: Coeff, const W: usize>(
    terms: &mut SymbolicTermsStorageGc<C, OperatorTable<W>, W>,
    future: &[GOperator<SpinOrbitalBitString<W>>],
    occupied_orbitals: &[i64],
    ci_view: Option<&CiView<'_, W>>,
) {
    use crate::basis::gc_ci::{
        CiDoomingCacheGc, g_operators_key_gc, term_is_doomed_ci_from_saved_results_gc,
    };
    use crate::basis::gc_truncation::{DoomingIndexSetsGc, term_is_doomed_gc};
    use crate::basis::ternary::string::TernaryString;

    // Prepare the index sets for the checks.
    let occupied: Vec<u16> = occupied_orbitals
        .iter()
        .map(|&index| index as u16)
        .collect();
    let dooming_index_sets = DoomingIndexSetsGc::<W>::build(Some(future), Some(&occupied)).unwrap();
    let operator_strings = &terms.ops;
    let operator_string_of_term = |term: &SymbolicTermGc<C>| -> TernaryString<W> {
        operator_strings.compact_operators(term.ops_id).collect()
    };

    // With CI dooming, search the G operators of each distinct string kept by structural dooming once.
    let mut saved_ci_results = CiDoomingCacheGc::<W>::default();
    if let Some(ci_view) = ci_view {
        saved_ci_results.add_g_operator_witnesses(
            terms.terms.par_iter().filter_map(|term| {
                let ops = operator_string_of_term(term);
                (!term_is_doomed_gc(&ops, &dooming_index_sets)).then(|| g_operators_key_gc(&ops))
            }),
            ci_view,
        );
    }

    // Decide for each term in parallel, then truncate the terms ruled out by the checks.
    let keep_by_term: Vec<bool> = terms
        .terms
        .par_iter()
        .map(|term| {
            let ops = operator_string_of_term(term);
            !term_is_doomed_gc(&ops, &dooming_index_sets)
                && ci_view.is_none_or(|ci_view| {
                    !term_is_doomed_ci_from_saved_results_gc(&ops, ci_view, &saved_ci_results)
                })
        })
        .collect();
    let mut keep_by_term = keep_by_term.into_iter();
    terms
        .terms
        .retain(|_| keep_by_term.next().expect("one decision per term"));
}

/// Generate compact ternary branches and attach their trig expressions without evaluating angles.
fn propagate_single_term_through_exc<C: Coeff, const W: usize>(
    term: &SymbolicTermGc<C>,
    ops_table: &SymbolicOperatorStrings<OperatorTable<W>, W>,
    exc: &GOperator<crate::basis::gc_operators::SpinOrbitalBitString<W>>,
    param_idx: u16,
    coeff_truncation: CoefficientTruncationMode,
    truncation: TruncationModeGc,
    evolution_mode: EvolutionMode,
) -> Vec<PendingTerm<C, crate::basis::ternary::string::TernaryString<W>>> {
    // Resolve shared operator IDs directly into compact ternary operators.
    let obs: crate::basis::ternary::string::TernaryString<W> =
        ops_table.compact_operators(term.ops_id).collect();
    let mut pending = Vec::new();

    // Generate each branch with its prefactor and unevaluated trig_function.
    crate::basis::ternary::propagation_core::propagate_operator_string_ternary(
        &obs,
        exc,
        evolution_mode,
        &mut |kind, prefactor, operators| {
            // Apply the symbolic branch-zero threshold and selected weight truncation.
            if prefactor.norm_sqr() < 1e-10 || truncation.is_term_truncated(&operators) {
                return;
            }

            // Apply coefficient truncation to each new symbolic prefactor before merging.
            let prefactor = evolution_mode.branch_prefactor(kind, prefactor);
            C::validate_prefactor(prefactor);
            let trig = TrigFunction::new(kind, param_idx);
            let expression_contributions: Vec<_> = term
                .coeffs
                .iter()
                .zip(&term.trig_leaves)
                .filter_map(|(coefficient, &leaf)| {
                    let coefficient = coefficient.mul_prefactor(prefactor);
                    (!coeff_truncation.is_branch_truncated(&operators, coefficient.norm_sqr()))
                        .then_some((leaf, trig, coefficient))
                })
                .collect();

            // Save complete compact strings only for branches with coefficients.
            if !expression_contributions.is_empty() {
                pending.push(PendingTerm {
                    ops: operators,
                    expression_contributions,
                });
            }
        },
    );
    pending
}

/// Propagate symbolic terms through an excitation, truncating new prefactors before merging.
/// Use `evolution_mode` to select the branch formulas and save the function choice for `param_idx`.
pub(crate) fn propagate_terms_through_exc<C: Coeff, const W: usize>(
    terms: &mut SymbolicTermsTernary<C, W>,
    exc: GOperator<crate::basis::gc_operators::SpinOrbitalBitString<W>>,
    param_idx: u16,
    coeff_truncation: CoefficientTruncationMode,
    future_generators: Option<&[GOperator<SpinOrbitalBitString<W>>]>,
    occupied_orbitals: Option<&[i64]>,
    ci_view: Option<CiView<'_, W>>,
    doom: DoomMode,
    truncation: TruncationModeGc,
    evolution_mode: EvolutionMode,
) -> Result<(), &'static str> {
    // Read the input operator table without changing it while workers generate branches.
    let merged = &mut terms.0;
    let ops_table = &merged.ops;

    // Generate new trig-expression contributions independently for each input term.
    let pending = merged
        .terms
        .par_iter()
        .filter(|term| {
            evolution_mode == EvolutionMode::ImaginaryTime
                || ops_table.compact_operators(term.ops_id).next().is_some()
        })
        .flat_map(|term| {
            propagate_single_term_through_exc(
                term,
                ops_table,
                &exc,
                param_idx,
                coeff_truncation,
                truncation,
                evolution_mode,
            )
        })
        .collect();

    // Merge matching operator strings and expression contributions.
    merged.trig.set_parameter_mode(param_idx, evolution_mode)?;
    merge_pending_contributions(merged, pending);

    // Apply dooming to all terms when a dooming mode is selected.
    if doom != DoomMode::Off {
        truncate_doomed_terms(
            merged,
            future_generators.unwrap_or_default(),
            occupied_orbitals.unwrap_or_default(),
            ci_view.as_ref(),
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "tests/symbolic_branches.rs"]
pub(crate) mod test_branches;
