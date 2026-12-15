//! Numeric propagation in the quinary basis.

use crate::basis::quinary::propagation_core::propagate_operator_string_quinary;
use crate::basis::quinary::string::QuinaryString;
use crate::ci::space::CiView;
use crate::coefficient::Coeff;
use crate::operator::GOperator;
use crate::trig::EvolutionMode;
use crate::trig::{TrigFunctionValues, TrigKind};

use crate::basis::gc_ci::*;
use crate::basis::gc_operators::{GcOperator, SpinOrbitalBitString};
use crate::basis::gc_term_tables::NumericTermGc;
use crate::basis::gc_truncation::TruncationModeGc;
use crate::basis::gc_truncation::*;
use crate::hash_partition::HashPartitionedTerms;
use crate::truncation::CoefficientTruncationMode;
use crate::truncation::DoomMode;
use num_complex::Complex;
use rayon::prelude::*;

/// Numeric quinary terms with their fixed operator-string representation.
#[derive(Clone, Debug)]
pub(crate) struct NumericTermsQuinary<C: Coeff, const W: usize = 2>(
    pub(crate) HashPartitionedTerms<QuinaryString<W>, C>,
);

impl<C: Coeff, const W: usize> NumericTermsQuinary<C, W> {
    /// Create empty numeric terms in the quinary basis.
    pub(crate) fn empty() -> Self {
        Self(HashPartitionedTerms::empty(64 * W))
    }

    /// Encode `ops` as a complete quinary string and add `coeff` to its coefficient.
    pub(crate) fn insert_or_add(
        &mut self,
        ops: impl IntoIterator<Item = GcOperator<SpinOrbitalBitString<W>>>,
        coeff: C,
    ) {
        self.0
            .insert_or_add(QuinaryString::<W>::from_operators(ops), coeff);
    }

    /// Copy numeric terms into ordered G and C operator sequences.
    pub(crate) fn all_terms(&self) -> impl Iterator<Item = NumericTermGc<C, W>> {
        self.hash_partitions
            .iter()
            .flat_map(|partition| partition.iter())
            .map(|(ops, coeff)| NumericTermGc {
                ops: ops.operators().collect(),
                coeff: *coeff,
            })
    }
}

impl<C: Coeff, const W: usize> std::ops::Deref for NumericTermsQuinary<C, W> {
    type Target = HashPartitionedTerms<QuinaryString<W>, C>;
    /// Borrow the shared dense hash partitions and number of spin orbitals.
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<C: Coeff, const W: usize> std::ops::DerefMut for NumericTermsQuinary<C, W> {
    /// Borrow mutable dense hash partitions and number of spin orbitals.
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Propagate `ops` through `exc` using `trig_values`, passing surviving branches to `insert_branch`.
/// Multiply each branch prefactor and trig_function value by `source_coefficient`.
/// Apply weight, dooming, and coefficient truncation before passing a branch.
fn propagate_single_term_through_exc<C: Coeff, const W: usize>(
    ops: QuinaryString<W>,
    source_coefficient: C,
    exc: &GOperator<crate::basis::gc_operators::SpinOrbitalBitString<W>>,
    trig_values: TrigFunctionValues,
    coeff_truncation: CoefficientTruncationMode,
    dooming_index_sets: Option<&DoomingIndexSetsGc<W>>,
    ci_view: Option<&CiView<'_, W>>,
    ci_dooming_cache: &mut CiDoomingCacheGc<W>,
    truncation: TruncationModeGc,
    insert_branch: &mut impl FnMut(QuinaryString<W>, C),
    evolution_mode: EvolutionMode,
) {
    // Check each propagation branch before passing it to the caller.
    let mut process_branch = |trig_kind: TrigKind, coeff: Complex<f64>, ops: QuinaryString<W>| {
        // Apply weight truncation if selected.
        if truncation.is_term_truncated(&ops) {
            return;
        }

        // Calculate the branch coefficient from the input coefficient, prefactor, and trig_function.
        let coeff = evolution_mode.branch_prefactor(trig_kind, coeff);
        C::validate_prefactor(coeff);
        let trig_value = trig_values.get(trig_kind);
        let new_coeff = source_coefficient.mul_prefactor(coeff).mul_real(trig_value);

        // Apply coefficient truncation to the calculated branch coefficient.
        if coeff_truncation.is_branch_truncated(&ops, new_coeff.norm_sqr()) {
            return;
        }

        // Apply dooming when its index sets are provided.
        if dooming_index_sets
            .is_some_and(|dooming_index_sets| term_is_doomed_gc(&ops, dooming_index_sets))
        {
            return;
        }

        // Apply CI-dooming when ci_view is provided.
        if ci_view.is_some_and(|ci_view| term_is_doomed_ci_gc(&ops, ci_view, ci_dooming_cache)) {
            return;
        }

        // Pass the surviving branch to the caller.
        insert_branch(ops, new_coeff);
    };

    // Generate the operator branches and check each one through process_branch.
    propagate_operator_string_quinary(ops, exc, evolution_mode, &mut process_branch);
}

/// Propagate numeric quinary strings through `exc` at `param_value`.
/// Apply coefficient and weight truncation, plus the selected structural or CI dooming rules.
/// Use `evolution_mode` to select the branch formulas and evaluate the corresponding trig_functions.
pub(crate) fn propagate_terms_through_exc<C: Coeff, const W: usize>(
    merged: NumericTermsQuinary<C, W>,
    exc: GOperator<crate::basis::gc_operators::SpinOrbitalBitString<W>>,
    param_value: f64,
    coeff_truncation: CoefficientTruncationMode,
    future_generators: Option<&[GOperator<SpinOrbitalBitString<W>>]>,
    occupied_orbitals: Option<&[i64]>,
    ci_view: Option<CiView<'_, W>>,
    doom: DoomMode,
    truncation: TruncationModeGc,
    evolution_mode: EvolutionMode,
) -> NumericTermsQuinary<C, W> {
    // Evaluate the trig_functions shared by all propagation branches.
    let trig_values = TrigFunctionValues::for_mode(param_value, evolution_mode);

    // Prepare the input terms and reference data for this propagation step.
    let mut merged = merged.0;
    let occupied: Option<Vec<u16>> =
        occupied_orbitals.map(|indices| indices.iter().map(|&index| index as u16).collect());

    // Construct dooming index sets only when a dooming mode is selected.
    let dooming_index_sets = if matches!(
        doom,
        DoomMode::Dooming | DoomMode::CIDooming | DoomMode::CIDoomingCoeff
    ) {
        DoomingIndexSetsGc::<W>::build(future_generators, occupied.as_deref())
    } else {
        None
    };

    // Snapshot source term positions and coefficients before merging new branches.
    let source_terms = merged.source_snapshot();
    let source_count = source_terms.len();

    // Bound each source chunk and distribute its batches to workers.
    let chunk_size = crate::execution::propagation_chunk_size();

    // Propagate chunks with worker-local terms and CI caches.
    // Keep the G witnesses found by all workers for the check of all terms below.
    let mut saved_ci_results = CiDoomingCacheGc::<W>::default();
    for chunk_start in (0..source_count).step_by(chunk_size) {
        let chunk_end = (chunk_start + chunk_size).min(source_count);

        let (locals, ci_dooming_caches): (Vec<_>, Vec<_>) = crate::execution::run_workers(
            chunk_start,
            chunk_end,
            crate::execution::BATCH,
            || {
                (
                    NumericTermsQuinary::<C, W>::empty().0,
                    CiDoomingCacheGc::<W>::default(),
                )
            },
            |state, range| {
                let (local, ci_dooming_cache) = state;
                for source_index in range {
                    let (ops, source_coefficient) = merged.source_term(&source_terms, source_index);
                    if evolution_mode == EvolutionMode::Unitary && ops.operators().next().is_none()
                    {
                        continue;
                    }
                    propagate_single_term_through_exc(
                        ops,
                        source_coefficient,
                        &exc,
                        trig_values,
                        coeff_truncation,
                        dooming_index_sets.as_ref(),
                        ci_view.as_ref(),
                        ci_dooming_cache,
                        truncation,
                        &mut |branch_operator_string, branch_coefficient| {
                            local.insert_or_add(branch_operator_string, branch_coefficient)
                        },
                        evolution_mode,
                    );
                }
            },
        )
        .into_iter()
        .unzip();
        for ci_dooming_cache in ci_dooming_caches {
            saved_ci_results.merge_g_operator_witnesses(ci_dooming_cache);
        }

        // Combine worker contributions with the persistent terms.
        merged.merge_locals(locals);
    }

    // Apply structural dooming to all terms when selected.
    if doom == DoomMode::Dooming {
        if let Some(dooming_index_sets) = dooming_index_sets.as_ref() {
            merged.hash_partitions.par_iter_mut().for_each(|partition| {
                partition.filter_terms(|ops, _| !term_is_doomed_gc(ops, dooming_index_sets))
            });
        }
    }

    // Apply CI dooming to all terms when a matching ci_view is provided.
    if matches!(doom, DoomMode::CIDooming | DoomMode::CIDoomingCoeff) {
        if let (Some(ci_view), Some(dooming_index_sets)) =
            (ci_view.as_ref(), dooming_index_sets.as_ref())
        {
            // Search the G operators of each distinct string kept by structural dooming once,
            // then check every term against the saved witnesses.
            saved_ci_results.add_g_operator_witnesses(
                merged
                    .hash_partitions
                    .par_iter()
                    .flat_map_iter(|hash_partition| hash_partition.iter().map(|(ops, _)| ops))
                    .filter(|ops| !term_is_doomed_gc(*ops, dooming_index_sets))
                    .map(|ops| g_operators_key_gc(ops)),
                ci_view,
            );
            merged
                .hash_partitions
                .par_iter_mut()
                .for_each(|hash_partition| {
                    hash_partition.filter_terms(|ops, _| {
                        !term_is_doomed_gc(ops, dooming_index_sets)
                            && !term_is_doomed_ci_from_saved_results_gc(
                                ops,
                                ci_view,
                                &saved_ci_results,
                            )
                    });
                });
        }
    }

    NumericTermsQuinary(merged)
}

#[cfg(test)]
#[path = "tests/numeric_branches.rs"]
mod tests;
