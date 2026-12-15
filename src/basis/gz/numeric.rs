//! Numeric propagation of GZ terms.

use crate::basis::gz::propagation_core::propagate_operator_string_gz;
use crate::ci::space::CiView;
use crate::coefficient::Coeff;
use crate::operator::GOperator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::trig::EvolutionMode;
use crate::trig::TrigFunctionValues;
#[cfg(test)]
use crate::trig::TrigKind;
use crate::truncation::DoomMode;

use crate::basis::gz::ci::{
    CiDoomingCacheGz, term_is_doomed_ci_from_saved_results_gz, term_is_doomed_ci_gz,
};
use crate::basis::gz::truncation::TruncationModeGz;
use crate::basis::gz::truncation::term_is_doomed_gz;
use crate::truncation::CoefficientTruncationMode;
use crate::truncation::CoefficientWeights;
use crate::truncation::DoomingIndexSets;
#[cfg(test)]
use num_complex::Complex;
use rayon::prelude::*;

/// Numeric GZ coefficients keyed by concrete operator strings.
pub(crate) type NumericTermsGz<C, const W: usize> =
    crate::hash_partition::HashPartitionedTerms<crate::basis::gz::string::GzString<W>, C>;

/// Propagate GZ terms through the excitation using the angle, dooming, and truncation settings.
/// Use `evolution_mode` to select the branch formulas and evaluate the corresponding trig_functions.
#[allow(clippy::too_many_arguments)]
pub(crate) fn propagate_terms_through_exc<C: Coeff, const W: usize>(
    mut terms: NumericTermsGz<C, W>,
    excitation: GOperator<SpinOrbitalBitString<W>>,
    param_value: f64,
    coeff_truncation: CoefficientTruncationMode,
    future_generators: Option<&[GOperator<SpinOrbitalBitString<W>>]>,
    _occupied_orbitals: Option<&[i64]>,
    ci_view: Option<CiView<'_, W>>,
    doom: DoomMode,
    truncation: TruncationModeGz,
    evolution_mode: EvolutionMode,
) -> NumericTermsGz<C, W> {
    // Evaluate the trig_functions at param_value for all propagation branches.
    let trig_values = TrigFunctionValues::for_mode(param_value, evolution_mode);

    // Collect remaining-generator indices when structural dooming is selected.
    let dooming_index_sets: Option<DoomingIndexSets<W>> = if matches!(doom, DoomMode::Dooming) {
        future_generators.map(DoomingIndexSets::new)
    } else {
        None
    };

    // Snapshot the input terms so newly merged branches are not propagated again.
    let source_terms = terms.source_snapshot();
    let source_count = source_terms.len();

    // Bound each source chunk and distribute its batches to workers.
    let chunk_size = crate::execution::propagation_chunk_size();

    // Propagate each source chunk with worker-local terms and CI caches.
    // Keep the CI results of all workers for the check of all terms below.
    let mut saved_ci_results = CiDoomingCacheGz::<W>::default();
    for chunk_start in (0..source_count).step_by(chunk_size) {
        let chunk_end = (chunk_start + chunk_size).min(source_count);

        let (locals, ci_dooming_caches): (Vec<_>, Vec<_>) = crate::execution::run_workers(
            chunk_start,
            chunk_end,
            crate::execution::BATCH,
            || {
                (
                    NumericTermsGz::<C, W>::empty(terms.n_spin_orbitals),
                    CiDoomingCacheGz::default(),
                )
            },
            |state, range| {
                let (local, ci_dooming_cache) = state;
                for source_index in range {
                    let (term_op, source_coefficient) =
                        terms.source_term(&source_terms, source_index);
                    propagate_operator_string_gz(
                        &term_op,
                        excitation,
                        evolution_mode,
                        &mut |kind, coeff, branch_operator_string| {
                            // Apply weight truncation before evaluating this branch coefficient.
                            if truncation.is_term_truncated(&branch_operator_string) {
                                return;
                            }
                            if let Some(dooming_index_sets) = dooming_index_sets.as_ref() {
                                if term_is_doomed_gz(&branch_operator_string, dooming_index_sets) {
                                    return;
                                }
                            }

                            // Apply CI dooming when the selected mode provides ci_view.
                            if matches!(doom, DoomMode::CIDooming | DoomMode::CIDoomingCoeff) {
                                if let Some(ci_view) = ci_view.as_ref() {
                                    if term_is_doomed_ci_gz(
                                        &branch_operator_string,
                                        ci_view,
                                        ci_dooming_cache,
                                    ) {
                                        return;
                                    }
                                }
                            }

                            // Evaluate the branch coefficient and apply coefficient truncation.
                            let coeff = evolution_mode.branch_prefactor(kind, coeff);
                            C::validate_prefactor(coeff);
                            let trig_value = trig_values.get(kind);
                            let new_coeff =
                                source_coefficient.mul_prefactor(coeff).mul_real(trig_value);
                            let squared_coefficient_magnitude = new_coeff.norm_sqr();
                            if coeff_truncation.is_branch_truncated(
                                &branch_operator_string,
                                squared_coefficient_magnitude,
                            ) {
                                return;
                            }

                            local.insert_or_add(branch_operator_string, new_coeff);
                        },
                    );
                }
            },
        )
        .into_iter()
        .unzip();
        for ci_dooming_cache in ci_dooming_caches {
            saved_ci_results.merge_g_operator_results(ci_dooming_cache);
        }

        // Combine worker contributions with the persistent terms.
        terms.merge_locals(locals);
    }

    // Check all terms against the remaining generators when dooming is enabled.
    if doom == DoomMode::Dooming {
        if let Some(dooming_index_sets) = dooming_index_sets.as_ref() {
            terms
                .hash_partitions
                .par_iter_mut()
                .for_each(|hash_partition| {
                    hash_partition.filter_terms(|op, _| !term_is_doomed_gz(op, dooming_index_sets));
                });
        }
    } else if matches!(doom, DoomMode::CIDooming | DoomMode::CIDoomingCoeff) {
        if let Some(ci_view) = ci_view.as_ref() {
            // Search each distinct G operator once, then check every term against the saved results.
            saved_ci_results.add_g_operator_results(
                terms
                    .hash_partitions
                    .par_iter()
                    .flat_map_iter(|hash_partition| hash_partition.iter().map(|(op, _)| op)),
                ci_view,
            );
            terms
                .hash_partitions
                .par_iter_mut()
                .for_each(|hash_partition| {
                    hash_partition.filter_terms(|op, _| {
                        !term_is_doomed_ci_from_saved_results_gz(op, ci_view, &saved_ci_results)
                    });
                });
        }
    }

    // Truncate coefficients cancelled to zero while keeping the identity entry.
    terms
        .hash_partitions
        .par_iter_mut()
        .for_each(|hash_partition| {
            hash_partition.filter_terms(|op, c| op.is_identity() || c.norm_sqr() != 0.0)
        });
    terms
}

/// Return the trig_function for a propagation branch at the supplied angle in radians.
#[cfg(test)]
#[inline]
fn trig_value(kind: TrigKind, param_value: f64) -> f64 {
    TrigFunctionValues::new(param_value).get(kind)
}

#[cfg(test)]
#[path = "tests/numeric.rs"]
mod tests;
