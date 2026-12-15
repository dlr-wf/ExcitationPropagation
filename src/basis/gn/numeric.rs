//! Numeric propagation of GN terms.

use crate::basis::gn::propagation_core::propagate_operator_string_gn;
use crate::ci::space::CiView;
use crate::coefficient::Coeff;
use crate::operator::GOperator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::trig::EvolutionMode;
use crate::trig::TrigFunctionValues;
#[cfg(test)]
use crate::trig::TrigKind;
use crate::truncation::DoomMode;

use crate::basis::gn::ci::{
    CiDoomingCacheGn, term_is_doomed_ci_from_saved_results_gn, term_is_doomed_ci_gn,
};
use crate::basis::gn::truncation::TruncationModeGn;
use crate::basis::gn::truncation::term_is_doomed_gn;
use crate::truncation::CoefficientTruncationMode;
use crate::truncation::CoefficientWeights;
use crate::truncation::DoomingIndexSets;
#[cfg(test)]
use num_complex::Complex;
use rayon::prelude::*;

/// Numeric GN coefficients keyed by concrete operator strings.
pub(crate) type NumericTermsGn<C, const W: usize> =
    crate::hash_partition::HashPartitionedTerms<crate::basis::gn::string::GnString<W>, C>;

/// Propagate number-basis terms through the excitation using the angle and truncation settings.
/// Use `evolution_mode` to select the branch formulas and evaluate the corresponding trig_functions.
pub(crate) fn propagate_terms_through_exc<C: Coeff, const W: usize>(
    mut terms: NumericTermsGn<C, W>,
    excitation: GOperator<SpinOrbitalBitString<W>>,
    param_value: f64,
    coeff_truncation: CoefficientTruncationMode,
    future_generators: Option<&[GOperator<SpinOrbitalBitString<W>>]>,
    occupied_orbitals: Option<&[i64]>,
    ci_view: Option<CiView<'_, W>>,
    doom: DoomMode,
    truncation: TruncationModeGn,
    evolution_mode: EvolutionMode,
) -> NumericTermsGn<C, W> {
    // Evaluate the angle and encode reference occupations for all propagation branches.
    let trig_values = TrigFunctionValues::for_mode(param_value, evolution_mode);
    let occupied_indices =
        SpinOrbitalBitString::<W>::from_indices(occupied_orbitals.unwrap_or(&[]));

    // Collect remaining-generator indices when structural dooming is selected.
    let dooming_index_sets: Option<DoomingIndexSets<W>> = if matches!(doom, DoomMode::Dooming) {
        future_generators.map(DoomingIndexSets::new)
    } else {
        None
    };

    // For dooming N operators, allow indices occupied in the reference or touched by a remaining generator.
    let allowed_n_indices = if occupied_orbitals.is_some() {
        dooming_index_sets
            .as_ref()
            .map(|index_sets| occupied_indices.or(index_sets.all_future_indices))
    } else {
        None
    };

    // Snapshot the input terms so newly merged branches are not propagated again.
    let source_terms = terms.source_snapshot();
    let source_count = source_terms.len();

    // Bound each source chunk and distribute its batches to workers.
    let chunk_size = crate::execution::propagation_chunk_size();

    // Propagate each source chunk with worker-local terms and CI caches.
    // Keep the G witnesses found by all workers for the check of all terms below.
    let mut saved_ci_results = CiDoomingCacheGn::<W>::default();
    for chunk_start in (0..source_count).step_by(chunk_size) {
        let chunk_end = (chunk_start + chunk_size).min(source_count);

        let (locals, ci_dooming_caches): (Vec<_>, Vec<_>) = crate::execution::run_workers(
            chunk_start,
            chunk_end,
            crate::execution::BATCH,
            || {
                (
                    NumericTermsGn::<C, W>::empty(terms.n_spin_orbitals),
                    CiDoomingCacheGn::<W>::default(),
                )
            },
            |state, range| {
                let (local, ci_dooming_cache) = state;
                for source_index in range {
                    let (term_op, source_coefficient) =
                        terms.source_term(&source_terms, source_index);
                    propagate_operator_string_gn(
                        &term_op,
                        excitation,
                        evolution_mode,
                        &mut |kind, coeff, branch_operator_string| {
                            // Apply weight truncation before evaluating this branch coefficient.
                            if truncation
                                .is_term_truncated(&branch_operator_string, occupied_indices)
                            {
                                return;
                            }

                            // Apply CI dooming when the selected mode provides ci_view.
                            if matches!(doom, DoomMode::CIDooming | DoomMode::CIDoomingCoeff) {
                                if let Some(ci_view) = ci_view.as_ref() {
                                    if term_is_doomed_ci_gn(
                                        &branch_operator_string,
                                        ci_view,
                                        ci_dooming_cache,
                                    ) {
                                        return;
                                    }
                                }
                            } else if let Some(dooming_index_sets) = dooming_index_sets.as_ref() {
                                if term_is_doomed_gn(
                                    &branch_operator_string,
                                    dooming_index_sets,
                                    allowed_n_indices,
                                ) {
                                    return;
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
            saved_ci_results.merge_g_operator_witnesses(ci_dooming_cache);
        }

        // Combine worker contributions with the persistent terms.
        terms.merge_locals(locals);
    }

    // Truncate coefficients cancelled to zero while keeping the identity entry.
    terms
        .hash_partitions
        .par_iter_mut()
        .for_each(|hash_partition| {
            hash_partition.filter_terms(|op, c| op.is_identity() || c.norm_sqr() != 0.0)
        });

    // Check all terms against the remaining generators when dooming is enabled.
    if doom == DoomMode::Dooming {
        if let Some(dooming_index_sets) = dooming_index_sets.as_ref() {
            terms
                .hash_partitions
                .par_iter_mut()
                .for_each(|hash_partition| {
                    hash_partition.filter_terms(|op, _| {
                        !term_is_doomed_gn(op, dooming_index_sets, allowed_n_indices)
                    })
                });
        }
    } else if matches!(doom, DoomMode::CIDooming | DoomMode::CIDoomingCoeff) {
        if let Some(ci_view) = ci_view.as_ref() {
            // Search each distinct G operator once, then check every term against the saved witnesses.
            saved_ci_results.add_g_operator_witnesses(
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
                        !term_is_doomed_ci_from_saved_results_gn(op, ci_view, &saved_ci_results)
                    });
                });
        }
    }
    terms
}

#[cfg(test)]
#[path = "tests/numeric.rs"]
mod tests;
