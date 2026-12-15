//! CI dooming checks for GN operator strings.

use crate::basis::gn::string::GnString;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::ci::space::CiView;
use crate::ci::transitions::{
    DeterminantTransition, GIndicesKey, g_indices_key, g_operator_transitions_in_ci_view,
    transition_matches_reference_outside_generator_indices,
};
use crate::ci::witness_search::{
    CiWitnesses, distinct_keys_without_saved_results, find_ci_witnesses,
    find_ci_witnesses_for_patterns,
};
use crate::spin_orbital_bit_string::SpinOrbitalBitString;

/// Cached CI dooming results for GN propagation.
/// Create a new cache for each Schrödinger propagation step count,
/// because the determinants in `CiView` can differ between step counts.
#[derive(Default)]
pub(crate) struct CiDoomingCacheGn<const W: usize> {
    /// Witnesses of each G operator without N requirements, keyed by [`g_indices_key`].
    /// An empty list means that no witness exists.
    witnesses_by_g_indices: FxHashMap<GIndicesKey<W>, CiWitnesses<W>>,
    /// CI dooming results keyed by the complete GN operator string.
    doomed_by_operator_string: FxHashMap<GnString<W>, bool>,
}

/// Return the cache key of the G operator of `op` (see [`g_indices_key`]).
fn g_indices_key_gn<const W: usize>(op: &GnString<W>) -> GIndicesKey<W> {
    g_indices_key(op.g_lower, op.g_upper)
}

/// Search the witnesses of the G operator with indices `key` in `ci_view`, without N requirements.
fn find_g_witnesses_gn<const W: usize>(
    key: GIndicesKey<W>,
    ci_view: &CiView<'_, W>,
) -> CiWitnesses<W> {
    let transitions = g_operator_transitions_in_ci_view(key.0, key.1, ci_view);
    if transitions.is_empty() {
        return CiWitnesses::new();
    }
    find_ci_witnesses(&transitions, &[], ci_view)
}

/// Check GN operator string `op` against `ci_view`, using `g_witnesses` to obtain the
/// witnesses of its G operator without N requirements.
/// Return whether the string is truncated.
fn ci_verdict_gn<const W: usize>(
    op: &GnString<W>,
    ci_view: &CiView<'_, W>,
    g_witnesses: impl FnOnce(GIndicesKey<W>) -> CiWitnesses<W>,
) -> bool {
    // Require every N index to be occupied before testing the G connections.
    let n_transition = DeterminantTransition::<W> {
        required_occupied_indices: op.n.0,
        required_unoccupied_indices: SpinOrbitalBitString::<W>::empty(),
        removed_indices: SpinOrbitalBitString::<W>::empty(),
        added_indices: SpinOrbitalBitString::<W>::empty(),
    };
    if !transition_matches_reference_outside_generator_indices(
        &n_transition,
        ci_view.generator_indices,
        ci_view.reference_determinant,
    ) {
        return true;
    }
    if !op.has_g() {
        return find_ci_witnesses(&[n_transition], &[], ci_view).is_empty();
    }

    // A G witness with every N index occupied establishes that the string can act.
    let key = g_indices_key_gn(op);
    let witnesses = g_witnesses(key);
    if witnesses.is_empty() {
        return true;
    }
    if witnesses
        .iter()
        .any(|&witness| n_transition.required_occupied_indices.subset_of(witness))
    {
        return false;
    }

    // The saved witnesses are limited, so search with the N requirements before truncating.
    let combined: SmallVec<[DeterminantTransition<W>; 2]> =
        g_operator_transitions_in_ci_view(key.0, key.1, ci_view)
            .iter()
            .filter_map(|&transition| transition.combine_with(n_transition))
            .collect();
    combined.is_empty() || find_ci_witnesses(&combined, &[], ci_view).is_empty()
}

/// Check whether GN operator string `op` can be truncated using `ci_view` and `ci_dooming_cache`.
/// Return `true` when the check establishes that the string cannot contribute for the selected determinants.
/// Return `false` when it does not establish this, without accounting for cancellation between transitions.
/// Search and save the results for a string or G operator without a saved result.
/// The cache must be specific to the selected CI view.
pub(crate) fn term_is_doomed_ci_gn<const W: usize>(
    op: &GnString<W>,
    ci_view: &CiView<'_, W>,
    ci_dooming_cache: &mut CiDoomingCacheGn<W>,
) -> bool {
    if !op.has_g() && op.n.0.is_empty() {
        return false;
    }
    if let Some(&hit) = ci_dooming_cache.doomed_by_operator_string.get(op) {
        return hit;
    }
    let witnesses_by_g_indices = &mut ci_dooming_cache.witnesses_by_g_indices;
    let verdict = ci_verdict_gn(op, ci_view, |key| {
        witnesses_by_g_indices
            .entry(key)
            .or_insert_with(|| find_g_witnesses_gn(key, ci_view))
            .clone()
    });
    ci_dooming_cache
        .doomed_by_operator_string
        .insert(*op, verdict);
    verdict
}

/// As [`term_is_doomed_ci_gn`] but reading only the saved G witnesses of `ci_dooming_cache` without changing it,
/// for checks of distinct strings shared by workers.
/// Search without saving when the G operator of `op` has no saved witnesses.
pub(crate) fn term_is_doomed_ci_from_saved_results_gn<const W: usize>(
    op: &GnString<W>,
    ci_view: &CiView<'_, W>,
    ci_dooming_cache: &CiDoomingCacheGn<W>,
) -> bool {
    if !op.has_g() && op.n.0.is_empty() {
        return false;
    }
    ci_verdict_gn(op, ci_view, |key| {
        match ci_dooming_cache.witnesses_by_g_indices.get(&key) {
            Some(witnesses) => witnesses.clone(),
            None => find_g_witnesses_gn(key, ci_view),
        }
    })
}

impl<const W: usize> CiDoomingCacheGn<W> {
    /// Add the saved G witnesses of `other`, which must belong to the same CI view.
    /// Saved results of complete strings are not added.
    pub(crate) fn merge_g_operator_witnesses(&mut self, other: CiDoomingCacheGn<W>) {
        self.witnesses_by_g_indices
            .extend(other.witnesses_by_g_indices);
    }

    /// Search once for each distinct G operator in `operator_strings` without saved witnesses
    /// and save its witnesses for `ci_view`.
    /// The searches for different G operators run in parallel batches.
    pub(crate) fn add_g_operator_witnesses<'a>(
        &mut self,
        operator_strings: impl ParallelIterator<Item = &'a GnString<W>>,
        ci_view: &CiView<'_, W>,
    ) {
        let missing_keys = distinct_keys_without_saved_results(
            operator_strings
                .filter(|op| op.has_g())
                .map(g_indices_key_gn),
            &self.witnesses_by_g_indices,
        );

        // Search each G operator once and save its witnesses.
        let transitions_by_key: Vec<_> = missing_keys
            .par_iter()
            .map(|&(lower, upper)| g_operator_transitions_in_ci_view(lower, upper, ci_view))
            .collect();
        let witnesses_by_key = find_ci_witnesses_for_patterns(&transitions_by_key, ci_view);
        self.witnesses_by_g_indices
            .extend(missing_keys.into_iter().zip(witnesses_by_key));
    }
}

#[cfg(test)]
#[path = "tests/ci.rs"]
mod tests;
