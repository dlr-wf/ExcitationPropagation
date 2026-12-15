//! CI dooming checks for GZ operator strings.

use crate::ci::space::CiView;
use crate::ci::transitions::{GIndicesKey, g_indices_key, g_operator_transitions_in_ci_view};
use crate::ci::witness_search::{
    distinct_keys_without_saved_results, find_ci_witnesses, find_ci_witnesses_for_patterns,
};

use crate::basis::gz::string::GzString;

use rayon::prelude::*;
use rustc_hash::FxHashMap;

/// Cached CI dooming results for GZ propagation.
/// Create a new cache for each Schrödinger propagation step count,
/// because the determinants in `CiView` can differ between step counts.
#[derive(Default)]
pub(crate) struct CiDoomingCacheGz<const W: usize = 4> {
    /// CI dooming results of each G operator, keyed by [`g_indices_key`].
    doomed_by_g_indices: FxHashMap<GIndicesKey<W>, bool>,
}

/// Return the cache key of the G operator of `op` (see [`g_indices_key`]).
fn g_indices_key_gz<const W: usize>(op: &GzString<W>) -> GIndicesKey<W> {
    g_indices_key(op.g_lower, op.g_upper)
}

/// Search for a witness of the G operator with indices `key` in `ci_view`.
/// Return whether no witness exists, which truncates every string with this G operator.
fn g_indices_are_doomed<const W: usize>(key: GIndicesKey<W>, ci_view: &CiView<'_, W>) -> bool {
    let transitions = g_operator_transitions_in_ci_view(key.0, key.1, ci_view);
    transitions.is_empty() || find_ci_witnesses(&transitions, &[], ci_view).is_empty()
}

/// Check whether GZ operator string `op` can be truncated using `ci_view` and `ci_dooming_cache`.
/// Return `true` when the check establishes that the string cannot contribute for the selected determinants.
/// Return `false` when it does not establish this, without accounting for cancellation between transitions.
/// Search and save the result for a G operator without a saved result.
/// The cache must be specific to the selected CI view.
pub(crate) fn term_is_doomed_ci_gz<const W: usize>(
    op: &GzString<W>,
    ci_view: &CiView<'_, W>,
    ci_dooming_cache: &mut CiDoomingCacheGz<W>,
) -> bool {
    if !op.has_g() {
        return false;
    }
    *ci_dooming_cache
        .doomed_by_g_indices
        .entry(g_indices_key_gz(op))
        .or_insert_with_key(|&key| g_indices_are_doomed(key, ci_view))
}

/// As [`term_is_doomed_ci_gz`] but reading `ci_dooming_cache` without changing it, for checks shared by workers.
/// Search without saving when the G operator of `op` has no saved result.
pub(crate) fn term_is_doomed_ci_from_saved_results_gz<const W: usize>(
    op: &GzString<W>,
    ci_view: &CiView<'_, W>,
    ci_dooming_cache: &CiDoomingCacheGz<W>,
) -> bool {
    if !op.has_g() {
        return false;
    }
    let key = g_indices_key_gz(op);
    match ci_dooming_cache.doomed_by_g_indices.get(&key) {
        Some(&doomed) => doomed,
        None => g_indices_are_doomed(key, ci_view),
    }
}

impl<const W: usize> CiDoomingCacheGz<W> {
    /// Add the saved results of `other`, which must belong to the same CI view.
    pub(crate) fn merge_g_operator_results(&mut self, other: CiDoomingCacheGz<W>) {
        self.doomed_by_g_indices.extend(other.doomed_by_g_indices);
    }

    /// Search once for each distinct G operator in `operator_strings` without a saved result
    /// and save the results for `ci_view`.
    /// The searches for different G operators run in parallel batches.
    pub(crate) fn add_g_operator_results<'a>(
        &mut self,
        operator_strings: impl ParallelIterator<Item = &'a GzString<W>>,
        ci_view: &CiView<'_, W>,
    ) {
        let missing_keys = distinct_keys_without_saved_results(
            operator_strings
                .filter(|op| op.has_g())
                .map(g_indices_key_gz),
            &self.doomed_by_g_indices,
        );

        // Search each G operator once and save whether it has no witness.
        let transitions_by_key: Vec<_> = missing_keys
            .par_iter()
            .map(|&(lower, upper)| g_operator_transitions_in_ci_view(lower, upper, ci_view))
            .collect();
        let witnesses_by_key = find_ci_witnesses_for_patterns(&transitions_by_key, ci_view);
        self.doomed_by_g_indices.extend(
            missing_keys.into_iter().zip(
                witnesses_by_key
                    .iter()
                    .map(|witnesses| witnesses.is_empty()),
            ),
        );
    }
}

#[cfg(test)]
#[path = "tests/ci.rs"]
mod tests;
