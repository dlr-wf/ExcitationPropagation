//! GC determinant queries use the common CI data.

use crate::basis::gc_operators::{GcOperator, GcOperatorString, SpinOrbitalBitString};
use crate::ci::space::CiView;
use crate::ci::transitions::{
    DeterminantTransition, GIndicesKey, g_indices_key, g_operator_transitions_in_ci_view,
    transition_matches_reference_outside_generator_indices, transitions_for_g_operator,
};
use crate::ci::witness_search::{
    CiWitnesses, OccupationConditionGroup, distinct_keys_without_saved_results, find_ci_witnesses,
    find_ci_witnesses_for_patterns,
};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

/// Return possible transitions of `op` that agree with `reference_determinant` outside `generator_indices`.
/// Return `None` when no transition remains.
pub(crate) fn operator_transitions_gc<const W: usize>(
    op: &GcOperator<SpinOrbitalBitString<W>>,
    generator_indices: SpinOrbitalBitString<W>,
    reference_determinant: SpinOrbitalBitString<W>,
) -> Option<SmallVec<[DeterminantTransition<W>; 2]>> {
    // Build the transitions of the operator before checking the reference occupations.
    let mut operator_transitions: SmallVec<[DeterminantTransition<W>; 2]> = SmallVec::new();
    let has_no_indices = op.lower().is_empty() && op.upper().is_empty();
    if op.is_g() {
        if has_no_indices {
            operator_transitions.push(DeterminantTransition::identity());
        } else {
            operator_transitions = transitions_for_g_operator(op.lower(), op.upper());
        }
    } else if has_no_indices {
        // A C operator without indices acts on every determinant for sign +1 and vanishes for sign -1.
        if op.sign() == 1 {
            operator_transitions.push(DeterminantTransition::identity());
        } else {
            return None;
        }
    } else {
        // A C operator keeps the occupations and requires its upper indices occupied and its
        // lower indices empty, or the reverse.
        for (occupied_indices, unoccupied_indices) in
            [(op.upper(), op.lower()), (op.lower(), op.upper())]
        {
            operator_transitions.push(DeterminantTransition {
                required_occupied_indices: occupied_indices,
                required_unoccupied_indices: unoccupied_indices,
                removed_indices: SpinOrbitalBitString::empty(),
                added_indices: SpinOrbitalBitString::empty(),
            });
        }
    }

    // Keep the transitions that agree with the reference outside the generator indices.
    operator_transitions.retain(|transition| {
        transition_matches_reference_outside_generator_indices(
            transition,
            generator_indices,
            reference_determinant,
        )
    });
    if operator_transitions.is_empty() {
        None
    } else {
        Some(operator_transitions)
    }
}

/// Return whether `determinant` meets the occupation requirements of a transition in `operator_transitions`.
#[inline]
pub(crate) fn c_transitions_match_determinant_gc<const W: usize>(
    operator_transitions: &[DeterminantTransition<W>],
    determinant: SpinOrbitalBitString<W>,
) -> bool {
    operator_transitions.iter().any(|transition| {
        transition.required_occupied_indices.subset_of(determinant)
            && !determinant.overlaps(transition.required_unoccupied_indices)
    })
}

/// Indices of the G operators of an operator string that change determinant occupations, in string order,
/// each ordered by [`g_indices_key`].
/// C operators and G operators without indices are not part of the key.
pub(crate) type GOperatorsKeyGc<const W: usize> = SmallVec<[GIndicesKey<W>; 2]>;

/// CI witnesses of the G operators of an operator string without the conditions of its C operators.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum GOperatorWitnessesGc<const W: usize> {
    /// The branch limit of the CI view prevented the search, so strings with these G operators are kept.
    Undecided,
    /// Input determinants of saved witnesses, empty when no witness exists.
    Witnesses(CiWitnesses<W>),
}

/// Return the key of the G operators of `ops` that change determinant occupations (see [`GOperatorsKeyGc`]).
pub(crate) fn g_operators_key_gc<const W: usize>(
    ops: &(impl GcOperatorString<W> + ?Sized),
) -> GOperatorsKeyGc<W> {
    ops.operators()
        .filter(|op| op.is_g() && !(op.lower().is_empty() && op.upper().is_empty()))
        .map(|op| g_indices_key(op.lower(), op.upper()))
        .collect()
}

/// Combine the A and A† transitions of the G operators with indices `key` in key order,
/// keeping the combinations without conflicting occupation requirements.
/// Only transitions that agree with the reference determinant of `ci_view` outside its generator indices are combined.
/// Return `None` when the branch limit of `ci_view` is exceeded and an empty list when a G operator has no transition.
/// Without G operators, return only the transition that changes nothing.
fn g_operator_transition_combinations<const W: usize>(
    key: &GOperatorsKeyGc<W>,
    ci_view: &CiView<'_, W>,
) -> Option<SmallVec<[DeterminantTransition<W>; 4]>> {
    let mut combinations: SmallVec<[DeterminantTransition<W>; 4]> = SmallVec::new();
    combinations.push(DeterminantTransition::identity());
    for &(lower, upper) in key {
        let operator_transitions = g_operator_transitions_in_ci_view(lower, upper, ci_view);
        if ci_view.max_branches.is_some_and(|max_branches| {
            combinations.len() * operator_transitions.len() > max_branches
        }) {
            return None;
        }
        combinations = combinations
            .iter()
            .flat_map(|combination| {
                operator_transitions
                    .iter()
                    .filter_map(move |&transition| combination.combine_with(transition))
            })
            .collect();
        if combinations.is_empty() {
            break;
        }
    }
    Some(combinations)
}

/// Search the witnesses of the G operators with indices `key` in `ci_view`, without the conditions of C operators.
fn find_g_operator_witnesses_gc<const W: usize>(
    key: &GOperatorsKeyGc<W>,
    ci_view: &CiView<'_, W>,
) -> GOperatorWitnessesGc<W> {
    match g_operator_transition_combinations(key, ci_view) {
        None => GOperatorWitnessesGc::Undecided,
        Some(combinations) if combinations.is_empty() => {
            GOperatorWitnessesGc::Witnesses(CiWitnesses::new())
        }
        Some(combinations) => {
            GOperatorWitnessesGc::Witnesses(find_ci_witnesses(&combinations, &[], ci_view))
        }
    }
}

/// Cached CI dooming results for ternary and quinary propagation.
/// Create a new cache for each Schrödinger propagation step count,
/// because the determinants in `CiView` can differ between step counts.
#[derive(Default)]
pub(crate) struct CiDoomingCacheGc<const W: usize = 2> {
    /// Witnesses of the G operators of operator strings, keyed by [`GOperatorsKeyGc`].
    pub(crate) witnesses_by_g_operators: FxHashMap<GOperatorsKeyGc<W>, GOperatorWitnessesGc<W>>,
    /// CI dooming results keyed by the complete operator string.
    pub(crate) doomed_by_operator_string:
        FxHashMap<SmallVec<[GcOperator<SpinOrbitalBitString<W>>; 2]>, bool>,
}

/// Check operator string `ops` against `ci_view`, using `g_operator_witnesses` to obtain the witnesses
/// of its G operators without the conditions of its C operators.
/// Return whether the string is truncated.
fn ci_verdict_gc<const W: usize>(
    ops: &(impl GcOperatorString<W> + ?Sized),
    ci_view: &CiView<'_, W>,
    g_operator_witnesses: impl FnOnce(&GOperatorsKeyGc<W>) -> GOperatorWitnessesGc<W>,
) -> bool {
    // Collect the occupation requirements of the operators that change no occupations.
    // An operator without a transition that agrees with the reference truncates the string.
    let mut transitions_by_c_operator: SmallVec<[OccupationConditionGroup<W>; 6]> = SmallVec::new();
    let mut has_operator_without_transition = false;
    for op in ops.operators() {
        match operator_transitions_gc(
            &op,
            ci_view.generator_indices,
            ci_view.reference_determinant,
        ) {
            None => has_operator_without_transition = true,
            Some(operator_transitions) => {
                if operator_transitions.iter().all(|transition| {
                    transition.removed_indices.is_empty() && transition.added_indices.is_empty()
                }) {
                    transitions_by_c_operator.push(operator_transitions);
                }
            }
        }
    }
    if has_operator_without_transition {
        return true;
    }

    // Truncate when the G operators alone have no witness, and keep the string when a saved
    // witness also meets every C operator.
    let key = g_operators_key_gc(ops);
    let witnesses = match g_operator_witnesses(&key) {
        GOperatorWitnessesGc::Undecided => return false,
        GOperatorWitnessesGc::Witnesses(witnesses) => witnesses,
    };
    if witnesses.is_empty() {
        return true;
    }
    if witnesses.iter().any(|&witness| {
        transitions_by_c_operator
            .iter()
            .all(|operator_transitions| {
                c_transitions_match_determinant_gc(operator_transitions, witness)
            })
    }) {
        return false;
    }

    // The saved witnesses are limited, so search with the C operator conditions before truncating.
    let combinations =
        g_operator_transition_combinations(&key, ci_view).expect("branch limit checked above");
    find_ci_witnesses(&combinations, &transitions_by_c_operator, ci_view).is_empty()
}

/// Check whether `ops` can be truncated using the determinants in `ci_view` and the worker's `ci_dooming_cache`.
/// Return `true` when the check establishes that the string cannot contribute for the selected determinants.
/// Return `false` when it does not establish this, including when the branch limit prevents a decision.
/// Search and save the results for a string or G operators without a saved result.
/// `ci_dooming_cache` must be specific to the selected CI view.
pub(crate) fn term_is_doomed_ci_gc<const W: usize>(
    ops: &(impl GcOperatorString<W> + ?Sized),
    ci_view: &CiView<'_, W>,
    ci_dooming_cache: &mut CiDoomingCacheGc<W>,
) -> bool {
    if ops.operators().next().is_none() {
        return false;
    }
    // Borrow an existing sequence, copying only the fixed quinary fields when necessary.
    let key: SmallVec<[GcOperator<SpinOrbitalBitString<W>>; 2]>;
    let lookup = if let Some(slice) = ops.operator_slice() {
        slice
    } else {
        key = ops.operators().collect();
        &key[..]
    };
    if let Some(&hit) = ci_dooming_cache.doomed_by_operator_string.get(lookup) {
        return hit;
    }
    let witnesses_by_g_operators = &mut ci_dooming_cache.witnesses_by_g_operators;
    let verdict = ci_verdict_gc(ops, ci_view, |key| {
        if let Some(witnesses) = witnesses_by_g_operators.get(key) {
            return witnesses.clone();
        }
        let witnesses = find_g_operator_witnesses_gc(key, ci_view);
        witnesses_by_g_operators.insert(key.clone(), witnesses.clone());
        witnesses
    });
    ci_dooming_cache
        .doomed_by_operator_string
        .insert(SmallVec::from_slice(lookup), verdict);
    verdict
}

/// As [`term_is_doomed_ci_gc`] but reading only the saved G witnesses of `ci_dooming_cache` without changing it,
/// for checks of distinct strings shared by workers.
/// Search without saving when the G operators of `ops` have no saved witnesses.
pub(crate) fn term_is_doomed_ci_from_saved_results_gc<const W: usize>(
    ops: &(impl GcOperatorString<W> + ?Sized),
    ci_view: &CiView<'_, W>,
    ci_dooming_cache: &CiDoomingCacheGc<W>,
) -> bool {
    if ops.operators().next().is_none() {
        return false;
    }
    ci_verdict_gc(ops, ci_view, |key| {
        match ci_dooming_cache.witnesses_by_g_operators.get(key) {
            Some(witnesses) => witnesses.clone(),
            None => find_g_operator_witnesses_gc(key, ci_view),
        }
    })
}

impl<const W: usize> CiDoomingCacheGc<W> {
    /// Add the saved G witnesses of `other`, which must belong to the same CI view.
    /// Saved results of complete strings are not added.
    pub(crate) fn merge_g_operator_witnesses(&mut self, other: CiDoomingCacheGc<W>) {
        self.witnesses_by_g_operators
            .extend(other.witnesses_by_g_operators);
    }

    /// Search once for each distinct key in `keys` without saved witnesses and save its witnesses for `ci_view`.
    /// Keys are produced by [`g_operators_key_gc`] from the strings to be checked.
    /// The searches for different keys run in parallel batches.
    pub(crate) fn add_g_operator_witnesses(
        &mut self,
        keys: impl ParallelIterator<Item = GOperatorsKeyGc<W>>,
        ci_view: &CiView<'_, W>,
    ) {
        let missing_keys =
            distinct_keys_without_saved_results(keys, &self.witnesses_by_g_operators);

        // Build the transition combinations and search the keys that the branch limit allows.
        let combinations_by_key: Vec<Option<SmallVec<[DeterminantTransition<W>; 4]>>> =
            missing_keys
                .par_iter()
                .map(|key| g_operator_transition_combinations(key, ci_view))
                .collect();
        let searched_combinations: Vec<&SmallVec<[DeterminantTransition<W>; 4]>> =
            combinations_by_key.iter().flatten().collect();
        let mut searched_witnesses =
            find_ci_witnesses_for_patterns(&searched_combinations, ci_view).into_iter();

        // Save the witnesses, or `Undecided` for keys beyond the branch limit.
        for (key, combinations) in missing_keys.into_iter().zip(combinations_by_key) {
            let witnesses = match combinations {
                None => GOperatorWitnessesGc::Undecided,
                Some(_) => GOperatorWitnessesGc::Witnesses(
                    searched_witnesses
                        .next()
                        .expect("one search result per searched key"),
                ),
            };
            self.witnesses_by_g_operators.insert(key, witnesses);
        }
    }
}
