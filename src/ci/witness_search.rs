//! Searches for CI witnesses shared by the CI checks of all bases.
//!
//! A witness of a determinant transition is a determinant in a CI view that meets the transition's
//! requirements and that the transition maps to another determinant in the same view.
//! Every witness `d` pairs with the determinant `d' = d \ removed ∪ added` that it is mapped to.
//! `d` lies on the input side of the transition and `d'` on its output side, so searching
//! either side completely decides whether a witness exists.
//! The searches below first look up the mapped determinants of the input side in the first words of the
//! occupation index, which hold the determinants nearest the reference, because most witnesses lie there.
//! Without a witness in these words, they count both sides with the occupation index and then look up the
//! mapped determinants only for the side with fewer determinants.

use crate::ci::space::{CiView, OccupationIndex};
use crate::ci::transitions::{DeterminantTransition, transition_maps_determinant_into_ci};
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::hash::Hash;
use std::ops::Range;

/// Maximum number of witnesses returned by one search and saved for later checks.
pub(crate) const MAX_SAVED_WITNESSES: usize = 4;

/// Input determinants of up to [`MAX_SAVED_WITNESSES`] witnesses, saved for later checks of further
/// occupation conditions.
/// An empty list means that no witness exists.
pub(crate) type CiWitnesses<const W: usize> =
    SmallVec<[SpinOrbitalBitString<W>; MAX_SAVED_WITNESSES]>;

/// Alternative occupation requirements of which a determinant must meet at least 1.
/// Each alternative is a transition that changes no occupations, such as one transition of a C operator.
pub(crate) type OccupationConditionGroup<const W: usize> = SmallVec<[DeterminantTransition<W>; 2]>;

/// Number of patterns that one worker searches together while it reads the occupation index in blocks.
const PATTERNS_PER_BATCH: usize = 32;

/// Number of occupation-index words read for all patterns of a batch before moving to the next block.
/// The rows of a block stay in the processor cache while every pattern of the batch reads them.
const WORDS_PER_BLOCK: usize = 512;

/// Number of occupation-index words searched on the input side before both sides are counted.
/// A CI view lists the determinants in the order of the propagation steps that reach them,
/// so these words hold the determinants nearest the reference.
const FIRST_SEARCH_WORDS: usize = 64;

/// Occupation-index rows of the spin orbitals that a determinant must have occupied or unoccupied.
/// Spin orbitals without a row in the occupation index are left out, because callers check
/// them against the reference determinant before searching.
struct RequiredOccupationRows {
    occupied_rows: SmallVec<[u32; 4]>,
    unoccupied_rows: SmallVec<[u32; 4]>,
}

impl RequiredOccupationRows {
    /// Look up the rows of `occupied_indices` and `unoccupied_indices` in `occupation_index`.
    fn new<const W: usize>(
        occupied_indices: SpinOrbitalBitString<W>,
        unoccupied_indices: SpinOrbitalBitString<W>,
        occupation_index: &OccupationIndex,
    ) -> Self {
        let mut occupied_rows = SmallVec::new();
        let mut unoccupied_rows = SmallVec::new();
        occupation_index.rows_of(occupied_indices, &mut occupied_rows);
        occupation_index.rows_of(unoccupied_indices, &mut unoccupied_rows);
        RequiredOccupationRows {
            occupied_rows,
            unoccupied_rows,
        }
    }

    /// Return the determinants of word `word_index` among `candidate_determinant_bits`, one bit per
    /// determinant, that have every required spin orbital occupied or unoccupied.
    #[inline]
    fn select(
        &self,
        occupation_index: &OccupationIndex,
        word_index: usize,
        mut candidate_determinant_bits: u64,
    ) -> u64 {
        for &row in &self.occupied_rows {
            candidate_determinant_bits &= occupation_index.word(row, word_index);
        }
        for &row in &self.unoccupied_rows {
            candidate_determinant_bits &= !occupation_index.word(row, word_index);
        }
        candidate_determinant_bits
    }
}

/// Occupation-index rows that select the determinants meeting a set of occupation conditions.
struct DeterminantSelection {
    /// Rows of the spin orbitals that every selected determinant must have occupied or unoccupied.
    required_rows: RequiredOccupationRows,
    /// For each condition group, the rows of each of its alternatives.
    alternative_rows_by_group: SmallVec<[SmallVec<[RequiredOccupationRows; 2]>; 4]>,
}

impl DeterminantSelection {
    /// Select the determinants with all `occupied_indices` occupied, all `unoccupied_indices`
    /// unoccupied, and at least 1 alternative of every group in `condition_groups` met,
    /// using the rows of `occupation_index`.
    fn new<const W: usize>(
        occupied_indices: SpinOrbitalBitString<W>,
        unoccupied_indices: SpinOrbitalBitString<W>,
        condition_groups: &[OccupationConditionGroup<W>],
        occupation_index: &OccupationIndex,
    ) -> Self {
        DeterminantSelection {
            required_rows: RequiredOccupationRows::new(
                occupied_indices,
                unoccupied_indices,
                occupation_index,
            ),
            alternative_rows_by_group: condition_groups
                .iter()
                .map(|group| {
                    group
                        .iter()
                        .map(|alternative| {
                            RequiredOccupationRows::new(
                                alternative.required_occupied_indices,
                                alternative.required_unoccupied_indices,
                                occupation_index,
                            )
                        })
                        .collect()
                })
                .collect(),
        }
    }

    /// Return one bit per determinant of word `word_index` that meets the selection,
    /// starting from the determinants marked in `candidate_determinant_bits`.
    #[inline]
    fn word(
        &self,
        occupation_index: &OccupationIndex,
        word_index: usize,
        candidate_determinant_bits: u64,
    ) -> u64 {
        let mut selected_determinant_bits =
            self.required_rows
                .select(occupation_index, word_index, candidate_determinant_bits);
        for alternatives in &self.alternative_rows_by_group {
            if selected_determinant_bits == 0 {
                return 0;
            }
            let determinants_meeting_group = alternatives.iter().fold(0u64, |bits, alternative| {
                bits | alternative.select(occupation_index, word_index, selected_determinant_bits)
            });
            selected_determinant_bits &= determinants_meeting_group;
        }
        selected_determinant_bits
    }
}

/// Return the condition on the determinant produced by `transition` that is equivalent to
/// `condition` on its input determinant, or `None` when no input determinant of `transition` meets `condition`.
/// A required occupation of a removed spin orbital holds for every input determinant and is dropped,
/// while a required occupation of an added spin orbital can never hold.
/// Required empty spin orbitals are handled in the same way with the roles of added and removed exchanged.
fn condition_after_transition<const W: usize>(
    condition: &DeterminantTransition<W>,
    transition: &DeterminantTransition<W>,
) -> Option<DeterminantTransition<W>> {
    if condition
        .required_occupied_indices
        .overlaps(transition.added_indices)
        || condition
            .required_unoccupied_indices
            .overlaps(transition.removed_indices)
    {
        return None;
    }
    Some(DeterminantTransition {
        required_occupied_indices: condition
            .required_occupied_indices
            .andnot(transition.removed_indices),
        required_unoccupied_indices: condition
            .required_unoccupied_indices
            .andnot(transition.added_indices),
        removed_indices: SpinOrbitalBitString::empty(),
        added_indices: SpinOrbitalBitString::empty(),
    })
}

/// Determinant selections on both sides of one transition, with the counted determinants of each side.
struct TransitionSearch<const W: usize> {
    transition: DeterminantTransition<W>,
    input_side: DeterminantSelection,
    output_side: DeterminantSelection,
    input_count: usize,
    output_count: usize,
}

impl<const W: usize> TransitionSearch<W> {
    /// Prepare the input-side and output-side selections of `transition` for input determinants
    /// meeting every group in `condition_groups`.
    /// Return `None` when a group has no alternative that an input determinant of `transition` can meet.
    fn new(
        transition: DeterminantTransition<W>,
        condition_groups: &[OccupationConditionGroup<W>],
        occupation_index: &OccupationIndex,
    ) -> Option<Self> {
        // Every transition requires its removed spin orbitals to be occupied and its added ones to be empty.
        debug_assert!(
            transition
                .removed_indices
                .subset_of(transition.required_occupied_indices)
                && transition
                    .added_indices
                    .subset_of(transition.required_unoccupied_indices)
        );

        // Express the conditions on the input determinant as conditions on the produced determinant.
        let mut groups_after_transition: SmallVec<[OccupationConditionGroup<W>; 4]> =
            SmallVec::new();
        for group in condition_groups {
            let alternatives: OccupationConditionGroup<W> = group
                .iter()
                .filter_map(|condition| condition_after_transition(condition, &transition))
                .collect();
            if alternatives.is_empty() {
                return None;
            }
            groups_after_transition.push(alternatives);
        }

        // The produced determinant has the added spin orbitals occupied and the removed ones empty.
        let input_side = DeterminantSelection::new(
            transition.required_occupied_indices,
            transition.required_unoccupied_indices,
            condition_groups,
            occupation_index,
        );
        let output_side = DeterminantSelection::new(
            transition
                .required_occupied_indices
                .andnot(transition.removed_indices)
                .or(transition.added_indices),
            transition
                .required_unoccupied_indices
                .andnot(transition.added_indices)
                .or(transition.removed_indices),
            &groups_after_transition,
            occupation_index,
        );
        Some(TransitionSearch {
            transition,
            input_side,
            output_side,
            input_count: 0,
            output_count: 0,
        })
    }

    /// Add the determinants of words `words` on both sides to `input_count` and `output_count`.
    fn count_words(
        &mut self,
        occupation_index: &OccupationIndex,
        determinant_count: usize,
        words: Range<usize>,
    ) {
        for word_index in words {
            let valid_bits = OccupationIndex::valid_determinant_bits(determinant_count, word_index);
            self.input_count += self
                .input_side
                .word(occupation_index, word_index, valid_bits)
                .count_ones() as usize;
            self.output_count += self
                .output_side
                .word(occupation_index, word_index, valid_bits)
                .count_ones() as usize;
        }
    }

    /// Return whether a witness can exist after counting all words, which needs a determinant on each side.
    fn both_sides_occupied(&self) -> bool {
        self.input_count > 0 && self.output_count > 0
    }

    /// Return whether the transition leaves every occupation unchanged.
    /// Its input and output sides are then the same, and every selected determinant is a witness.
    fn changes_no_occupations(&self) -> bool {
        self.transition.removed_indices.is_empty() && self.transition.added_indices.is_empty()
    }

    /// Return whether the input side has no more counted determinants than the output side.
    fn input_side_is_smaller(&self) -> bool {
        self.input_count <= self.output_count
    }

    /// Search words `words` of the input side when `search_input_side` is true and of the output side otherwise,
    /// and append the input determinants of the witnesses of the first word containing one to `witnesses`.
    /// Return whether a witness was found.
    fn search_words(
        &self,
        search_input_side: bool,
        occupation_index: &OccupationIndex,
        ci_view: &CiView<'_, W>,
        words: Range<usize>,
        witnesses: &mut CiWitnesses<W>,
    ) -> bool {
        let side = if search_input_side {
            &self.input_side
        } else {
            &self.output_side
        };
        let determinant_count = ci_view.determinants.len();
        for word_index in words {
            let valid_bits = OccupationIndex::valid_determinant_bits(determinant_count, word_index);
            let mut side_determinant_bits = side.word(occupation_index, word_index, valid_bits);
            while side_determinant_bits != 0 {
                let position = word_index * 64 + side_determinant_bits.trailing_zeros() as usize;
                side_determinant_bits &= side_determinant_bits - 1;
                let side_determinant = ci_view.determinants.get(position);

                // Map an input-side determinant forward, or an output-side determinant back to its
                // input determinant, and look up the determinant it pairs with.
                let (input_determinant, paired_determinant) = if search_input_side {
                    let output_determinant = side_determinant
                        .andnot(self.transition.removed_indices)
                        .or(self.transition.added_indices);
                    (side_determinant, output_determinant)
                } else {
                    let input_determinant = side_determinant
                        .andnot(self.transition.added_indices)
                        .or(self.transition.removed_indices);
                    (input_determinant, input_determinant)
                };
                if witnesses.len() < MAX_SAVED_WITNESSES && ci_view.contains(paired_determinant) {
                    witnesses.push(input_determinant);
                }
            }
            // Stop after the first word with a witness, keeping any further witnesses of that word.
            if !witnesses.is_empty() {
                return true;
            }
        }
        false
    }
}

/// Return the transition that undoes `transition`.
/// Its requirements are those of the determinants that `transition` produces.
fn inverse_transition<const W: usize>(
    transition: &DeterminantTransition<W>,
) -> DeterminantTransition<W> {
    DeterminantTransition {
        required_occupied_indices: transition
            .required_occupied_indices
            .andnot(transition.removed_indices)
            .or(transition.added_indices),
        required_unoccupied_indices: transition
            .required_unoccupied_indices
            .andnot(transition.added_indices)
            .or(transition.removed_indices),
        removed_indices: transition.added_indices,
        added_indices: transition.removed_indices,
    }
}

/// Return the transitions of `transitions` that need a search when no occupation conditions apply.
/// A transition whose inverse appears earlier in `transitions` has the same witness pairs in reverse
/// and is left out.
fn transitions_without_earlier_inverses<const W: usize>(
    transitions: &[DeterminantTransition<W>],
) -> SmallVec<[DeterminantTransition<W>; 4]> {
    let mut selected: SmallVec<[DeterminantTransition<W>; 4]> = SmallVec::new();
    for transition in transitions {
        let inverse = inverse_transition(transition);
        if !selected.contains(&inverse) {
            selected.push(*transition);
        }
    }
    selected
}

/// Check each determinant of `ci_view` in order and return up to [`MAX_SAVED_WITNESSES`]
/// determinants that meet every group in `condition_groups` and that a transition in `transitions` maps into `ci_view`.
fn find_ci_witnesses_by_iteration<const W: usize>(
    transitions: &[DeterminantTransition<W>],
    condition_groups: &[OccupationConditionGroup<W>],
    ci_view: &CiView<'_, W>,
) -> CiWitnesses<W> {
    let mut witnesses = CiWitnesses::new();
    for determinant in ci_view.determinants.iter() {
        let meets_conditions = condition_groups.iter().all(|group| {
            group.iter().any(|condition| {
                condition.required_occupied_indices.subset_of(determinant)
                    && !determinant.overlaps(condition.required_unoccupied_indices)
            })
        });
        if meets_conditions
            && transitions.iter().any(|transition| {
                transition_maps_determinant_into_ci(transition, determinant, ci_view)
            })
        {
            witnesses.push(determinant);
            if witnesses.len() >= MAX_SAVED_WITNESSES {
                break;
            }
        }
    }
    witnesses
}

/// Find witnesses among the determinants of `ci_view` for the transitions in `transitions`,
/// restricted to input determinants that meet at least 1 alternative of every group in `condition_groups`.
/// Return the input determinants of up to [`MAX_SAVED_WITNESSES`] witnesses,
/// or an empty list when no transition has a witness.
/// The returned determinants depend on the search order, while whether the list is empty does not.
/// Callers must first check the transitions and conditions against the reference determinant
/// outside the generator indices of `ci_view`.
pub(crate) fn find_ci_witnesses<const W: usize>(
    transitions: &[DeterminantTransition<W>],
    condition_groups: &[OccupationConditionGroup<W>],
    ci_view: &CiView<'_, W>,
) -> CiWitnesses<W> {
    let Some(occupation_index) = ci_view.occupation_index else {
        return find_ci_witnesses_by_iteration(transitions, condition_groups, ci_view);
    };

    // Without conditions, a transition and its inverse have the same witness pairs, so 1 of them is searched.
    let searched_transitions = if condition_groups.is_empty() {
        transitions_without_earlier_inverses(transitions)
    } else {
        transitions.iter().copied().collect()
    };

    let mut searches: SmallVec<[TransitionSearch<W>; 4]> = searched_transitions
        .into_iter()
        .filter_map(|transition| {
            TransitionSearch::new(transition, condition_groups, occupation_index)
        })
        .collect();

    // Search the input side of the first words of each transition.
    let determinant_count = ci_view.determinants.len();
    let word_count = OccupationIndex::words_for(determinant_count);
    let first_words = 0..FIRST_SEARCH_WORDS.min(word_count);
    let mut witnesses = CiWitnesses::new();
    for search in &searches {
        if search.search_words(
            true,
            occupation_index,
            ci_view,
            first_words.clone(),
            &mut witnesses,
        ) {
            return witnesses;
        }
    }

    // Count both sides of each transition and search only the side with fewer determinants.
    // A transition that changes no occupations has equal sides, so it is searched without counting.
    let remaining_words = first_words.end..word_count;
    for search in &mut searches {
        let search_input_side = if search.changes_no_occupations() {
            true
        } else {
            search.count_words(occupation_index, determinant_count, 0..word_count);
            if !search.both_sides_occupied() {
                continue;
            }
            search.input_side_is_smaller()
        };
        // The first words of the input side were already searched.
        let words = if search_input_side {
            remaining_words.clone()
        } else {
            0..word_count
        };
        if search.search_words(
            search_input_side,
            occupation_index,
            ci_view,
            words,
            &mut witnesses,
        ) {
            return witnesses;
        }
    }
    witnesses
}

/// Find witnesses for every transition list in `transitions_by_pattern` without occupation conditions,
/// distributing batches of patterns over the workers.
/// Return one list of witness input determinants per pattern in the same order, empty when the pattern has no witness.
/// Callers must first check the transitions against the reference determinant outside the generator indices of `ci_view`.
pub(crate) fn find_ci_witnesses_for_patterns<Transitions, const W: usize>(
    transitions_by_pattern: &[Transitions],
    ci_view: &CiView<'_, W>,
) -> Vec<CiWitnesses<W>>
where
    Transitions: AsRef<[DeterminantTransition<W>]> + Sync,
{
    let Some(occupation_index) = ci_view.occupation_index else {
        return transitions_by_pattern
            .par_iter()
            .map(|transitions| find_ci_witnesses_by_iteration(transitions.as_ref(), &[], ci_view))
            .collect();
    };
    transitions_by_pattern
        .par_chunks(PATTERNS_PER_BATCH)
        .flat_map_iter(|batch| find_ci_witnesses_for_batch(batch, ci_view, occupation_index))
        .collect()
}

/// Find witnesses for the patterns of `batch` by reading the occupation index block by block for all of them.
/// Return one list of witness input determinants per pattern in the same order.
fn find_ci_witnesses_for_batch<Transitions, const W: usize>(
    batch: &[Transitions],
    ci_view: &CiView<'_, W>,
    occupation_index: &OccupationIndex,
) -> Vec<CiWitnesses<W>>
where
    Transitions: AsRef<[DeterminantTransition<W>]>,
{
    // Prepare the searches of every pattern, leaving out transitions whose inverse is searched.
    let mut searches: Vec<(usize, TransitionSearch<W>)> = Vec::new();
    for (pattern_index, transitions) in batch.iter().enumerate() {
        for transition in transitions_without_earlier_inverses(transitions.as_ref()) {
            if let Some(search) = TransitionSearch::new(transition, &[], occupation_index) {
                searches.push((pattern_index, search));
            }
        }
    }

    // Count both sides of every search, block by block so that each block is read once for the batch.
    let determinant_count = ci_view.determinants.len();
    let word_count = OccupationIndex::words_for(determinant_count);
    for block_start in (0..word_count).step_by(WORDS_PER_BLOCK) {
        let block = block_start..(block_start + WORDS_PER_BLOCK).min(word_count);
        for (_, search) in &mut searches {
            search.count_words(occupation_index, determinant_count, block.clone());
        }
    }

    // Search the input side of the first words of each search, then the smaller side block by block
    // until its pattern has a witness.
    // Witnesses near the reference are found first, which helps later checks of further occupation conditions.
    let mut witnesses_by_pattern: Vec<CiWitnesses<W>> = vec![CiWitnesses::new(); batch.len()];
    searches.retain(|(_, search)| search.both_sides_occupied());
    let first_words = 0..FIRST_SEARCH_WORDS.min(word_count);
    for (pattern_index, search) in &searches {
        let witnesses = &mut witnesses_by_pattern[*pattern_index];
        if witnesses.is_empty() {
            search.search_words(
                true,
                occupation_index,
                ci_view,
                first_words.clone(),
                witnesses,
            );
        }
    }
    searches.retain(|(pattern_index, _)| witnesses_by_pattern[*pattern_index].is_empty());
    for block_start in (0..word_count).step_by(WORDS_PER_BLOCK) {
        if searches.is_empty() {
            break;
        }
        let block = block_start..(block_start + WORDS_PER_BLOCK).min(word_count);
        for (pattern_index, search) in &searches {
            let witnesses = &mut witnesses_by_pattern[*pattern_index];
            if witnesses.is_empty() {
                search.search_words(
                    search.input_side_is_smaller(),
                    occupation_index,
                    ci_view,
                    block.clone(),
                    witnesses,
                );
            }
        }
        searches.retain(|(pattern_index, _)| witnesses_by_pattern[*pattern_index].is_empty());
    }
    witnesses_by_pattern
}

/// Return each distinct key of `keys` that `saved_results` does not contain, in no particular order.
/// Callers search these keys once with [`find_ci_witnesses_for_patterns`] and then save the results.
pub(crate) fn distinct_keys_without_saved_results<Key, SavedResult>(
    keys: impl ParallelIterator<Item = Key>,
    saved_results: &FxHashMap<Key, SavedResult>,
) -> Vec<Key>
where
    Key: Eq + Hash + Send,
    SavedResult: Sync,
    FxHashMap<Key, SavedResult>: Sync,
{
    // Collect the distinct keys of each worker, then join the sets of all workers.
    keys.filter(|key| !saved_results.contains_key(key))
        .fold(FxHashSet::default, |mut distinct_keys, key| {
            distinct_keys.insert(key);
            distinct_keys
        })
        .reduce(FxHashSet::default, |mut distinct_keys, other_keys| {
            distinct_keys.extend(other_keys);
            distinct_keys
        })
        .into_iter()
        .collect()
}

#[cfg(test)]
#[path = "tests/witness_search.rs"]
mod tests;
