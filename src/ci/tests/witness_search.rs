//! Witness searches with the occupation index must decide like a check of every determinant.
use super::*;
use crate::ci::space::CiSpace;
use crate::ci::transitions::transitions_for_g_operator;
use crate::operator::GOperator;

/// Deterministic random numbers for reproducible test cases.
struct Rng(u64);

impl Rng {
    /// Advance the random state and return the next integer.
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Return a random integer smaller than `n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// Return `k` distinct random spin-orbital indices below `n_spin_orbitals` that are not in `used`,
    /// adding them to `used`.
    fn draw(&mut self, n_spin_orbitals: usize, used: &mut u64, k: usize) -> Vec<i64> {
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let free: Vec<usize> = (0..n_spin_orbitals)
                .filter(|&b| *used & (1u64 << b) == 0)
                .collect();
            if free.is_empty() {
                break;
            }
            let index = free[self.below(free.len())];
            *used |= 1u64 << index;
            out.push(index as i64);
        }
        out
    }
}

/// Build a generator G(-1)_{lower}^{upper} from its lower and upper indices.
fn generator(lower: &[i64], upper: &[i64]) -> GOperator<SpinOrbitalBitString<2>> {
    // G(-1)_{lower}^{upper}
    GOperator {
        sign: -1,
        lower: SpinOrbitalBitString::from_indices(lower),
        upper: SpinOrbitalBitString::from_indices(upper),
    }
}

/// Return the lower and upper indices of generators that move each of `n_pairs` reference spin orbitals `i`
/// to spin orbital `i + n_pairs`, followed by `n_doubles` crossing double excitations,
/// so that the determinant counts are not multiples of 64.
fn single_and_crossing_double_generators(
    n_pairs: usize,
    n_doubles: usize,
) -> Vec<(Vec<i64>, Vec<i64>)> {
    let n = n_pairs as i64;
    let mut generators: Vec<(Vec<i64>, Vec<i64>)> =
        (0..n).map(|i| (vec![i + n], vec![i])).collect();
    for k in 0..n_doubles as i64 {
        let (i, j) = ((5 * k) % n, (5 * k + 3) % n);
        let (a, b) = (n + (7 * k + 1) % n, n + (7 * k + 4) % n);
        if i != j && a != b {
            generators.push((vec![a, b], vec![i, j]));
        }
    }
    generators
}

/// Build CI data from the generator indices `generators` for the reference with spin orbitals 0 to `n_pairs - 1` occupied.
fn ci_space_from_generators(generators: &[(Vec<i64>, Vec<i64>)], n_pairs: usize) -> CiSpace<2> {
    let generators: Vec<_> = generators
        .iter()
        .map(|(lower, upper)| generator(lower, upper))
        .collect();
    let occupied: Vec<i64> = (0..n_pairs as i64).collect();
    CiSpace::from_excitations(&generators, &occupied, None, None).unwrap()
}

/// Return the combined transitions of 1 or 2 G operators.
/// Half of the G operators reuse the indices of a generator in `generators`, the others have random indices.
fn random_g_transitions(
    rng: &mut Rng,
    n_spin_orbitals: usize,
    generators: &[(Vec<i64>, Vec<i64>)],
) -> SmallVec<[DeterminantTransition<2>; 4]> {
    let mut used = 0u64;
    let mut combinations: SmallVec<[DeterminantTransition<2>; 4]> =
        SmallVec::from_elem(DeterminantTransition::identity(), 1);
    for _ in 0..1 + rng.below(2) {
        let (lower, upper) = if rng.next() & 1 == 0 {
            generators[rng.below(generators.len())].clone()
        } else {
            let width = 1 + rng.below(2);
            let lower = rng.draw(n_spin_orbitals, &mut used, width);
            let upper = rng.draw(n_spin_orbitals, &mut used, width);
            (lower, upper)
        };
        for &index in lower.iter().chain(&upper) {
            used |= 1u64 << index;
        }
        let operator_transitions = transitions_for_g_operator(
            SpinOrbitalBitString::<2>::from_indices(&lower),
            SpinOrbitalBitString::<2>::from_indices(&upper),
        );
        combinations = combinations
            .iter()
            .flat_map(|c| {
                operator_transitions
                    .iter()
                    .filter_map(move |&t| c.combine_with(t))
            })
            .collect();
    }
    combinations
}

/// Return up to 3 random condition groups of C-operator-like alternatives, whose indices may
/// overlap the transition indices.
fn random_condition_groups(
    rng: &mut Rng,
    n_spin_orbitals: usize,
) -> SmallVec<[OccupationConditionGroup<2>; 4]> {
    let mut groups = SmallVec::new();
    for _ in 0..rng.below(4) {
        let mut used = 0u64;
        let (lower_width, upper_width) = (rng.below(2), 1 + rng.below(2));
        let lower = rng.draw(n_spin_orbitals, &mut used, lower_width);
        let upper = rng.draw(n_spin_orbitals, &mut used, upper_width);
        let (lower, upper) = (
            SpinOrbitalBitString::<2>::from_indices(&lower),
            SpinOrbitalBitString::<2>::from_indices(&upper),
        );
        let mut group: OccupationConditionGroup<2> = SmallVec::new();
        group.push(DeterminantTransition {
            required_occupied_indices: upper,
            required_unoccupied_indices: lower,
            removed_indices: SpinOrbitalBitString::empty(),
            added_indices: SpinOrbitalBitString::empty(),
        });
        if rng.next() & 1 == 0 {
            group.push(DeterminantTransition {
                required_occupied_indices: lower,
                required_unoccupied_indices: upper,
                removed_indices: SpinOrbitalBitString::empty(),
                added_indices: SpinOrbitalBitString::empty(),
            });
        }
        groups.push(group);
    }
    groups
}

/// Assert that every determinant in `witnesses` meets `condition_groups` and that a transition in
/// `transitions` maps it into `ci_view`.
fn assert_valid_witnesses(
    witnesses: &CiWitnesses<2>,
    transitions: &[DeterminantTransition<2>],
    condition_groups: &[OccupationConditionGroup<2>],
    ci_view: &CiView<'_, 2>,
) {
    for &w in witnesses {
        assert!(ci_view.contains(w), "witness {w:?} is not in the CI view");
        assert!(
            condition_groups.iter().all(|group| group
                .iter()
                .any(|c| c.required_occupied_indices.subset_of(w)
                    && !w.overlaps(c.required_unoccupied_indices))),
            "witness {w:?} does not meet the conditions"
        );
        assert!(
            transitions
                .iter()
                .any(|t| transition_maps_determinant_into_ci(t, w, ci_view)),
            "witness {w:?} is not mapped into the CI view"
        );
    }
}

/// The occupation-index search, which looks up only the smaller side, must find a witness exactly
/// when a check of every determinant does, with and without C-operator-like conditions.
#[test]
fn smaller_side_search_matches_iteration() {
    let mut rng = Rng(0x5EED_0000_C1D0_0001);
    let n_pairs = 10;
    let n_spin_orbitals = 2 * n_pairs;
    let generators = single_and_crossing_double_generators(n_pairs, 8);
    let ci_space = ci_space_from_generators(&generators, n_pairs);
    let n_generators = ci_space.n_generators();
    let (mut n_found, mut n_none, mut n_with_conditions) = (0usize, 0usize, 0usize);
    for case in 0..6000 {
        let step = 1 + rng.below(n_generators);
        let ci_view = ci_space.view(step);
        assert!(
            ci_view.occupation_index.is_some(),
            "fixture too small for an occupation index"
        );
        let transitions = random_g_transitions(&mut rng, n_spin_orbitals, &generators);
        let condition_groups = random_condition_groups(&mut rng, n_spin_orbitals);
        let indexed = find_ci_witnesses(&transitions, &condition_groups, &ci_view);
        let iterated = find_ci_witnesses_by_iteration(&transitions, &condition_groups, &ci_view);
        assert_eq!(
            indexed.is_empty(),
            iterated.is_empty(),
            "case {case}: step {step}, |V|={}, transitions {transitions:?}, conditions {condition_groups:?}",
            ci_view.determinants.len()
        );
        assert_valid_witnesses(&indexed, &transitions, &condition_groups, &ci_view);
        if indexed.is_empty() {
            n_none += 1;
        } else {
            n_found += 1;
            if !condition_groups.is_empty() {
                n_with_conditions += 1;
            }
        }
    }
    assert!(n_found > 300, "too few cases with witnesses: {n_found}");
    assert!(n_none > 300, "too few cases without witnesses: {n_none}");
    assert!(
        n_with_conditions > 100,
        "too few cases with witnesses meeting conditions: {n_with_conditions}"
    );
}

/// Batched searches over several blocks of the occupation index must decide every pattern like a
/// check of every determinant, including a partial last word.
#[test]
fn batched_pattern_search_matches_iteration() {
    let mut rng = Rng(0x5EED_0000_BA7C_0002);
    let n_pairs = 15;
    let n_spin_orbitals = 2 * n_pairs;
    let generators = single_and_crossing_double_generators(n_pairs, 6);
    let ci_space = ci_space_from_generators(&generators, n_pairs);
    let counts = ci_space.determinant_counts_by_propagation_step();
    let largest = *counts.last().unwrap();
    assert!(
        OccupationIndex::words_for(largest) > 2 * WORDS_PER_BLOCK,
        "fixture must span several blocks: {largest} determinants"
    );
    assert!(
        counts.iter().any(|&n| n > 64 && n % 64 != 0),
        "fixture never has a partial last word: {counts:?}"
    );
    for step in [counts.len() - 1, counts.len() / 2, 3] {
        let ci_view = ci_space.view(step);
        let patterns: Vec<SmallVec<[DeterminantTransition<2>; 4]>> = (0..3 * PATTERNS_PER_BATCH
            + 5)
            .map(|_| random_g_transitions(&mut rng, n_spin_orbitals, &generators))
            .collect();
        let batched = find_ci_witnesses_for_patterns(&patterns, &ci_view);
        assert_eq!(batched.len(), patterns.len());
        let mut n_found = 0usize;
        for (pattern, witnesses) in patterns.iter().zip(&batched) {
            let iterated = find_ci_witnesses_by_iteration(pattern, &[], &ci_view);
            assert_eq!(
                witnesses.is_empty(),
                iterated.is_empty(),
                "step {step}: pattern {pattern:?} decided differently"
            );
            assert_valid_witnesses(witnesses, pattern, &[], &ci_view);
            n_found += usize::from(!witnesses.is_empty());
        }
        assert!(
            n_found > 0 && n_found < patterns.len(),
            "step {step}: patterns are not mixed ({n_found} of {} with witnesses)",
            patterns.len()
        );
    }
}
