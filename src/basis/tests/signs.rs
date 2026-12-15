use super::reference::{g_overlap_crossing_sign, mu_prefactor_bits};
use super::*;

/// Check the sign boundary, including a zero input.
#[test]
fn test_heaviside() {
    assert_eq!(heaviside(0), 1);
    assert_eq!(heaviside(1), 1);
    assert_eq!(heaviside(-1), 0);
}

/// Check eta prefactor basic.
#[test]
fn test_eta_prefactor_basic() {
    let result = eta_prefactor(&[0], &[1], &[2], &[3]);
    assert_eq!(result, -((-1_i32).pow(4)));
}

/// Check that equal index orders require no swaps.
#[test]
fn test_n_pairwise_swaps_identity() {
    let a = vec![0, 1, 2];
    let b = vec![0, 1, 2];
    assert_eq!(n_pairwise_swaps(&a, &b), 0);
}

/// Check that reversing 2 indices requires 1 swap.
#[test]
fn test_n_pairwise_swaps_one_swap() {
    let a = vec![0, 1];
    let b = vec![1, 0];
    assert_eq!(n_pairwise_swaps(&a, &b), 1);
}

/// Check n pairwise swaps w duplicates basic.
#[test]
fn test_n_pairwise_swaps_w_duplicates_basic() {
    let a = vec![1, 1, 0];
    let b = vec![0];
    assert_eq!(n_pairwise_swaps_w_duplicates(a, &b), 0);
}

/// Check the crossing sign against the reference swap count on random index sets.
/// Small index ranges at random offsets make repeated indices common and cross word boundaries.
#[test]
fn test_g_overlap_crossing_sign_matches_reference() {
    let mut state: u64 = 0x243f_6a88_85a3_08d3;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut checked = 0;
    while checked < 20_000 {
        let start = next() % 245;
        let exc_lower = random_set(&mut next, start);
        let exc_upper = random_set(&mut next, start).andnot(exc_lower);
        let overlapping: Vec<_> = (0..1 + next() % 3)
            .map(|_| {
                let lower = random_set(&mut next, start);
                (lower, random_set(&mut next, start).andnot(lower))
            })
            .collect();
        let Some(reference) = reference_crossing_sign(exc_lower, exc_upper, &overlapping) else {
            continue;
        };
        let sign = g_overlap_crossing_sign(exc_lower, exc_upper, overlapping.iter().copied());
        assert_eq!(
            sign, reference,
            "mismatch for exc_lower={exc_lower:?} exc_upper={exc_upper:?} overlapping={overlapping:?}"
        );
        checked += 1;
    }
}

/// Draw 1 to 3 random indices from `start..start + 11` as a 4-word index set.
fn random_set(next: &mut impl FnMut() -> u64, start: u64) -> SpinOrbitalBitString<4> {
    let indices: Vec<i64> = (0..1 + next() % 3)
        .map(|_| (start + next() % 11) as i64)
        .collect();
    SpinOrbitalBitString::from_indices(&indices)
}

/// Return the crossing sign from the reference swap count of the source and output orders of `g_overlap_crossing_sign`.
/// Return `None` unless the output order holds each index with an odd count in the source order exactly once,
/// which the reference needs after cancelling equal index pairs.
fn reference_crossing_sign(
    exc_lower: SpinOrbitalBitString<4>,
    exc_upper: SpinOrbitalBitString<4>,
    overlapping: &[(SpinOrbitalBitString<4>, SpinOrbitalBitString<4>)],
) -> Option<i32> {
    // Build both orders as index lists.
    let (p, q) = overlapping.iter().fold(
        (SpinOrbitalBitString::empty(), SpinOrbitalBitString::empty()),
        |(p, q), &(lower, upper)| (p.or(lower), q.or(upper)),
    );
    let mut source = exc_upper.to_indices();
    source.extend(exc_lower.to_indices());
    source.extend(overlapping.iter().flat_map(|(_, upper)| upper.to_indices()));
    source.extend(overlapping.iter().flat_map(|(lower, _)| lower.to_indices()));
    let mut output = exc_upper.andnot(p).to_indices();
    output.extend(
        overlapping
            .iter()
            .flat_map(|(_, upper)| upper.andnot(exc_lower).to_indices()),
    );
    output.extend(exc_lower.andnot(q).to_indices());
    output.extend(
        overlapping
            .iter()
            .flat_map(|(lower, _)| lower.andnot(exc_upper).to_indices()),
    );

    // Keep only inputs where the indices remaining after cancellation match the output order.
    let mut remaining: Vec<i64> = source
        .iter()
        .copied()
        .filter(|&i| source.iter().filter(|&&j| j == i).count() % 2 == 1)
        .collect();
    remaining.sort_unstable();
    remaining.dedup();
    let mut sorted_output = output.clone();
    sorted_output.sort_unstable();
    if remaining != sorted_output {
        return None;
    }
    Some(if n_pairwise_swaps_w_duplicates(source, &output) % 2 == 0 {
        1
    } else {
        -1
    })
}

/// Check multiplication by the 4 repeating powers of the imaginary unit.
#[test]
fn test_mul_i_pow() {
    let one = Complex::new(1.0, 0.0);
    assert_eq!(mul_i_pow(0, one), Complex::new(1.0, 0.0));
    assert_eq!(mul_i_pow(1, one), Complex::new(0.0, 1.0));
    assert_eq!(mul_i_pow(2, one), Complex::new(-1.0, 0.0));
    assert_eq!(mul_i_pow(3, one), Complex::new(0.0, -1.0));
    assert_eq!(mul_i_pow(4, one), Complex::new(1.0, 0.0));
    assert_eq!(mul_i_pow(-1, one), Complex::new(0.0, -1.0));
}

/// Compare reordering signs with inversion parity for every short index sequence.
#[test]
fn parity_of_reorderings_matches_inversion_parity() {
    // Enumerate sequences with repeated indices as well as different index orders.
    for length in 0..=6 {
        for mut encoded in 0..3usize.pow(length) {
            let source: Vec<usize> = (0..length)
                .map(|_| {
                    let index = encoded % 3;
                    encoded /= 3;
                    index
                })
                .collect();
            let remaining: Vec<usize> = (0..3)
                .filter(|index| source.iter().filter(|value| *value == index).count() % 2 == 1)
                .collect();

            // Change the target order and add a cancellable pair to the target itself.
            for reverse in [false, true] {
                let mut target = remaining.clone();
                if reverse {
                    target.reverse();
                }
                target.insert(0, 2);
                target.push(2);

                // Count larger-before-smaller index pairs without using bit operations.
                let inversions = |indices: &[usize]| {
                    (0..indices.len())
                        .map(|i| {
                            (i + 1..indices.len())
                                .filter(|&j| indices[i] > indices[j])
                                .count()
                        })
                        .sum::<usize>()
                };
                let expected = if (inversions(&source) + inversions(&target)) % 2 == 0 {
                    1
                } else {
                    -1
                };
                let blocks = |indices: Vec<usize>| {
                    indices
                        .into_iter()
                        .map(|index| SpinOrbitalBitString::<1>::from_indices(&[index as i64]))
                };
                assert_eq!(
                    parity_of_reorderings(blocks(source.clone()), blocks(target.clone())),
                    expected,
                    "source={source:?} target={target:?}",
                );
            }
        }
    }
}

/// Reject sequences whose remaining indices differ even when their lengths agree.
#[test]
#[should_panic(expected = "different indices after pair cancellation")]
fn parity_of_reorderings_rejects_different_indices() {
    parity_of_reorderings(
        [SpinOrbitalBitString::<1>::from_indices(&[0])],
        [SpinOrbitalBitString::<1>::from_indices(&[1])],
    );
}

/// Group several G strings with one reordering sign and compare the explicit crossing formula.
#[test]
fn parity_of_reorderings_includes_g_merging_sign() {
    // Use disjoint lists whose physical index order differs from the operator order.
    let p = [
        SpinOrbitalBitString::<1>::from_indices(&[5]),
        SpinOrbitalBitString::<1>::from_indices(&[0, 7]),
        SpinOrbitalBitString::<1>::from_indices(&[2]),
    ];
    let q = [
        SpinOrbitalBitString::<1>::from_indices(&[3]),
        SpinOrbitalBitString::<1>::from_indices(&[4, 6]),
        SpinOrbitalBitString::<1>::from_indices(&[1]),
    ];

    // Preserve list order within each group so only the grouping crossings contribute.
    let source = p
        .into_iter()
        .zip(q)
        .flat_map(|(lower, upper)| [upper, lower]);
    let target = q.into_iter().chain(p);
    assert_eq!(
        parity_of_reorderings(source, target),
        mu_prefactor_bits(&p, &q)
    );
}

/// Check that exchanging equal-sized generator index sets gives the cosine reconstruction sign.
#[test]
fn cosine_reordering_matches_generator_cancellation() {
    // Check excitation ranks 1 through 4 with and without uncancelled G indices.
    for rank in 1..=4 {
        let a = SpinOrbitalBitString::<1>::from_indices(&(0..rank).collect::<Vec<_>>());
        let b = SpinOrbitalBitString::<1>::from_indices(&(rank..2 * rank).collect::<Vec<_>>());
        for remaining in [false, true] {
            let q_wo_a = if remaining {
                SpinOrbitalBitString::from_indices(&[12])
            } else {
                SpinOrbitalBitString::empty()
            };
            let p_wo_b = if remaining {
                SpinOrbitalBitString::from_indices(&[13])
            } else {
                SpinOrbitalBitString::empty()
            };
            let q = a.or(q_wo_a);
            let p = b.or(p_wo_b);

            // Compare cancelling the generator with reconstructing its inverse in the target.
            assert_eq!(
                parity_of_reorderings([b, a, q, p], [q_wo_a, p_wo_b]),
                parity_of_reorderings([q, p], [a, b, q_wo_a, p_wo_b]),
                "rank={rank} remaining={remaining}",
            );
        }
    }
}

/// Check the documented examples and empty sequences, including `[2, 0, 2]` becoming `[0]`.
#[test]
fn reordering_documentation_examples_and_empty_inputs() {
    // One repeated pair cancels after 1 crossing of index 0.
    let source = [
        SpinOrbitalBitString::<1>::from_indices(&[2]),
        SpinOrbitalBitString::from_indices(&[0]),
        SpinOrbitalBitString::from_indices(&[2]),
    ];
    let target = [SpinOrbitalBitString::<1>::from_indices(&[0])];
    let (remaining_indices, parity) = cancel_pairs_and_inversion_parity(source);
    assert_eq!(remaining_indices, [1]);
    assert_eq!(parity & 1, 1);
    assert_eq!(parity_of_reorderings(source, target), -1);
    assert_eq!(parity_of_reorderings(source, source), 1);

    // Processing {0, 2} after {2} cancels index 2 and adds 1 inversion.
    let mut preceding_indices = [1u64 << 2];
    let parity = accumulate_inversion_parity(
        &mut preceding_indices,
        [SpinOrbitalBitString::<1>::from_indices(&[0, 2])],
    );
    assert_eq!(preceding_indices, [1]);
    assert_eq!(parity & 1, 1);

    // Suffix parity includes the current position, including positions 0 and 63.
    assert_eq!(parity_at_or_above_each_bit(0b1010), 0b1100);
    assert_eq!(parity_at_or_above_each_bit(0), 0);
    assert_eq!(parity_at_or_above_each_bit(u64::MAX), 0xaaaa_aaaa_aaaa_aaaa);
    for position in 0..64 {
        assert_eq!(
            parity_at_or_above_each_bit(1u64 << position),
            u64::MAX >> (63 - position),
        );
    }

    // Higher accumulator bits must not change the sign.
    assert_eq!(sign_from_parity_bit(0b10), 1);
    assert_eq!(sign_from_parity_bit(0b11), -1);
    assert_eq!(sign_from_parity_bit(u32::MAX), -1);

    // Empty index sets and empty sequences all represent an empty index sequence.
    let empty: [SpinOrbitalBitString<4>; 0] = [];
    assert_eq!(parity_of_reorderings(empty, empty), 1);
    assert_eq!(
        parity_of_reorderings([SpinOrbitalBitString::<4>::empty(); 2], empty),
        1,
    );
    assert_eq!(
        parity_of_reorderings([], [SpinOrbitalBitString::<0>::empty()]),
        1,
    );
}

/// Check sparse and dense index sets against explicit inversion counting at each word count.
/// For example, W=2 includes crossings between indices on opposite sides of position 64.
#[test]
fn parity_of_reorderings_matches_inversion_parity_across_words() {
    check_index_set_inversion_parity::<1>();
    check_index_set_inversion_parity::<2>();
    check_index_set_inversion_parity::<3>();
    check_index_set_inversion_parity::<4>();
}

/// Compare generated index sets with W words with larger-before-smaller index pair counts.
/// For example, W=4 exercises dense index sets containing indices up to 255.
fn check_index_set_inversion_parity<const W: usize>() {
    // Use a fixed seed so every failure can be reproduced without external randomness.
    let mut random_state = 0x52da_2c83_4a91_9a1du64 ^ W as u64;
    let mut next_word = || {
        random_state ^= random_state << 13;
        random_state ^= random_state >> 7;
        random_state ^= random_state << 17;
        random_state
    };

    // Count crossings directly from explicit indices without using the parity helpers.
    let inversion_parity = |index_sets: &[SpinOrbitalBitString<W>]| {
        let indices: Vec<_> = index_sets
            .iter()
            .flat_map(|index_set| index_set.iter_bits())
            .collect();
        let mut parity = 0;
        for (position, index) in indices.iter().enumerate() {
            for later_index in &indices[position + 1..] {
                parity ^= usize::from(index > later_index);
            }
        }
        parity
    };

    // Alternate sparse and dense inputs, with repeated indices within both sequences.
    for case in 0..32 {
        let mut next_index_set = || {
            SpinOrbitalBitString::<W>(std::array::from_fn(|_| {
                let word = next_word();
                if case % 2 == 0 {
                    word & word.rotate_left(17) & word.rotate_right(11)
                } else {
                    word
                }
            }))
        };
        let source: [_; 4] = std::array::from_fn(|_| next_index_set());
        let mut target: [_; 4] = std::array::from_fn(|_| next_index_set());

        // Choose the last target index set so cancellation leaves the same indices in both sequences.
        let mut last_target_indices = [0; W];
        for index_set in source.iter().chain(&target[..3]) {
            for (remaining, indices) in last_target_indices.iter_mut().zip(index_set.0) {
                *remaining ^= indices;
            }
        }
        target[3] = SpinOrbitalBitString(last_target_indices);

        // Compare both sequence summaries and their combined sign with the independent counts.
        let source_parity = inversion_parity(&source);
        let target_parity = inversion_parity(&target);
        let (source_indices, actual_source_parity) = cancel_pairs_and_inversion_parity(source);
        let (target_indices, actual_target_parity) = cancel_pairs_and_inversion_parity(target);
        assert_eq!(source_indices, target_indices);
        assert_eq!(actual_source_parity & 1, source_parity as u32);
        assert_eq!(actual_target_parity & 1, target_parity as u32);
        let expected = if source_parity ^ target_parity == 0 {
            1
        } else {
            -1
        };
        assert_eq!(
            parity_of_reorderings(source, target),
            expected,
            "W={W} case={case}",
        );
    }
}

/// Reject unequal remaining indices across word boundaries, such as 191 instead of 255.
#[test]
#[should_panic(expected = "different indices after pair cancellation")]
fn parity_of_reorderings_rejects_different_high_word_indices() {
    parity_of_reorderings(
        [SpinOrbitalBitString::<4>::from_indices(&[0, 255])],
        [SpinOrbitalBitString::<4>::from_indices(&[0, 191])],
    );
}
