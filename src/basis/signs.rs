use num_complex::Complex;

use crate::spin_orbital_bit_string::SpinOrbitalBitString;

/// Return π(source, target) = (-1)^N, where N is the number of swaps of two neighbouring indices
/// to reorder the list of indices `source` into `target`.
/// For this we count adjacent swaps while cancelling equal pairs.
/// Imagine `source` and `target` as lists of `SpinOrbitalBitString` values, each read as an ascending list of spin-orbital indices.
/// Join each input's index lists in their given order to obtain the two lists we want to reorder while cancelling equal index pairs.
/// Requires `source` and `target` to contain the same indices after pair cancellation.
/// For example, `source = [[2], [0], [2]]` means `[2, 0, 2]` and reorders to `target = [[0]]` with sign -1, since we
/// first swap 2 and 0 (giving N=1), then cancel the pair of 2's, then (-1)^N=-1.
///
/// What happens on a high-level: first cancel equal index pairs in both `source` and `target` and count inversions in both `source` and `target` independently.
/// Counting inversions gives the parity of sorting, without actually sorting the indices (https://en.wikipedia.org/wiki/Inversion_(discrete_mathematics)).
/// Inversion count of `source` or `target` is the number of swaps to transform into the (same) sorted order S.
/// So, number of swaps N to get from `source` to `target` is number of swaps from `source` to S (N_s) plus from S to `target` (N_t).
/// Which makes the parity of reordering `source` to `target` (-1)^N = (-1)^{N_s + N_t}
pub(crate) fn parity_of_reorderings<const W: usize>(
    source: impl IntoIterator<Item = SpinOrbitalBitString<W>>,
    target: impl IntoIterator<Item = SpinOrbitalBitString<W>>,
) -> i32 {
    // Sorting both sequences gives a common order when their remaining indices agree.
    let (source_indices, source_parity) = cancel_pairs_and_inversion_parity(source);
    let (target_indices, target_parity) = cancel_pairs_and_inversion_parity(target);

    // Pair cancellation must leave the same indices before the sequences can be reordered.
    debug_assert!(
        source_indices == target_indices,
        "source and target have different indices after pair cancellation"
    );

    // XOR combines the signs for sorting the source and reversing the target's sorting.
    sign_from_parity_bit(source_parity ^ target_parity)
}

/// Imagine `index_sets` as a list of `SpinOrbitalBitString` values, each read as an ascending list of spin-orbital indices.
/// Join their index lists in the given order to count inversions and cancel repeated pairs.
/// Return `(remaining_indices, parity)`, with indices occurring an odd number of times and inversion parity in bit 0 of `parity`.
/// Bit 0 of `parity` is 1 (0) if number of inversions is odd (even).
/// An inversion is a larger index appearing before a smaller index (https://en.wikipedia.org/wiki/Inversion_(discrete_mathematics)).
/// For example, `index_sets = [[2], [0], [2]]` means `[2, 0, 2]`, returnin `remaining_indices`=[0] and odd parity.
#[inline]
fn cancel_pairs_and_inversion_parity<const W: usize>(
    index_sets: impl IntoIterator<Item = SpinOrbitalBitString<W>>,
) -> ([u64; W], u32) {
    // Every index set in `index_sets` is already sorted on its own since its a `SpinOrbitalBitString`.
    // So, the first index set is already sorted, so copy its indices without calculating crossings.
    let mut index_sets = index_sets.into_iter();
    let mut remaining_indices = index_sets.next().map_or([0; W], |index_set| index_set.0);

    // Later index sets contribute inversions with the preceding indices that have not cancelled.
    let parity = accumulate_inversion_parity(&mut remaining_indices, index_sets);
    (remaining_indices, parity)
}

/// Imagine `index_sets` as a list of `SpinOrbitalBitString` values, each read as an ascending list of spin-orbital indices.
/// Count the added inversions when these index lists follow the preceding indices tracked in `remaining_indices`.
/// Cancel repeated indices in `remaining_indices`, add new indices, and return added inversion parity in bit 0.
/// `remaining_indices` starts by representing the first list of indices (which is sorted) and `index_sets` iterates over the remaining lists of indices.
/// Then we append each list of indices in `index_sets`, one after another, to `remaining_indices`, count inversions and cancel pairs at each step.
#[inline]
fn accumulate_inversion_parity<const W: usize>(
    remaining_indices: &mut [u64; W],
    index_sets: impl IntoIterator<Item = SpinOrbitalBitString<W>>,
) -> u32 {
    // Only bit 0 of the accumulated counts determines whether crossings are odd or even.
    let mut parity = 0;
    for index_set in index_sets {
        // Descending word order lets each word include preceding indices in all higher words.
        let mut parity_above_word = 0u64;
        for word_index in (0..W).rev() {
            let preceding_word = remaining_indices[word_index];

            // Shift inclusive parity to count only strictly larger preceding indices.
            // For preceding indices {1, 3}, 0b1010 becomes 0b0110 after the shift.
            // Wrapping subtraction expands higher-word parity to 0 or u64::MAX.
            let greater_index_parities = (parity_at_or_above_each_bit(preceding_word) >> 1)
                ^ 0u64.wrapping_sub(parity_above_word);

            // Each new index contributes a crossing when its greater-index parity bit is set.
            parity ^= (greater_index_parities & index_set.0[word_index]).count_ones();

            // Include the original preceding word when calculating parity for the next lower word.
            parity_above_word ^= (preceding_word.count_ones() & 1) as u64;

            // Equal indices contribute twice to later crossings, so XOR cancels each pair.
            remaining_indices[word_index] ^= index_set.0[word_index];
        }
    }
    parity
}

/// Read the set-bit positions in `word` as a list of positions.
/// Set each output bit when that list contains an odd number of positions at or above it.
/// For example, `word = 0b1010` represents positions `[1, 3]` and gives `0b1100`.
#[inline]
fn parity_at_or_above_each_bit(mut word: u64) -> u64 {
    // Each bit first describes parity over itself and the next higher position.
    word ^= word >> 1;

    // Double the covered span each time until every bit includes all higher positions.
    word ^= word >> 2;
    word ^= word >> 4;
    word ^= word >> 8;
    word ^= word >> 16;
    word ^= word >> 32;
    word
}

/// Return +1 when the lowest bit of `parity` is 0, or -1 when it is 1.
/// For example, `0b10` gives +1 and `0b11` gives -1.
#[inline]
fn sign_from_parity_bit(parity: u32) -> i32 {
    // Discard higher bits before mapping even parity to +1 and odd parity to -1.
    1 - 2 * (parity & 1) as i32
}

/// Return 1 for a nonnegative input and 0 for a negative input.
/// This defines H(n) = 1 if n >= 0 and H(n) = 0 otherwise.
pub(crate) fn heaviside(n: i32) -> i32 {
    if n >= 0 { 1 } else { 0 }
}

/// Return the overlap sign η_{p,r}^{q,s}=-(-1)^((|p|+|q|)(|r|+|s|) - |(p∪q) ∩ (r∪s)|).
/// `p` and `q` are the lower and upper spin-orbital index sets of the first operator.
/// `r` and `s` are the corresponding sets of the second operator.
/// Count shared indices and the sizes of both operators' index sets to determine the sign.
/// In the formula, |x| counts the indices in x.
pub(crate) fn eta_prefactor_bits<const W: usize>(
    p: SpinOrbitalBitString<W>,
    q: SpinOrbitalBitString<W>,
    r: SpinOrbitalBitString<W>,
    s: SpinOrbitalBitString<W>,
) -> i32 {
    let inter = p.or(q).and(r.or(s)).count() as usize;
    let exponent = (p.count() + q.count()) as usize * (r.count() + s.count()) as usize - inter;
    if exponent % 2 == 0 { -1 } else { 1 }
}

/// Return the imaginary-exponential prefactors `(pre_sin2, pre_cos2)` of the double-angle propagation branches.
/// pre_sin2 = 1/2 i^(1 + H(-generator_sign) + sum_h_alpha - H(-right_sign * generator_sign * alpha))
/// pre_cos2 = 1/2 i^(sum_h_alpha - H(right_sign * generator_sign * η) - H(-right_sign * generator_sign * alpha)),
/// where H is the Heaviside function defined in [`heaviside`] and i is the imaginary unit.
///
/// `right_sign` is the sign of the right exponential and `generator_sign` is the relative sign of the excitation generator,
/// `sum_h_alpha` is ∑_n H(-α_n) and sums the Heaviside function of the signs α_n of overlapping G operators in the operator-string we propagate,
/// `alpha` is ∏_n α_n , so the product of signs α_n of overlapping G operators in the operator-string we propagate,
/// and η (`eta`) is η_{a,p}^{b,q} from [`eta_prefactor_bits`], where a,b are the lower,upper indices of the excitation generator
/// and p,q ar the lower,upper indices of the overlapping G operators in the operator-string we propagate.
pub(crate) fn double_angle_imaginary_exp(
    generator_sign: i32,
    sum_h_alpha: i32,
    alpha: i32,
    eta: i32,
    right_sign: i32,
) -> (Complex<f64>, Complex<f64>) {
    let pre_sin2 = mul_i_pow(
        1 + heaviside(-generator_sign) + sum_h_alpha
            - heaviside(-right_sign * generator_sign * alpha),
        Complex::new(0.5, 0.0),
    );
    let pre_cos2 = mul_i_pow(
        sum_h_alpha
            - heaviside(right_sign * generator_sign * eta)
            - heaviside(-right_sign * generator_sign * alpha),
        Complex::new(0.5, 0.0),
    );
    (pre_sin2, pre_cos2)
}

/// Return the imaginary-exponential prefactors `(pre_cos, pre_sin)` of the single-angle propagation branches.
/// pre_sin = i^(1 + H(-generator_sign) + sum_h_alpha - H(-right_sign * generator_sign * alpha)),
/// pre_cos = i^(sum_h_alpha - H(-alpha))
/// where H is the Heaviside function defined in [`heaviside`] and i is the imaginary unit.
///
/// `right_sign` is the sign of the right exponential and `generator_sign` is the relative sign of the excitation generator.
/// `sum_h_alpha` is ∑_n H(-α_n), summed over the signs α_n of overlapping G operators in the operator string being propagated.
/// `alpha` is ∏_n α_n, the product of those G-operator signs.
pub(crate) fn single_angle_imaginary_exp(
    generator_sign: i32,
    sum_h_alpha: i32,
    alpha: i32,
    right_sign: i32,
) -> (Complex<f64>, Complex<f64>) {
    let pre_sin = mul_i_pow(
        1 + heaviside(-generator_sign) + sum_h_alpha
            - heaviside(-right_sign * generator_sign * alpha),
        Complex::new(1.0, 0.0),
    );
    let pre_cos = mul_i_pow(sum_h_alpha - heaviside(-alpha), Complex::new(1.0, 0.0));
    (pre_cos, pre_sin)
}

/// Multiply `base_coeff` by the imaginary unit raised to the integer power `n`.
/// Return base_coeff * i^n, using i^(n + 4k) = i^n for every integer k, including negative n.
pub(crate) fn mul_i_pow(n: i32, base_coeff: Complex<f64>) -> Complex<f64> {
    match ((n % 4) + 4) % 4 {
        0 => base_coeff,
        1 => base_coeff * Complex::new(0.0, 1.0),
        2 => base_coeff * Complex::new(-1.0, 0.0),
        3 => base_coeff * Complex::new(0.0, -1.0),
        _ => unreachable!(),
    }
}

#[cfg(test)]
#[path = "tests/signs_reference.rs"]
mod reference;
#[cfg(test)]
pub(crate) use reference::{
    eta_prefactor, mu_prefactor_two_idx, n_pairwise_swaps, n_pairwise_swaps_w_duplicates,
};

#[cfg(test)]
#[path = "tests/signs.rs"]
mod tests;
