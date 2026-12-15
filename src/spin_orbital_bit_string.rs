use smallvec::SmallVec;

/// Bits indexed by spin orbital, with a set bit marking an included spin orbital.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub(crate) struct SpinOrbitalBitString<const W: usize>(pub [u64; W]);

impl<const W: usize> Default for SpinOrbitalBitString<W> {
    /// Create an empty spin-orbital bit string.
    #[inline]
    fn default() -> Self {
        SpinOrbitalBitString([0u64; W])
    }
}

impl<const W: usize> SpinOrbitalBitString<W> {
    /// Create a spin-orbital bit string with no indices set.
    #[inline]
    pub(crate) fn empty() -> Self {
        SpinOrbitalBitString([0; W])
    }
    /// Include the spin-orbital indices in `idx`, discarding their input order.
    /// Repeated indices become a single included index, and an empty list gives an empty set.
    /// Requires every index to lie in `0..64*W`.
    #[inline]
    pub(crate) fn from_indices(idx: &[i64]) -> Self {
        let mut m = SpinOrbitalBitString::empty();
        for &i in idx {
            let u = i as usize;
            // Callers validate indices before encoding them in the selected number of words.
            debug_assert!(u < 64 * W, "index {i} exceeds W capacity");
            m.0[u >> 6] |= 1u64 << (u & 63);
        }
        m
    }
    /// Copy indices into a representation with another word count, rejecting any indices that would be lost.
    pub(crate) fn resized<const TO: usize>(self) -> SpinOrbitalBitString<TO> {
        // Check discarded words before copying into the selected word count.
        assert!(
            self.0.iter().skip(TO).all(|&word| word == 0),
            "spin-orbital indices exceed the selected word count"
        );
        let mut words = [0; TO];
        let count = W.min(TO);
        words[..count].copy_from_slice(&self.0[..count]);
        SpinOrbitalBitString(words)
    }

    /// List the indices in ascending order (the reverse of `from_indices`).
    #[inline]
    pub(crate) fn to_indices(self) -> Vec<i64> {
        self.iter_bits().map(|i| i as i64).collect()
    }
    /// True when the set has no indices in it.
    #[inline]
    pub(crate) fn is_empty(self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }
    /// Union: indices that are in `self` or in `o`.
    #[inline]
    pub(crate) fn or(self, o: Self) -> Self {
        let mut r = [0u64; W];
        for k in 0..W {
            r[k] = self.0[k] | o.0[k];
        }
        SpinOrbitalBitString(r)
    }
    /// Intersection: indices that are in both `self` and `o`.
    #[inline]
    pub(crate) fn and(self, o: Self) -> Self {
        let mut r = [0u64; W];
        for k in 0..W {
            r[k] = self.0[k] & o.0[k];
        }
        SpinOrbitalBitString(r)
    }
    /// Difference: indices that are in `self` but not in `o` (`self \ o`).
    #[inline]
    pub(crate) fn andnot(self, o: Self) -> Self {
        let mut r = [0u64; W];
        for k in 0..W {
            r[k] = self.0[k] & !o.0[k];
        }
        SpinOrbitalBitString(r)
    }
    /// Symmetric difference: indices that are in exactly one of `self` and `o`.
    #[inline]
    pub(crate) fn xor(self, o: Self) -> Self {
        let mut r = [0u64; W];
        for k in 0..W {
            r[k] = self.0[k] ^ o.0[k];
        }
        SpinOrbitalBitString(r)
    }
    /// True when `self` and `o` share at least one index.
    #[inline]
    pub(crate) fn overlaps(self, o: Self) -> bool {
        (0..W).any(|k| self.0[k] & o.0[k] != 0)
    }
    /// True when every index of `self` is also in `o` (`self ⊆ o`).
    #[inline]
    pub(crate) fn subset_of(self, o: Self) -> bool {
        self.andnot(o).is_empty()
    }
    /// How many indices are in the set.
    #[inline]
    pub(crate) fn count(self) -> u32 {
        self.0.iter().map(|w| w.count_ones()).sum()
    }
    /// The smallest index in the set, or `usize::MAX` when the set is empty.
    #[inline]
    pub(crate) fn min(self) -> usize {
        for k in 0..W {
            if self.0[k] != 0 {
                return k * 64 + self.0[k].trailing_zeros() as usize;
            }
        }
        usize::MAX
    }
    /// Walk the indices in the set from smallest to largest.
    pub(crate) fn iter_bits(self) -> impl Iterator<Item = usize> + Clone {
        (0..W).flat_map(move |k| {
            let mut w = self.0[k];
            std::iter::from_fn(move || {
                (w != 0).then(|| {
                    let b = w.trailing_zeros() as usize;
                    w &= w - 1; // Clear only the lowest set bit before reading the next index.
                    k * 64 + b
                })
            })
        })
    }
    /// Count pairs where an index in `self` is greater than an index in `other`.
    pub(crate) fn cross_inv(self, other: Self) -> u32 {
        let mut n_swaps = 0u32;
        // Walk the words from the top and count the indices of `self` above the current word.
        let mut self_above = 0u32;
        for k in (0..W).rev() {
            let self_word = self.0[k];
            let mut other_word = other.0[k];
            while other_word != 0 {
                let offset = other_word.trailing_zeros();
                other_word &= other_word - 1;
                // Shift twice because shifting a u64 by 64 is invalid.
                n_swaps += (self_word >> offset >> 1).count_ones() + self_above;
            }
            // Skip the count for a word without indices, which is common for sparse sets.
            if self_word != 0 {
                self_above += self_word.count_ones();
            }
        }
        n_swaps
    }

    /// Iterate all subsets in ascending bit order, including the empty and full sets.
    pub(crate) fn subsets(self) -> impl Iterator<Item = SpinOrbitalBitString<W>> {
        let pool: SmallVec<[usize; 8]> = self.iter_bits().collect();
        std::iter::successors(Some(Self::empty()), move |current| {
            // Advance a binary counter using only the included spin-orbital positions.
            let mut next = *current;
            for &index in &pool {
                let word = index / 64;
                let bit = 1u64 << (index % 64);
                next.0[word] ^= bit;
                if next.0[word] & bit != 0 {
                    return Some(next);
                }
            }
            None
        })
    }

    /// Iterate all subsets except the full set in ascending bit order.
    pub(crate) fn proper_subsets(self) -> impl Iterator<Item = SpinOrbitalBitString<W>> {
        self.subsets().take_while(move |subset| *subset != self)
    }
}

impl<const W: usize> std::fmt::Debug for SpinOrbitalBitString<W> {
    /// Write this value to the supplied formatter.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.iter_bits().collect::<Vec<_>>())
    }
}

#[cfg(test)]
#[path = "tests/spin_orbital_bit_string.rs"]
mod tests;
