//! Immutable determinant data shared by every propagation basis.

use crate::operator::GOperator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;

use rustc_hash::FxHashMap;

/// Build an occupation index only when determinant scans are large.
const MIN_DETERMINANTS_FOR_OCCUPATION_INDEX: usize = 256;

/// Records which saved determinants occupy each selected spin orbital.
/// Each row represents a spin orbital and each bit represents a position in the determinant list.
pub(crate) struct OccupationIndex {
    /// Rows of determinant occupation bits stored consecutively.
    rows: Vec<u64>,
    words_per_row: usize,
    /// Spin-orbital index to row, or `NO_ROW` when the spin orbital was not selected for indexing.
    row_by_spin_orbital: Vec<u32>,
}

pub(crate) const NO_ROW: u32 = u32::MAX;

impl OccupationIndex {
    /// Return the word in `row` containing occupation bits for determinants starting at position `64 * word_index`.
    #[inline]
    pub(crate) fn word(&self, row: u32, word_index: usize) -> u64 {
        self.rows[row as usize * self.words_per_row + word_index]
    }

    /// Append the indexed rows for `spin_orbital_indices` to `selected_rows`.
    /// Skip indices without a row, whose occupations are checked against the reference separately.
    #[inline]
    pub(crate) fn rows_of<const W: usize>(
        &self,
        spin_orbital_indices: SpinOrbitalBitString<W>,
        selected_rows: &mut smallvec::SmallVec<[u32; 4]>,
    ) {
        for spin_orbital in spin_orbital_indices.iter_bits() {
            let row = self.row_by_spin_orbital[spin_orbital];
            if row != NO_ROW {
                selected_rows.push(row);
            }
        }
    }

    /// Number of `u64` words covering the first `n` determinants.
    #[inline]
    pub(crate) fn words_for(n: usize) -> usize {
        n.div_ceil(64)
    }

    /// Return bits marking determinants below position `n` in word `w`.
    /// Each bit represents a determinant, with bits at positions `n` and above cleared.
    #[inline]
    pub(crate) fn valid_determinant_bits(n: usize, w: usize) -> u64 {
        let rem = n - w * 64;
        if rem >= 64 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        }
    }

    /// Build an occupation index for `dets` using the spin orbitals in `generator_indices`.
    /// Each row records which determinants occupy its spin orbital.
    fn build<const W: usize>(
        dets: &[SpinOrbitalBitString<W>],
        generator_indices: SpinOrbitalBitString<W>,
    ) -> Self {
        // Assign one occupation row to each selected spin-orbital index.
        let n_dets = dets.len();
        let words = Self::words_for(n_dets);
        let mut row_by_spin_orbital = vec![NO_ROW; 64 * W];
        let mut n_rows = 0u32;
        for o in generator_indices.iter_bits() {
            row_by_spin_orbital[o] = n_rows;
            n_rows += 1;
        }

        // Mark which determinant positions occupy each selected spin orbital.
        let mut rows = vec![0u64; n_rows as usize * words];
        for (i, d) in dets.iter().enumerate() {
            // Select the word and bit corresponding to determinant position `i`.
            let (w, b) = (i >> 6, i & 63);
            for o in d.and(generator_indices).iter_bits() {
                rows[row_by_spin_orbital[o] as usize * words + w] |= 1u64 << b;
            }
        }
        OccupationIndex {
            rows,
            words_per_row: words,
            row_by_spin_orbital,
        }
    }
}

/// Determinants and a lookup table mapping each determinant to its position.
struct Determinants<const W: usize> {
    determinants: Vec<SpinOrbitalBitString<W>>,
    determinant_to_index: FxHashMap<SpinOrbitalBitString<W>, usize>,
}

impl<const W: usize> Determinants<W> {
    /// Index the supplied unique determinants in their existing order.
    fn new(determinants: Vec<SpinOrbitalBitString<W>>) -> Self {
        let mut determinant_to_index =
            FxHashMap::with_capacity_and_hasher(determinants.len(), Default::default());
        for (position, &det) in determinants.iter().enumerate() {
            determinant_to_index.insert(det, position);
        }
        Self {
            determinants,
            determinant_to_index,
        }
    }
}

/// Determinants after each number of Schrödinger propagation steps.
/// Exact construction keeps earlier determinants in `all_determinants`.
/// For each step, `determinant_counts_by_propagation_step` selects a slice of
/// `all_determinants.determinants` starting at index 0.
/// With amplitude truncation, a determinant can disappear at a later step,
/// so each step has a separate `Determinants` value.
enum DeterminantsPerPropagationStep<const W: usize> {
    Exact {
        all_determinants: Determinants<W>,
        determinant_counts_by_propagation_step: Vec<usize>,
        occupation_index: Option<OccupationIndex>,
    },
    Thresholded(Vec<Determinants<W>>),
}

/// Basis-independent CI data with determinants represented using `W` words.
pub(crate) struct CiSpace<const W: usize> {
    generator_indices: Vec<(SpinOrbitalBitString<W>, SpinOrbitalBitString<W>)>,
    reference_determinant: SpinOrbitalBitString<W>,
    generator_indices_by_propagation_step: Vec<SpinOrbitalBitString<W>>,
    determinants_by_propagation_step: DeterminantsPerPropagationStep<W>,
    parameters: Option<Vec<f64>>,
    max_branches: Option<usize>,
}

impl<const W: usize> CiSpace<W> {
    /// Build exact determinants from `gens` and the reference occupations `occupied` without amplitudes.
    /// Apply `max_strings` to each determinant count and save `max_branches` for CI checks.
    /// Return an error if a determinant count exceeds `max_strings` when it is provided.
    fn build_exact_determinants(
        gens: &[GOperator<SpinOrbitalBitString<W>>],
        occupied: &[i64],
        max_strings: Option<usize>,
        max_branches: Option<usize>,
    ) -> Result<Self, String> {
        // Initialize the reference determinant and its count at 0 steps.
        let (generator_indices, reference_determinant, generator_indices_by_propagation_step) =
            Self::prepare_generator_indices_and_reference(gens, occupied);
        let mut all_determinants = Determinants::new(vec![reference_determinant]);
        let mut determinant_counts_by_propagation_step = vec![1];

        // Apply each generator in order and keep all determinants from earlier steps.
        for (step, &(lo, hi)) in generator_indices.iter().enumerate() {
            // Find determinants reached by applying A or A† from this generator.
            let mut next = crate::ci::core::find_new_determinants(
                &all_determinants.determinants,
                lo,
                hi,
                |det| all_determinants.determinant_to_index.contains_key(&det),
            );
            // Different input determinants can produce the same candidate.
            // Sort and remove duplicates before adding them to the determinant list.
            next.sort_unstable_by(|a, b| a.0.iter().rev().cmp(b.0.iter().rev()));
            next.dedup();
            Self::check_limit(
                all_determinants.determinants.len() + next.len(),
                max_strings,
                step + 1,
            )?;
            for det in next {
                let position = all_determinants.determinants.len();
                all_determinants.determinant_to_index.insert(det, position);
                all_determinants.determinants.push(det);
            }
            // Record the number of determinants after this propagation step.
            determinant_counts_by_propagation_step.push(all_determinants.determinants.len());
        }

        // Allocate the occupancy index only when queries can avoid large determinant scans.
        let occupation_index = (all_determinants.determinants.len()
            >= MIN_DETERMINANTS_FOR_OCCUPATION_INDEX)
            .then(|| {
                OccupationIndex::build(
                    &all_determinants.determinants,
                    *generator_indices_by_propagation_step.last().unwrap(),
                )
            });
        Ok(Self {
            generator_indices,
            reference_determinant,
            generator_indices_by_propagation_step,
            determinants_by_propagation_step: DeterminantsPerPropagationStep::Exact {
                all_determinants,
                determinant_counts_by_propagation_step,
                occupation_index,
            },
            parameters: None,
            max_branches,
        })
    }

    /// Build determinants from `gens`, reference occupations `occupied`, and their `parameters`.
    /// Truncate amplitudes below `tolerance` after each step and enforce `max_strings` when provided.
    /// Return an error for invalid parameters, tolerance, generator orientation, or determinant count.
    /// Discard the amplitudes after construction.
    fn build_determinants_with_amplitude_truncation(
        gens: &[GOperator<SpinOrbitalBitString<W>>],
        occupied: &[i64],
        parameters: &[f64],
        tolerance: f64,
        max_strings: Option<usize>,
    ) -> Result<Self, String> {
        // Validate the fixed angles and amplitude threshold before constructing determinants.
        if parameters.len() != gens.len() || parameters.iter().any(|x| !x.is_finite()) {
            return Err("parameters must contain one finite angle per generator".into());
        }
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err("ci_coeff_tol must be finite and nonnegative".into());
        }

        // Keep amplitudes temporary while saving determinant sets for each step.
        let mut builder = crate::ci::core::AmplitudeBuilder::<W>::new(
            gens,
            parameters,
            occupied,
            tolerance,
            max_strings,
        )?;
        let (generator_indices, reference_determinant, generator_indices_by_propagation_step) =
            Self::prepare_generator_indices_and_reference(gens, occupied);
        // Start with the reference determinant before any propagation steps.
        let mut steps = vec![Determinants::new(vec![reference_determinant])];
        for step in 1..=generator_indices.len() {
            // Apply the next generator and truncate amplitudes below the tolerance.
            builder.propagate_to_step(step)?;

            // Save the determinants and their lookup table for this step.
            let mut dets: Vec<_> = builder.determinant_amplitudes.keys().copied().collect();
            dets.sort_unstable_by(|a, b| a.0.iter().rev().cmp(b.0.iter().rev()));
            steps.push(Determinants::new(dets));
        }

        // Return only determinant data, allowing the temporary amplitude builder to be dropped.
        Ok(Self {
            generator_indices,
            reference_determinant,
            generator_indices_by_propagation_step,
            determinants_by_propagation_step: DeterminantsPerPropagationStep::Thresholded(steps),
            parameters: Some(parameters.to_vec()),
            max_branches: None,
        })
    }

    /// Extract the lower and upper index sets from `gens` and encode `occupied` as the reference determinant.
    /// Also return the union of generator indices after each number of Schrödinger propagation steps,
    /// starting with an empty set at 0 steps.
    fn prepare_generator_indices_and_reference(
        gens: &[GOperator<SpinOrbitalBitString<W>>],
        occupied: &[i64],
    ) -> (
        Vec<(SpinOrbitalBitString<W>, SpinOrbitalBitString<W>)>,
        SpinOrbitalBitString<W>,
        Vec<SpinOrbitalBitString<W>>,
    ) {
        // Encode generator index sets and accumulate their indices through each step.
        let generator_indices: Vec<_> = gens.iter().map(|g| (g.lower, g.upper)).collect();
        let mut generator_indices_by_propagation_step = vec![SpinOrbitalBitString::empty()];
        for &(lo, hi) in &generator_indices {
            generator_indices_by_propagation_step.push(
                generator_indices_by_propagation_step
                    .last()
                    .unwrap()
                    .or(lo)
                    .or(hi),
            );
        }
        (
            generator_indices,
            SpinOrbitalBitString::from_indices(occupied),
            generator_indices_by_propagation_step,
        )
    }

    /// Reject a determinant set exceeding the configured size.
    fn check_limit(size: usize, limit: Option<usize>, step: usize) -> Result<(), String> {
        if limit.is_some_and(|limit| size > limit) {
            return Err(format!(
                "CI exceeded max_strings={} at Schrödinger propagation step {step}",
                limit.unwrap()
            ));
        }
        Ok(())
    }

    /// Borrow the determinants for `step`, their selected count, and their optional occupation index.
    /// Panics if `step` exceeds the generator count.
    fn determinants_for_step(
        &self,
        step: usize,
    ) -> (&Determinants<W>, usize, Option<&OccupationIndex>) {
        match &self.determinants_by_propagation_step {
            DeterminantsPerPropagationStep::Exact {
                all_determinants,
                determinant_counts_by_propagation_step,
                occupation_index,
            } => (
                all_determinants,
                determinant_counts_by_propagation_step[step],
                occupation_index.as_ref(),
            ),
            DeterminantsPerPropagationStep::Thresholded(steps) => {
                (&steps[step], steps[step].determinants.len(), None)
            }
        }
    }
}

/// Determinants borrowed from `CiSpace` after a selected number of Schrödinger propagation steps.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeterminantSlice<'a, const W: usize>(&'a [SpinOrbitalBitString<W>]);

impl<const W: usize> DeterminantSlice<'_, W> {
    /// Count the selected determinants.
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// Return the determinant at `index`.
    pub(crate) fn get(&self, index: usize) -> SpinOrbitalBitString<W> {
        self.0[index]
    }

    /// Iterate over the selected determinants.
    pub(crate) fn iter(&self) -> impl Iterator<Item = SpinOrbitalBitString<W>> + '_ {
        self.0.iter().copied()
    }
}

/// CI data borrowed from `CiSpace` for a selected number of Schrödinger propagation steps.
/// Provides the determinants after those steps and the information needed to
/// check whether an operator string connects determinants in the CI space.
#[derive(Clone, Copy)]
pub(crate) struct CiView<'a, const W: usize> {
    pub(crate) determinants: DeterminantSlice<'a, W>,
    determinant_to_index: &'a FxHashMap<SpinOrbitalBitString<W>, usize>,
    pub(crate) generator_indices: SpinOrbitalBitString<W>,
    pub(crate) reference_determinant: SpinOrbitalBitString<W>,
    pub(crate) occupation_index: Option<&'a OccupationIndex>,
    pub(crate) max_branches: Option<usize>,
}

impl<const W: usize> CiView<'_, W> {
    /// Return whether `det` belongs to this step's determinant set.
    pub(crate) fn contains(&self, det: SpinOrbitalBitString<W>) -> bool {
        // The shared lookup can include determinants added after this step.
        self.determinant_to_index
            .get(&det)
            .is_some_and(|&position| position < self.determinants.len())
    }
}

impl<const W: usize> CiSpace<W> {
    /// Build exact reachable determinants by applying `gens` in order to the reference occupations `occupied`.
    /// `max_strings` optionally limits determinant counts and `max_branches` optionally limits G/C branch combinations during CI checks.
    /// A term is kept when the branch limit prevents a decision.
    /// Return an error for invalid reference indices, zero limits, or a determinant count exceeding `max_strings`.
    /// The generator indices must fit in `W` words.
    pub(crate) fn from_excitations(
        gens: &[GOperator<SpinOrbitalBitString<W>>],
        occupied: &[i64],
        max_strings: Option<usize>,
        max_branches: Option<usize>,
    ) -> Result<Self, String> {
        if max_strings == Some(0) || max_branches == Some(0) {
            return Err("CI resource limits must be positive".into());
        }
        Self::check_reference(occupied)?;
        Self::build_exact_determinants(gens, occupied, max_strings, max_branches)
    }

    /// Build determinants from `gens` and reference occupations `occupied` using one angle in `parameters` per generator.
    /// After each step, truncate amplitudes whose absolute values are below `tolerance` and use the remaining amplitudes for the next step.
    /// Discard amplitudes after construction and apply the optional determinant count limit `max_strings`.
    /// Return an error for invalid reference indices, nonfinite or mismatched parameters, a negative or nonfinite tolerance,
    /// a generator that cannot act on the reference, a zero limit, or an exceeded determinant count limit.
    /// The generator indices must fit in `W` words.
    pub(crate) fn from_excitations_with_parameters(
        gens: &[GOperator<SpinOrbitalBitString<W>>],
        parameters: &[f64],
        occupied: &[i64],
        tolerance: f64,
        max_strings: Option<usize>,
    ) -> Result<Self, String> {
        if max_strings == Some(0) {
            return Err("max_strings must be positive".into());
        }
        Self::check_reference(occupied)?;
        Self::build_determinants_with_amplitude_truncation(
            gens,
            occupied,
            parameters,
            tolerance,
            max_strings,
        )
    }

    /// Reject `occupied` reference indices outside the selected word count.
    fn check_reference(occupied: &[i64]) -> Result<(), String> {
        if occupied
            .iter()
            .any(|&index| !(0..64 * W as i64).contains(&index))
        {
            return Err(format!(
                "CI spin-orbital indices must be between 0 and {}",
                64 * W - 1
            ));
        }
        Ok(())
    }

    /// Return the number of words used by each determinant and generator.
    pub(crate) fn word_count(&self) -> usize {
        W
    }

    /// Count the configured generators.
    pub(crate) fn n_generators(&self) -> usize {
        self.generator_indices.len()
    }

    /// Return the index sets of the generator at `index`.
    pub(crate) fn generator(
        &self,
        index: usize,
    ) -> (SpinOrbitalBitString<W>, SpinOrbitalBitString<W>) {
        self.generator_indices[index]
    }

    /// Return the parameter at `index` and panic if the space has no parameters or the index is invalid.
    pub(crate) fn theta(&self, index: usize) -> f64 {
        self.parameters.as_ref().unwrap()[index]
    }

    /// Return whether construction used coefficient truncation.
    pub(crate) fn is_thresholded(&self) -> bool {
        self.parameters.is_some()
    }

    /// Return determinant counts after each Schrödinger propagation step.
    pub(crate) fn determinant_counts_by_propagation_step(&self) -> Vec<usize> {
        (0..=self.n_generators())
            .map(|step| self.determinants_for_step(step).1)
            .collect()
    }

    /// Return an error when `step` exceeds the configured generator count.
    pub(crate) fn check_propagation_step(&self, step: usize) -> Result<(), String> {
        if step > self.n_generators() {
            Err("Schrödinger propagation step count exceeds the generator count".into())
        } else {
            Ok(())
        }
    }

    /// Borrow the determinants and CI data after `step` Schrödinger propagation steps.
    /// Panics if `step` exceeds the generator count.
    pub(crate) fn view(&self, step: usize) -> CiView<'_, W> {
        let (determinants, count, occupation_index) = self.determinants_for_step(step);
        CiView {
            determinants: DeterminantSlice(&determinants.determinants[..count]),
            determinant_to_index: &determinants.determinant_to_index,
            generator_indices: self.generator_indices_by_propagation_step[step],
            reference_determinant: self.reference_determinant,
            occupation_index,
            max_branches: self.max_branches,
        }
    }
}

#[cfg(test)]
#[path = "tests/space.rs"]
mod tests;
