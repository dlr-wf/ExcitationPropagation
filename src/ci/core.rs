use crate::operator::GOperator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

/// For the generator G(±)_{lower}^{upper} = A ± A†, apply A and A† to each determinant in `dets`.
/// A removes occupations at upper-only indices and adds occupations at lower-only indices, while A† does the reverse.
/// Shared indices must be occupied and remain occupied.
/// Return resulting determinants for which `contains` returns false, possibly including duplicates.
pub(crate) fn find_new_determinants<const W: usize>(
    dets: &[SpinOrbitalBitString<W>],
    lower: SpinOrbitalBitString<W>,
    upper: SpinOrbitalBitString<W>,
    contains: impl Fn(SpinOrbitalBitString<W>) -> bool + Sync,
) -> Vec<SpinOrbitalBitString<W>> {
    // Check whether A and A† can act on each determinant.
    dets.par_iter()
        .flat_map_iter(|&det| {
            let mut out = smallvec::SmallVec::<[SpinOrbitalBitString<W>; 2]>::new();
            for (annihilation_indices, creation_indices) in [(upper, lower), (lower, upper)] {
                let spectator_indices = annihilation_indices.and(creation_indices);
                let annihilation_indices = annihilation_indices.andnot(spectator_indices);
                let creation_indices = creation_indices.andnot(spectator_indices);
                if spectator_indices.or(annihilation_indices).subset_of(det)
                    && !det.overlaps(creation_indices)
                {
                    let next = det.andnot(annihilation_indices).or(creation_indices);
                    if !contains(next) {
                        out.push(next);
                    }
                }
            }
            out.into_iter()
        })
        .collect()
}

/// Return the fermionic sign for applying `annihilation_indices` followed by `creation_indices` to `det`.
/// Apply each list in reverse order and leave the input determinant unchanged.
pub(crate) fn fermionic_sign<const W: usize>(
    mut det: SpinOrbitalBitString<W>,
    annihilation_indices: &[usize],
    creation_indices: &[usize],
) -> f64 {
    // Count occupied lower spin-orbital indices while applying each creation or annihilation.
    let mut phase = 1.0;
    for (indices, creation) in [(annihilation_indices, false), (creation_indices, true)] {
        for &spin_orbital in indices.iter().rev() {
            let word = spin_orbital / 64;
            let below = (1u64 << (spin_orbital % 64)) - 1;
            let count: u32 = det.0[..word].iter().map(|w| w.count_ones()).sum::<u32>()
                + (det.0[word] & below).count_ones();
            if count % 2 == 1 {
                phase = -phase;
            }
            if creation {
                det.0[word] |= 1u64 << (spin_orbital % 64);
            } else {
                det.0[word] &= !(1u64 << (spin_orbital % 64));
            }
        }
    }
    phase
}

/// Orient the generator G(±)_{lower}^{upper} = A ± A† for the reference determinant `reference_determinant`.
/// A removes occupations at upper-only indices and adds occupations at lower-only indices, while A† does the reverse.
/// Return annihilation, creation, and shared spectator indices, in that order.
/// Try A first and then A†, requiring spectators and annihilation indices to be occupied and creation indices to be unoccupied.
/// Return `None` if no indices change occupation or neither A nor A† can act on the reference.
pub(crate) fn orient_generator_to_reference<const W: usize>(
    lower: SpinOrbitalBitString<W>,
    upper: SpinOrbitalBitString<W>,
    reference_determinant: SpinOrbitalBitString<W>,
) -> Option<(
    SpinOrbitalBitString<W>,
    SpinOrbitalBitString<W>,
    SpinOrbitalBitString<W>,
)> {
    // Separate shared indices from indices changed by the excitation.
    let idc_in_lower_and_upper = lower.and(upper);
    let lower_unique = lower.andnot(idc_in_lower_and_upper);
    let upper_unique = upper.andnot(idc_in_lower_and_upper);
    if lower_unique.is_empty() && upper_unique.is_empty() {
        return None;
    }

    // Choose A or A† according to the reference occupations.
    for (annihilation_indices, creation_indices) in
        [(upper_unique, lower_unique), (lower_unique, upper_unique)]
    {
        if idc_in_lower_and_upper
            .or(annihilation_indices)
            .subset_of(reference_determinant)
            && !creation_indices.overlaps(reference_determinant)
        {
            return Some((
                annihilation_indices,
                creation_indices,
                idc_in_lower_and_upper,
            ));
        }
    }
    None
}

/// Apply one Schrödinger propagation step to `previous_determinant_amplitudes` using angle `theta`.
/// The `annihilation_indices` and `creation_indices` describe the excitation and `spectator_indices` must remain occupied.
/// Treat absent partner determinants as having amplitude 0 and return updated amplitudes after truncating absolute values below `tolerance`.
pub(crate) fn propagate_determinant_amplitudes<const W: usize>(
    previous_determinant_amplitudes: &FxHashMap<SpinOrbitalBitString<W>, f64>,
    annihilation_indices: SpinOrbitalBitString<W>,
    creation_indices: SpinOrbitalBitString<W>,
    spectator_indices: SpinOrbitalBitString<W>,
    theta: f64,
    tolerance: f64,
) -> FxHashMap<SpinOrbitalBitString<W>, f64> {
    // Preserve unchanged determinants and prepare each connected determinant pair once.
    let mut determinant_amplitudes = previous_determinant_amplitudes.clone();
    let mut processed = FxHashSet::default();
    let annihilation_index_list: smallvec::SmallVec<[usize; 4]> =
        annihilation_indices.iter_bits().collect();
    let creation_index_list: smallvec::SmallVec<[usize; 4]> =
        creation_indices.iter_bits().collect();
    let (sin, cos) = (-theta).sin_cos();

    // Rotate each connected pair using its fermionic sign and the supplied angle.
    for (&det, &coefficient) in previous_determinant_amplitudes {
        // Both determinants can appear in the input, but their pair is updated once.
        if processed.contains(&det) {
            continue;
        }
        let (
            annihilation_determinant,
            creation_determinant,
            annihilation_amplitude,
            creation_amplitude,
        ) = if spectator_indices.or(annihilation_indices).subset_of(det)
            && !det.overlaps(creation_indices)
        {
            let creation_determinant = det.andnot(annihilation_indices).or(creation_indices);
            (
                det,
                creation_determinant,
                coefficient,
                previous_determinant_amplitudes
                    .get(&creation_determinant)
                    .copied()
                    .unwrap_or(0.0),
            )
        } else if spectator_indices.or(creation_indices).subset_of(det)
            && !det.overlaps(annihilation_indices)
        {
            let annihilation_determinant = det.andnot(creation_indices).or(annihilation_indices);
            (
                annihilation_determinant,
                det,
                previous_determinant_amplitudes
                    .get(&annihilation_determinant)
                    .copied()
                    .unwrap_or(0.0),
                coefficient,
            )
        } else {
            continue;
        };
        let sign = fermionic_sign(
            annihilation_determinant,
            &annihilation_index_list,
            &creation_index_list,
        );
        determinant_amplitudes.insert(
            annihilation_determinant,
            cos * annihilation_amplitude - sign * sin * creation_amplitude,
        );
        determinant_amplitudes.insert(
            creation_determinant,
            sign * sin * annihilation_amplitude + cos * creation_amplitude,
        );
        processed.insert(annihilation_determinant);
        processed.insert(creation_determinant);
    }

    // Apply amplitude truncation after all pair contributions have been combined.
    determinant_amplitudes.retain(|_, c| c.abs() >= tolerance);
    determinant_amplitudes
}

/// Temporary reference-state amplitudes used only while building the saved determinant sets.
pub(crate) struct AmplitudeBuilder<const W: usize> {
    oriented_generators: Vec<(
        SpinOrbitalBitString<W>,
        SpinOrbitalBitString<W>,
        SpinOrbitalBitString<W>,
    )>,
    parameters: Vec<f64>,
    #[cfg(test)]
    reference_determinant: SpinOrbitalBitString<W>,
    pub(super) determinant_amplitudes: FxHashMap<SpinOrbitalBitString<W>, f64>,
    propagation_step: usize,
    determinant_counts_by_propagation_step: Vec<usize>,
    tolerance: f64,
    max_strings: Option<usize>,
}

impl<const W: usize> AmplitudeBuilder<W> {
    /// Resolve reference excitations and initialize the reference amplitude to 1.0.
    pub(crate) fn new<I: Copy + Into<i64>>(
        gens: &[GOperator<SpinOrbitalBitString<W>>],
        parameters: &[f64],
        occupied: &[I],
        tolerance: f64,
        max_strings: Option<usize>,
    ) -> Result<Self, String> {
        // Require one finite angle per generator and a nonnegative amplitude threshold.
        if parameters.len() != gens.len() || parameters.iter().any(|value| !value.is_finite()) {
            return Err("parameters must contain one finite angle per generator".into());
        }
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err("ci_coeff_tol must be finite and nonnegative".into());
        }

        // Orient every generator relative to the unchanged reference occupation pattern.
        let occupied: Vec<i64> = occupied.iter().map(|&index| index.into()).collect();
        let reference_determinant = SpinOrbitalBitString::from_indices(&occupied);
        let mut oriented_generators = Vec::with_capacity(gens.len());
        for (index, generator) in gens.iter().enumerate() {
            let lower_indices = generator.lower;
            let upper_indices = generator.upper;
            oriented_generators.push(
                orient_generator_to_reference(lower_indices, upper_indices, reference_determinant)
                    .ok_or_else(|| {
                        format!(
                            "generator {index} is not an excitation from the reference determinant"
                        )
                    })?,
            );
        }

        // Initialize the reference amplitude to 1.0 without saving intermediate states.
        let mut determinant_amplitudes = FxHashMap::default();
        determinant_amplitudes.insert(reference_determinant, 1.0);
        Ok(Self {
            oriented_generators,
            parameters: parameters.to_vec(),
            #[cfg(test)]
            reference_determinant: reference_determinant,
            determinant_amplitudes,
            propagation_step: 0,
            determinant_counts_by_propagation_step: vec![1],
            tolerance,
            max_strings,
        })
    }

    /// Advance the determinant amplitudes to `step`, combining and truncating amplitudes after each propagation step.
    /// Return an error for a step before the current step, beyond the generator count, or exceeding the determinant limit.
    pub(crate) fn propagate_to_step(&mut self, step: usize) -> Result<(), String> {
        // Reject backward queries and counts beyond the configured excitation sequence.
        if step < self.propagation_step || step > self.oriented_generators.len() {
            return Err(
                "requested Schrödinger propagation step is outside the builder's forward sequence"
                    .into(),
            );
        }

        // Advance amplitudes and enforce the determinant limit after each propagation step.
        while self.propagation_step < step {
            let (annihilation_indices, creation_indices, spectator_indices) =
                self.oriented_generators[self.propagation_step];
            let determinant_amplitudes = propagate_determinant_amplitudes(
                &self.determinant_amplitudes,
                annihilation_indices,
                creation_indices,
                spectator_indices,
                self.parameters[self.propagation_step],
                self.tolerance,
            );
            if self
                .max_strings
                .is_some_and(|limit| determinant_amplitudes.len() > limit)
            {
                return Err(format!(
                    "CI exceeded max_strings={} at Schrödinger propagation step {}",
                    self.max_strings.unwrap(),
                    self.propagation_step + 1
                ));
            }
            self.determinant_amplitudes = determinant_amplitudes;
            self.propagation_step += 1;
            self.determinant_counts_by_propagation_step
                .push(self.determinant_amplitudes.len());
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests/amplitude_test_support.rs"]
mod test_support;

#[cfg(test)]
#[path = "tests/amplitudes_gc.rs"]
mod amplitudes_gc;
#[cfg(test)]
#[path = "tests/amplitudes_gn.rs"]
mod amplitudes_gn;
#[cfg(test)]
#[path = "tests/amplitudes_word_boundaries.rs"]
mod amplitudes_word_boundaries;
