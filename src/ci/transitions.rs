//! Determinant transitions shared by the CI checks of all bases.

use crate::ci::space::CiView;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use smallvec::SmallVec;

/// Occupation requirements and changes for an operator acting on a determinant.
/// The operator can act when all `required_occupied_indices` are occupied
/// and all `required_unoccupied_indices` are unoccupied.
/// It then removes occupations at `removed_indices` and adds occupations at `added_indices`.
/// A transition can also describe compatible actions of multiple operators and does not contain a prefactor.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct DeterminantTransition<const W: usize> {
    pub(crate) required_occupied_indices: SpinOrbitalBitString<W>,
    pub(crate) required_unoccupied_indices: SpinOrbitalBitString<W>,
    pub(crate) removed_indices: SpinOrbitalBitString<W>,
    pub(crate) added_indices: SpinOrbitalBitString<W>,
}

impl<const W: usize> DeterminantTransition<W> {
    /// Create a transition with no occupation requirements or changes.
    #[inline]
    pub(crate) fn identity() -> Self {
        DeterminantTransition {
            required_occupied_indices: SpinOrbitalBitString::empty(),
            required_unoccupied_indices: SpinOrbitalBitString::empty(),
            removed_indices: SpinOrbitalBitString::empty(),
            added_indices: SpinOrbitalBitString::empty(),
        }
    }
    /// Combine the occupation requirements and changes of `self` and `other`.
    /// Return `None` when they require opposite occupations of the same spin orbital.
    #[inline]
    pub(crate) fn combine_with(
        self,
        other: DeterminantTransition<W>,
    ) -> Option<DeterminantTransition<W>> {
        let required_occupied_indices = self
            .required_occupied_indices
            .or(other.required_occupied_indices);
        let required_unoccupied_indices = self
            .required_unoccupied_indices
            .or(other.required_unoccupied_indices);
        if required_occupied_indices.overlaps(required_unoccupied_indices) {
            return None;
        }
        Some(DeterminantTransition {
            required_occupied_indices,
            required_unoccupied_indices,
            removed_indices: self.removed_indices.or(other.removed_indices),
            added_indices: self.added_indices.or(other.added_indices),
        })
    }
}

/// Build transitions for A and A† of G(±)_{g_lower}^{g_upper} = A ± A† without checking the reference occupations.
/// A removes occupations at upper-only indices and adds occupations at lower-only indices, while A† does the reverse.
/// Shared indices must be occupied and remain occupied.
pub(crate) fn transitions_for_g_operator<const W: usize>(
    g_lower: SpinOrbitalBitString<W>,
    g_upper: SpinOrbitalBitString<W>,
) -> SmallVec<[DeterminantTransition<W>; 2]> {
    let mut operator_transitions = SmallVec::new();
    for (annihilation_indices, creation_indices) in [(g_upper, g_lower), (g_lower, g_upper)] {
        let spectator_indices = annihilation_indices.and(creation_indices);
        let removed_indices = annihilation_indices.andnot(spectator_indices);
        let added_indices = creation_indices.andnot(spectator_indices);
        operator_transitions.push(DeterminantTransition {
            required_occupied_indices: spectator_indices.or(removed_indices),
            required_unoccupied_indices: added_indices,
            removed_indices,
            added_indices,
        });
    }
    operator_transitions
}

/// Lower and upper indices of a G operator in the order chosen by [`g_indices_key`].
pub(crate) type GIndicesKey<const W: usize> = (SpinOrbitalBitString<W>, SpinOrbitalBitString<W>);

/// Return the lower indices `lower` and upper indices `upper` of a G operator as a key that is
/// equal for both orientations, by putting the smaller index set first.
/// A and A† of G(±)_{lower}^{upper} = A ± A† give the same 2 transitions in either orientation,
/// so CI checks, which ignore coefficient signs, can share their results through this key.
#[inline]
pub(crate) fn g_indices_key<const W: usize>(
    lower: SpinOrbitalBitString<W>,
    upper: SpinOrbitalBitString<W>,
) -> GIndicesKey<W> {
    if lower.0 <= upper.0 {
        (lower, upper)
    } else {
        (upper, lower)
    }
}

/// Return the transitions of A and A† for G(±)_{lower}^{upper} = A ± A† (see [`transitions_for_g_operator`])
/// that agree with the reference determinant of `ci_view` outside its generator indices.
/// An empty list means that the G operator cannot act between the determinants of `ci_view`.
pub(crate) fn g_operator_transitions_in_ci_view<const W: usize>(
    lower: SpinOrbitalBitString<W>,
    upper: SpinOrbitalBitString<W>,
    ci_view: &CiView<'_, W>,
) -> SmallVec<[DeterminantTransition<W>; 2]> {
    let mut operator_transitions = transitions_for_g_operator(lower, upper);
    operator_transitions.retain(|transition| {
        transition_matches_reference_outside_generator_indices(
            transition,
            ci_view.generator_indices,
            ci_view.reference_determinant,
        )
    });
    operator_transitions
}

/// Return whether transition `transition` agrees with the reference determinant `reference_determinant` outside the generator indices `generator_indices`.
/// Outside `generator_indices`, the transition must not change occupations and its required occupations must match `reference_determinant`.
/// This check does not establish that a matching CI determinant exists.
#[inline]
pub(crate) fn transition_matches_reference_outside_generator_indices<const W: usize>(
    transition: &DeterminantTransition<W>,
    generator_indices: SpinOrbitalBitString<W>,
    reference_determinant: SpinOrbitalBitString<W>,
) -> bool {
    transition
        .removed_indices
        .or(transition.added_indices)
        .andnot(generator_indices)
        .is_empty()
        && transition
            .required_occupied_indices
            .andnot(generator_indices)
            .andnot(reference_determinant)
            .is_empty()
        && transition
            .required_unoccupied_indices
            .andnot(generator_indices)
            .and(reference_determinant)
            .is_empty()
}

/// Return whether determinant `determinant` satisfies transition `transition` and its resulting determinant belongs to the CI determinants in `ci_view`.
#[inline]
pub(crate) fn transition_maps_determinant_into_ci<const W: usize>(
    transition: &DeterminantTransition<W>,
    determinant: SpinOrbitalBitString<W>,
    ci_view: &CiView<'_, W>,
) -> bool {
    transition.required_occupied_indices.subset_of(determinant)
        && !determinant.overlaps(transition.required_unoccupied_indices)
        && ci_view.contains(
            determinant
                .andnot(transition.removed_indices)
                .or(transition.added_indices),
        )
}
