use crate::basis::gn::string::GnString;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::truncation::DoomingIndexSets;

/// Check for G indices untouched by the remaining generators or N operators on
/// unoccupied reference spin orbitals untouched by those generators.
pub(crate) fn term_is_doomed_gn<const W: usize>(
    op: &GnString<W>,
    dm: &DoomingIndexSets<W>,
    allowed_n_indices: Option<SpinOrbitalBitString<W>>,
) -> bool {
    let excitation_is_doomed = op.has_g()
        && !op
            .g_lower
            .or(op.g_upper)
            .andnot(dm.all_future_indices)
            .is_empty();
    excitation_is_doomed
        || allowed_n_indices.is_some_and(|indices| !op.n.0.andnot(indices).is_empty())
}

/// Weight thresholds for the number basis.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum TruncationModeGn {
    /// Truncate terms when the summed index count of all G operators in the string exceeds the selected threshold.
    GWeight(u32),
    /// Truncate terms when the occupation-index count exceeds the selected threshold.
    NWeight(u32),
    /// Truncate terms when the total G and N index count exceeds the selected threshold.
    TotalWeight(u32),
    /// Truncate terms when occupation indices outside the reference exceed the selected threshold.
    NWeightVirtual(u32),
    /// Truncate terms when G weight or the N index count outside the reference exceeds its threshold.
    GWeightNWeightVirtual(u32, u32),
    /// Truncate terms when G weight plus twice the N weight exceeds the selected threshold.
    MajoranaWeight(u32),
    /// Truncate terms with a G operator when G weight plus twice the N weight exceeds the threshold.
    MajoranaWeightPaired(u32),
    /// Keep terms without structural weight truncation.
    NoTruncation,
}

impl TruncationModeGn {
    /// Check whether the number-basis term `op` exceeds the weight thresholds of this mode.
    /// `occ` contains the occupied reference spin-orbital indices.
    /// Only `NWeightVirtual` and `GWeightNWeightVirtual` read it, to count N indices on unoccupied reference spin orbitals.
    #[inline]
    pub(crate) fn is_term_truncated<const W: usize>(
        self,
        op: &GnString<W>,
        occ: SpinOrbitalBitString<W>,
    ) -> bool {
        match self {
            Self::GWeight(v) => op.g_weight() > v,
            Self::NWeight(v) => op.n_weight() > v,
            Self::TotalWeight(v) => op.g_weight() + op.n_weight() > v,
            Self::NWeightVirtual(v) => op.n_weight_virtual(occ) > v,
            Self::GWeightNWeightVirtual(g, v) => op.g_weight() > g || op.n_weight_virtual(occ) > v,
            Self::MajoranaWeight(m) => op.majorana_weight() > m,
            Self::MajoranaWeightPaired(m) => op.has_g() && op.majorana_weight() > m,
            Self::NoTruncation => false,
        }
    }
}
