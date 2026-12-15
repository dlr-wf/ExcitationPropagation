use crate::basis::gz::string::GzString;
use crate::truncation::DoomingIndexSets;

/// Check whether any G index lies outside the remaining generators' indices.
pub(crate) fn term_is_doomed_gz<const W: usize>(
    op: &GzString<W>,
    dm: &DoomingIndexSets<W>,
) -> bool {
    op.has_g()
        && !op
            .g_lower
            .or(op.g_upper)
            .andnot(dm.all_future_indices)
            .is_empty()
}

/// Weight thresholds for the parity basis.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum TruncationModeGz {
    /// Truncate terms when the summed index count of all G operators in the string exceeds the selected threshold.
    GWeight(u32),
    /// Truncate terms when the parity-index count exceeds the selected threshold.
    ZWeight(u32),
    /// Truncate terms when G weight or parity-index count exceeds its selected threshold.
    GWeightZWeight(u32, u32),
    /// Truncate terms when G weight plus twice the Z weight exceeds the selected threshold.
    MajoranaWeight(u32),
    /// Truncate terms with a G operator when G weight plus twice the Z weight exceeds the threshold.
    MajoranaWeightPaired(u32),
    /// Truncate terms with a G operator by Majorana weight and terms without a G operator by parity weight.
    MajoranaWeightPairedZThreshold(u32, u32),
    /// Truncate terms when the total G and Z index count exceeds the selected threshold.
    TotalWeight(u32),
    /// Keep terms without structural weight truncation.
    NoTruncation,
}

impl TruncationModeGz {
    /// Check whether the parity-basis term `op` exceeds the weight thresholds of this mode.
    #[inline]
    pub(crate) fn is_term_truncated<const W: usize>(self, op: &GzString<W>) -> bool {
        match self {
            Self::GWeight(v) => op.g_weight() > v,
            Self::TotalWeight(v) => op.g_weight() + op.z_weight() > v,
            Self::ZWeight(v) => op.z_weight() > v,
            Self::GWeightZWeight(g, k) => op.g_weight() > g || op.z_weight() > k,
            Self::MajoranaWeight(m) => op.majorana_weight() > m,
            Self::MajoranaWeightPaired(m) => op.has_g() && op.majorana_weight() > m,
            Self::MajoranaWeightPairedZThreshold(m, z) => {
                if op.has_g() {
                    op.majorana_weight() > m
                } else {
                    op.z_weight() > z
                }
            }
            Self::NoTruncation => false,
        }
    }
}
