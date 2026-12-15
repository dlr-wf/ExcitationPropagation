use crate::truncation::CoefficientWeights;

use crate::basis::gc_operators::{GcOperatorString, SpinOrbitalBitString};
use crate::operator::GOperator;

/// Check whether frozen spin orbital occupations rule out any operator in this operator string.
pub(crate) fn term_is_doomed_gc<const W: usize>(
    ops: &(impl GcOperatorString<W> + ?Sized),
    dm: &DoomingIndexSetsGc<W>,
) -> bool {
    // Truncate a string if any G index is absent from all remaining generators.
    let g_doomed = ops.operators().filter(|o| o.is_g()).any(|op| {
        !op.lower()
            .or(op.upper())
            .andnot(dm.all_future_indices)
            .is_empty()
    });
    if g_doomed {
        return true;
    }
    // Apply the C occupation check when reference occupations are provided.
    if let Some(occ) = dm.occupied_indices {
        let a_k = dm.future_upper_indices; // 𝓐_k = union of future generators' occupied (upper) side
        let b_k = dm.future_lower_indices; // 𝓑_k = union of future generators' virtual (lower) side
        let c_doomed = ops.operators().filter(|o| !o.is_g()).any(|op| {
            let fw = !op.lower().and(occ).andnot(a_k).is_empty()
                || !op.upper().andnot(occ).andnot(b_k).is_empty();
            let rv = !op.upper().and(occ).andnot(a_k).is_empty()
                || !op.lower().andnot(occ).andnot(b_k).is_empty();
            fw && rv
        });
        if c_doomed {
            return true;
        }
    }
    false
}

/// Return the total G weight and C weight of the operator string.
pub(crate) fn weights_gc<const W: usize>(ops: &(impl GcOperatorString<W> + ?Sized)) -> (u32, u32) {
    let (mut g, mut c) = (0u32, 0u32);
    for op in ops.operators() {
        let w = op.lower().count() + op.upper().count();
        match op.is_g() {
            true => g += w,
            false => c += w,
        }
    }
    (g, c)
}

/// Weight thresholds for the GC basis.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum TruncationModeGc {
    /// Truncate terms when the summed index count of all G operators in the string exceeds the selected threshold.
    GWeight(u32),
    /// Truncate terms when the summed index count of all C operators in the string exceeds the selected threshold.
    CWeight(u32),
    /// Truncate terms when the total G and C index count exceeds the selected threshold.
    TotalWeight(u32),
    /// Truncate terms with a G operator when G weight plus twice the C weight exceeds the threshold.
    MajoranaWeightPaired(u32),
    /// Keep terms without structural weight truncation.
    NoTruncation,
    /// Truncate terms with a G operator when total G and C weight exceeds the selected threshold.
    TotalWeightPaired(u32),
}

impl TruncationModeGc {
    /// Check whether the GC operator string `ops` exceeds the weight thresholds of this mode.
    /// Each weight sums the index counts of all operators of that kind in the string.
    pub(crate) fn is_term_truncated<const W: usize>(
        self,
        ops: &(impl GcOperatorString<W> + ?Sized),
    ) -> bool {
        match self {
            Self::GWeight(v) => weights_gc(ops).0 > v,
            Self::CWeight(v) => weights_gc(ops).1 > v,
            Self::TotalWeight(v) => {
                let (g, c) = weights_gc(ops);
                g + c > v
            }
            Self::MajoranaWeightPaired(v) => {
                let (g, c) = weights_gc(ops);
                g > 0 && g + 2 * c > v
            }
            Self::TotalWeightPaired(v) => {
                let (g, c) = weights_gc(ops);
                g > 0 && g + c > v
            }
            Self::NoTruncation => false,
        }
    }
}

impl<const W: usize> CoefficientWeights
    for [crate::basis::gc_operators::GcOperator<SpinOrbitalBitString<W>>]
{
    /// Check whether this operator string is the identity.
    fn is_identity(&self) -> bool {
        self.is_empty()
    }
    /// Return the summed G and C weights.
    fn coefficient_weights(&self) -> (u32, u32) {
        weights_gc(self)
    }
}
impl<
    const W: usize,
    A: smallvec::Array<Item = crate::basis::gc_operators::GcOperator<SpinOrbitalBitString<W>>>,
> CoefficientWeights for smallvec::SmallVec<A>
{
    /// Check whether this operator string is the identity.
    fn is_identity(&self) -> bool {
        self.is_empty()
    }
    /// Return the summed G and C weights.
    fn coefficient_weights(&self) -> (u32, u32) {
        weights_gc(self)
    }
}
impl<const W: usize> CoefficientWeights
    for Vec<crate::basis::gc_operators::GcOperator<SpinOrbitalBitString<W>>>
{
    /// Check whether this operator string is the identity.
    fn is_identity(&self) -> bool {
        self.is_empty()
    }
    /// Return the summed G and C weights.
    fn coefficient_weights(&self) -> (u32, u32) {
        weights_gc(self)
    }
}
impl<const W: usize, const N: usize> CoefficientWeights
    for [crate::basis::gc_operators::GcOperator<SpinOrbitalBitString<W>>; N]
{
    /// Check whether this operator string is the identity.
    fn is_identity(&self) -> bool {
        self.is_empty()
    }
    /// Return the summed G and C weights.
    fn coefficient_weights(&self) -> (u32, u32) {
        weights_gc(self)
    }
}
impl<const W: usize> CoefficientWeights for crate::basis::quinary::string::QuinaryString<W> {
    /// Check whether this operator string is the identity.
    fn is_identity(&self) -> bool {
        self.operators().next().is_none()
    }
    /// Return the summed G and C weights.
    fn coefficient_weights(&self) -> (u32, u32) {
        weights_gc(self)
    }
}

/// Future-generator index sets and reference occupations used for dooming.
/// Build once per propagation step and share across terms.
pub(crate) struct DoomingIndexSetsGc<const W: usize = 2> {
    pub(crate) all_future_indices: SpinOrbitalBitString<W>, // every index used by any future generator (for the G test)
    pub(crate) future_lower_indices: SpinOrbitalBitString<W>, // 𝓑_k: union of the future generators' virtual (lower) sides
    pub(crate) future_upper_indices: SpinOrbitalBitString<W>, // 𝓐_k: union of the future generators' occupied (upper) sides
    pub(crate) occupied_indices: Option<SpinOrbitalBitString<W>>, // the occupied spin orbitals (None ⇒ skip the C test)
}

impl<const W: usize> DoomingIndexSetsGc<W> {
    /// Collect future-generator indices and optional reference occupations.
    /// Return `None` when `future_generators` is not provided.
    pub(crate) fn build(
        future_generators: Option<&[GOperator<SpinOrbitalBitString<W>>]>,
        occupied_orbitals: Option<&[u16]>,
    ) -> Option<Self> {
        let fg = future_generators?;
        let mut all = SpinOrbitalBitString::<W>::empty();
        let mut lower = SpinOrbitalBitString::<W>::empty();
        let mut upper = SpinOrbitalBitString::<W>::empty();
        for g in fg {
            let gl = g.lower;
            let gu = g.upper;
            lower = lower.or(gl);
            upper = upper.or(gu);
            all = all.or(gl).or(gu);
        }
        let occ = occupied_orbitals.map(|o| {
            let v: Vec<i64> = o.iter().map(|&x| x as i64).collect();
            SpinOrbitalBitString::<W>::from_indices(&v)
        });
        Some(DoomingIndexSetsGc {
            all_future_indices: all,
            future_lower_indices: lower,
            future_upper_indices: upper,
            occupied_indices: occ,
        })
    }
}
