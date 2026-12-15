//! G and C operators with ordered or compact spin-orbital indices.

use crate::operator::Operator;
use crate::operator::{COperator, GOperator};
use smallvec::SmallVec;

use crate::spin_orbital_bit_string::SpinOrbitalBitString as GenericSpinOrbitalBitString;
pub(crate) type SpinOrbitalBitString<const W: usize = 2> = GenericSpinOrbitalBitString<W>;
/// A G or C operator whose index representation is selected by `I`.
/// Ordered index lists preserve fermionic reordering signs during construction.
/// Compact spin-orbital bit strings are used during propagation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum GcOperator<I> {
    G(GOperator<I>),
    C(COperator<I>),
}

impl<I> GcOperator<I> {
    /// Construct a G operator when `is_g` is true or a C operator otherwise.
    /// Use `sign` as its relative sign and preserve `lower` and `upper` in their supplied order.
    pub(crate) fn new(is_g: bool, sign: i8, lower: I, upper: I) -> Self {
        if is_g {
            // G(sign)_{lower}^{upper}
            Self::G(GOperator { sign, lower, upper })
        } else {
            // C(sign)_{lower}^{upper}
            Self::C(COperator { sign, lower, upper })
        }
    }

    /// Check whether this is a G operator.
    #[inline]
    pub(crate) fn is_g(&self) -> bool {
        matches!(self, Self::G(_))
    }

    /// Read the operator's relative sign.
    #[inline]
    pub(crate) fn sign(&self) -> i8 {
        match self {
            Self::G(op) => op.sign,
            Self::C(op) => op.sign,
        }
    }
}

impl<const W: usize> GcOperator<SpinOrbitalBitString<W>> {
    /// Read the lower spin-orbital indices without allocating.
    #[inline]
    pub(crate) fn lower(&self) -> SpinOrbitalBitString<W> {
        match self {
            Self::G(op) => op.lower,
            Self::C(op) => op.lower,
        }
    }

    /// Read the upper spin-orbital indices without allocating.
    #[inline]
    pub(crate) fn upper(&self) -> SpinOrbitalBitString<W> {
        match self {
            Self::G(op) => op.upper,
            Self::C(op) => op.upper,
        }
    }
}

impl<I: std::hash::Hash> std::hash::Hash for GcOperator<I> {
    /// Hash the G/C tag, sign, and indices in operator order.
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // Keep the G and C tags distinct when their signs and indices agree.
        let tag: isize = if self.is_g() { 0 } else { 1 };
        tag.hash(state);
        self.sign().hash(state);
        match self {
            Self::G(op) => {
                op.lower.hash(state);
                op.upper.hash(state);
            }
            Self::C(op) => {
                op.lower.hash(state);
                op.upper.hash(state);
            }
        }
    }
}

impl GcOperator<Vec<i64>> {
    /// Borrow the ordered lower spin-orbital indices without changing their order.
    pub(crate) fn lower(&self) -> &[i64] {
        match self {
            Self::G(op) => &op.lower,
            Self::C(op) => &op.lower,
        }
    }

    /// Borrow the ordered upper spin-orbital indices without changing their order.
    pub(crate) fn upper(&self) -> &[i64] {
        match self {
            Self::G(op) => &op.upper,
            Self::C(op) => &op.upper,
        }
    }
}

impl TryFrom<Operator> for GcOperator<Vec<i64>> {
    type Error = Operator;

    /// Move the G or C operator in `op` into ordered G/C input without changing its indices.
    /// Return an N or Z operator unchanged as `Err`.
    fn try_from(op: Operator) -> Result<Self, Self::Error> {
        match op {
            Operator::G(g) => Ok(Self::G(g)),
            Operator::C(c) => Ok(Self::C(c)),
            Operator::N(_) | Operator::Z(_) => Err(op),
        }
    }
}

impl From<GcOperator<Vec<i64>>> for Operator {
    /// Move the ordered G/C operator `op` into the mixed operator representation.
    fn from(op: GcOperator<Vec<i64>>) -> Self {
        match op {
            GcOperator::G(g) => Self::G(g),
            GcOperator::C(c) => Self::C(c),
        }
    }
}

impl<const W: usize> GcOperator<SpinOrbitalBitString<W>> {
    /// Encode a canonical G or C operator whose indices fit in `W` words.
    #[inline]
    pub(crate) fn from_op(op: &Operator) -> Self {
        assert!(
            matches!(op, Operator::G(_) | Operator::C(_)),
            "GC strings require G or C operators"
        );
        assert!(
            op.lower()
                .iter()
                .chain(op.upper())
                .all(|&i| (0..(64 * W) as i64).contains(&i)),
            "GC index exceeds the selected spin-orbital word count"
        );
        Self::new(
            op.is_g(),
            op.sign(),
            SpinOrbitalBitString::<W>::from_indices(op.lower()),
            SpinOrbitalBitString::<W>::from_indices(op.upper()),
        )
    }

    /// Decode compact G/C indices for construction or inspection.
    #[inline]
    pub(crate) fn to_op(&self) -> Operator {
        if self.is_g() {
            // G(self.sign())_{self.lower()}^{self.upper()}
            Operator::G(GOperator {
                sign: self.sign(),
                lower: self.lower().to_indices(),
                upper: self.upper().to_indices(),
            })
        } else {
            // C(self.sign())_{self.lower()}^{self.upper()}
            Operator::C(COperator {
                sign: self.sign(),
                lower: self.lower().to_indices(),
                upper: self.upper().to_indices(),
            })
        }
    }
}

/// Decode compact operators for construction or inspection.
#[inline]
pub(crate) fn decode_ops<const W: usize>(
    v: &[GcOperator<SpinOrbitalBitString<W>>],
) -> Vec<Operator> {
    v.iter().map(GcOperator::to_op).collect()
}

/// Access actual G/C indices without converting a basis string to another representation.
pub(crate) trait GcOperatorString<const W: usize = 2> {
    /// Visit individual operators in their string order.
    fn operators(&self) -> impl Iterator<Item = GcOperator<SpinOrbitalBitString<W>>> + Clone;

    /// Borrow contiguous operators when the representation already provides them.
    fn operator_slice(&self) -> Option<&[GcOperator<SpinOrbitalBitString<W>>]> {
        None
    }
}

impl<const W: usize> GcOperatorString<W> for [GcOperator<SpinOrbitalBitString<W>>] {
    /// Borrow existing contiguous operators without copying them for CI cache lookups.
    fn operator_slice(&self) -> Option<&[GcOperator<SpinOrbitalBitString<W>>]> {
        Some(self)
    }

    /// Copy the compact operators from a borrowed sequence.
    fn operators(&self) -> impl Iterator<Item = GcOperator<SpinOrbitalBitString<W>>> + Clone {
        self.iter().copied()
    }
}

impl<A: smallvec::Array<Item = GcOperator<SpinOrbitalBitString<W>>>, const W: usize>
    GcOperatorString<W> for SmallVec<A>
{
    /// Borrow existing contiguous operators without copying them for CI cache lookups.
    fn operator_slice(&self) -> Option<&[GcOperator<SpinOrbitalBitString<W>>]> {
        Some(self)
    }

    /// Visit the inline or allocated operators without changing their representation.
    fn operators(&self) -> impl Iterator<Item = GcOperator<SpinOrbitalBitString<W>>> + Clone {
        self.iter().copied()
    }
}

impl<const W: usize> GcOperatorString<W> for Vec<GcOperator<SpinOrbitalBitString<W>>> {
    /// Borrow existing contiguous operators without copying them for CI cache lookups.
    fn operator_slice(&self) -> Option<&[GcOperator<SpinOrbitalBitString<W>>]> {
        Some(self)
    }

    /// Visit operators in the construction sequence.
    fn operators(&self) -> impl Iterator<Item = GcOperator<SpinOrbitalBitString<W>>> + Clone {
        self.iter().copied()
    }
}

impl<const N: usize, const W: usize> GcOperatorString<W>
    for [GcOperator<SpinOrbitalBitString<W>>; N]
{
    /// Borrow existing contiguous operators without copying them for CI cache lookups.
    fn operator_slice(&self) -> Option<&[GcOperator<SpinOrbitalBitString<W>>]> {
        Some(self)
    }

    /// Visit operators in a fixed-size sequence.
    fn operators(&self) -> impl Iterator<Item = GcOperator<SpinOrbitalBitString<W>>> + Clone {
        self.iter().copied()
    }
}

#[cfg(test)]
#[path = "tests/gc_operator_test_helpers.rs"]
mod test_helpers;

#[cfg(test)]
#[path = "tests/gc_operators.rs"]
mod tests;
