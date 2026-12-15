//! Complete ternary strings with arbitrary numbers of G and C operators.

use crate::basis::gc_operators::GcOperator;
use crate::basis::gc_operators::SpinOrbitalBitString;
use smallvec::SmallVec;

/// A complete ternary string with arbitrary G-length and C-length.
pub(crate) type TernaryString<const W: usize = 2> =
    SmallVec<[GcOperator<SpinOrbitalBitString<W>>; 2]>;
