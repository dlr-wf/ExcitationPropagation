//! Fixed representation of reduced quinary operator strings.

use crate::basis::gc_operators::{GcOperator, GcOperatorString, SpinOrbitalBitString};
use crate::operator::{COperator, GOperator};

/// A complete quinary operator string containing at most one G and one C operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct QuinaryString<const W: usize = 2> {
    pub(crate) g_lower: SpinOrbitalBitString<W>,
    pub(crate) g_upper: SpinOrbitalBitString<W>,
    pub(crate) c_lower: SpinOrbitalBitString<W>,
    pub(crate) c_upper: SpinOrbitalBitString<W>,
    pub(crate) g_sign: i8,
    pub(crate) c_sign: i8,
}

impl<const W: usize> Default for QuinaryString<W> {
    /// Create the identity string with canonical absent operator signs.
    fn default() -> Self {
        Self {
            g_lower: SpinOrbitalBitString::<W>::empty(),
            g_upper: SpinOrbitalBitString::<W>::empty(),
            c_lower: SpinOrbitalBitString::<W>::empty(),
            c_upper: SpinOrbitalBitString::<W>::empty(),
            g_sign: 1,
            c_sign: 1,
        }
    }
}

impl<const W: usize> QuinaryString<W> {
    /// Construct a reduced string from its nonempty canonical operators.
    /// Supply at most 1 G and 1 C operator with disjoint spin-orbital index sets and signs ±1.
    /// Each operator's lower set must contain its smallest index.
    /// Panics for an empty operator or a repeated G or C kind.
    pub(crate) fn from_operators(
        operators: impl IntoIterator<Item = GcOperator<SpinOrbitalBitString<W>>>,
    ) -> Self {
        // Place each operator in its basis-specific fields and reject unreduced input strings.
        let mut result = Self::default();
        for op in operators {
            assert!(
                !op.lower().is_empty() || !op.upper().is_empty(),
                "apply empty operators to the prefactor before constructing a quinary string"
            );
            let (lower, upper, sign) = match op.is_g() {
                true => (&mut result.g_lower, &mut result.g_upper, &mut result.g_sign),
                false => (&mut result.c_lower, &mut result.c_upper, &mut result.c_sign),
            };
            assert!(
                lower.is_empty() && upper.is_empty(),
                "quinary strings require reduced operators"
            );
            *lower = op.lower();
            *upper = op.upper();
            *sign = op.sign();
        }
        result
    }

    /// Visit the canonical operators in their operator string order.
    pub(crate) fn operators(
        self,
    ) -> impl Iterator<Item = GcOperator<SpinOrbitalBitString<W>>> + Clone {
        let g = (!self.g_lower.is_empty() || !self.g_upper.is_empty()).then_some(GcOperator::G(
            // G(self.g_sign)_{self.g_lower}^{self.g_upper}
            GOperator {
                sign: self.g_sign,
                lower: self.g_lower,
                upper: self.g_upper,
            },
        ));
        let c = (!self.c_lower.is_empty() || !self.c_upper.is_empty()).then_some(GcOperator::C(
            // C(self.c_sign)_{self.c_lower}^{self.c_upper}
            COperator {
                sign: self.c_sign,
                lower: self.c_lower,
                upper: self.c_upper,
            },
        ));
        let ordered = if self.g_lower.min() < self.c_lower.min() {
            [g, c]
        } else {
            [c, g]
        };
        ordered.into_iter().flatten()
    }
}

impl<const W: usize> GcOperatorString<W> for QuinaryString<W> {
    /// Visit at most 1 G and 1 C directly from the quinary fields.
    fn operators(&self) -> impl Iterator<Item = GcOperator<SpinOrbitalBitString<W>>> + Clone {
        (*self).operators()
    }
}

impl<const W: usize> QuinaryString<W> {
    /// Read the G operator when its indices are nonempty.
    pub(crate) fn g_operator(self) -> Option<GOperator<SpinOrbitalBitString<W>>> {
        // G(self.g_sign)_{self.g_lower}^{self.g_upper}
        (!self.g_lower.is_empty() || !self.g_upper.is_empty()).then_some(GOperator {
            sign: self.g_sign,
            lower: self.g_lower,
            upper: self.g_upper,
        })
    }

    /// Read the C operator when its indices are nonempty.
    pub(crate) fn c_operator(self) -> Option<COperator<SpinOrbitalBitString<W>>> {
        // C(self.c_sign)_{self.c_lower}^{self.c_upper}
        (!self.c_lower.is_empty() || !self.c_upper.is_empty()).then_some(COperator {
            sign: self.c_sign,
            lower: self.c_lower,
            upper: self.c_upper,
        })
    }
}
