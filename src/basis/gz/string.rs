//! The minimal G/Z (parity) basis.

#[cfg(test)]
use super::algebra::*;
use crate::truncation::CoefficientWeights;

use crate::operator::{GOperator, ZString};
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use std::hash::Hash;

/// One operator string in the GZ basis: `G(g_sign)_{g_lower}^{g_upper} · Z^z`.
/// G lower and upper indices are disjoint, and no G index belongs to Z.
/// The G sign is ±1 and must be +1 when no G operator is present.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct GzString<const W: usize> {
    pub g_lower: SpinOrbitalBitString<W>,
    pub g_upper: SpinOrbitalBitString<W>,
    pub z: ZString<W>,
    pub g_sign: i8,
}

impl<const W: usize> GzString<W> {
    /// Check whether the string contains a G operator.
    #[inline]
    pub fn has_g(&self) -> bool {
        !(self.g_lower.is_empty() && self.g_upper.is_empty())
    }
    /// Read the G operator when its indices are nonempty.
    #[inline]
    pub(crate) fn g_operator(&self) -> Option<GOperator<SpinOrbitalBitString<W>>> {
        // G(self.g_sign)_{self.g_lower}^{self.g_upper}
        self.has_g().then_some(GOperator {
            sign: self.g_sign,
            lower: self.g_lower,
            upper: self.g_upper,
        })
    }
    /// Total index count of the G operator (`|g_lower| + |g_upper|`).
    #[inline]
    pub fn g_weight(&self) -> u32 {
        self.g_lower.count() + self.g_upper.count()
    }
    /// Return the Z weight, equal to the Z-length `|r|` of this string.
    #[inline]
    pub fn z_weight(&self) -> u32 {
        self.z.0.count()
    }
    /// Return the Majorana weight, equal to G weight plus twice Z weight.
    #[inline]
    pub fn majorana_weight(&self) -> u32 {
        self.g_weight() + 2 * self.z_weight()
    }
    /// In debug builds, require disjoint G index sets and disjoint G and Z indices.
    /// Require a G sign of ±1, normalized to +1 when no G operator is present.
    pub fn debug_check(&self) {
        debug_assert!(
            !self.g_lower.overlaps(self.g_upper),
            "GzString invariant violated: g_lower and g_upper overlap"
        );
        debug_assert!(
            !self.g_lower.or(self.g_upper).overlaps(self.z.0),
            "GzString invariant violated: G indices overlap Z indices"
        );
        debug_assert!(
            self.g_sign == 1 || self.g_sign == -1,
            "GzString invariant violated: g_sign not ±1"
        );
        debug_assert!(
            self.has_g() || self.g_sign == 1,
            "GzString invariant violated: g_sign not normalized to +1 for a G-less operator"
        );
    }
}

#[cfg(test)]
#[path = "tests/types_oracle.rs"]
pub(crate) mod oracle;

#[cfg(test)]
#[path = "tests/types.rs"]
mod tests;

impl<const W: usize> CoefficientWeights for GzString<W> {
    /// Check for the identity, the term with no G operator and no Z operators.
    #[inline]
    fn is_identity(&self) -> bool {
        !self.has_g() && self.z.0.is_empty()
    }

    /// Return the G weight and the Z weight.
    #[inline]
    fn coefficient_weights(&self) -> (u32, u32) {
        (self.g_weight(), self.z_weight())
    }
}

impl<const W: usize> GzString<W> {
    /// Copy this string to a representation with enough words for every index.
    pub(crate) fn resized<const TO: usize>(self) -> GzString<TO> {
        GzString {
            g_lower: self.g_lower.resized(),
            g_upper: self.g_upper.resized(),
            g_sign: self.g_sign,
            // Z_{self.z.0}
            z: crate::operator::ZString(self.z.0.resized()),
        }
    }
}
