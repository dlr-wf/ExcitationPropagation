use crate::basis::gc_operators::{GcOperator, SpinOrbitalBitString};
use crate::operator::GOperator;

impl GcOperator<SpinOrbitalBitString> {
    /// Extract a G payload when the operator is G.
    pub(crate) fn g(self) -> Option<GOperator<SpinOrbitalBitString>> {
        match self {
            Self::G(g) => Some(g),
            Self::C(_) => None,
        }
    }
}
