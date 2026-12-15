//! Single-operator interning used by tests.

use super::OperatorTable;
use crate::basis::gc_hashing::hash_bitop;
use crate::basis::gc_operators::GcOperator;
use crate::basis::gc_operators::SpinOrbitalBitString;

impl OperatorTable {
    /// Reuse an equal operator or store the supplied operator and return its ID.
    #[inline]
    pub(crate) fn intern(&mut self, operator: GcOperator<SpinOrbitalBitString>) -> u32 {
        self.intern_hashed(operator, hash_bitop(&operator))
    }
}
