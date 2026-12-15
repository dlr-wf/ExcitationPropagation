//! Numeric term maintenance used by tests.

use super::Coeff;

use super::{Basis, NumericTermsGc};

impl<C: Coeff> NumericTermsGc<C> {
    /// Rebuild lookups after term indices change.
    pub(crate) fn rebuild_op_table(&mut self) {
        match self {
            Self::Ternary(t) => t.rebuild_op_table(),
            Self::Quinary(_) => {}
        }
    }
}

impl<C: Coeff> NumericTermsGc<C> {
    /// Convert numeric terms to the requested GC basis, reducing strings when targeting Quinary.
    pub(crate) fn into_basis(self, basis: Basis) -> Self {
        if self.basis() == basis {
            return self;
        }
        let mut target = Self::with_basis(basis);
        for term in self.all_terms() {
            if basis == Basis::Quinary {
                for (prefactor, ops) in
                    crate::basis::quinary::algebra::reduce_op_string_bits(&term.ops)
                {
                    target.insert_or_add(ops, term.coeff.mul_real(prefactor));
                }
            } else {
                target.insert_or_add(term.ops, term.coeff);
            }
        }
        target
    }
}
