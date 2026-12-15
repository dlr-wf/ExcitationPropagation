//! Encode explicit operator contributions in the quinary basis.

use crate::basis::gc_term_tables::SymbolicTermsGc;
use crate::coefficient::Coeff;
use crate::operator::OperatorStringWithCoeff;

/// Canonicalize explicit contributions and merge them into quinary terms.
pub(crate) fn from_raw_terms<C: Coeff, const W: usize>(
    terms: Vec<OperatorStringWithCoeff>,
) -> SymbolicTermsGc<C, W> {
    // Apply the common G/C input rules with the fixed quinary representation.
    crate::basis::gc_from_operator::encode_raw_terms(terms, crate::basis::Basis::Quinary)
}
