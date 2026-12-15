//! Numeric and symbolic GC terms shared by the ternary and quinary bases.

use crate::basis::Basis;
use crate::basis::gc_canonical::canonicalize_op_string;
use crate::basis::gc_operator_strings::OperatorStringStorage;
use crate::basis::gc_operator_strings::SymbolicOperatorStrings;
use crate::basis::gc_operators::{GcOperator, SpinOrbitalBitString, decode_ops};
use crate::basis::quinary::numeric::NumericTermsQuinary;
use crate::basis::ternary::numeric::NumericTermsTernary;
use crate::coefficient::Coeff;
use crate::operator::Operator;
use crate::trig::{TRIG_ROOT, TrigFunction, TrigTree};
use smallvec::SmallVec;

/// A propagation branch awaiting merging with the symbolic terms.
/// Each `expression_contributions` tuple contains an existing expression leaf ID,
/// a trig_function to multiply that expression by, and its numeric coefficient contribution.
pub(crate) struct PendingTerm<C: Coeff, S> {
    pub ops: S,
    pub expression_contributions: Vec<(u32, TrigFunction, C)>,
}

#[derive(Clone, Debug)]
pub(crate) struct SymbolicTermGc<C: Coeff> {
    pub ops_id: u32,
    pub coeffs: Vec<C>,
    pub trig_leaves: Vec<u32>,
}

impl<C: Coeff> SymbolicTermGc<C> {
    /// Number of (coeff, trig_leaf) pairs.
    #[inline]
    pub(crate) fn n_pairs(&self) -> usize {
        self.trig_leaves.len()
    }
}

/// Symbolic coefficient and expression storage with a fixed operator representation.
#[derive(Clone, Debug)]
pub(crate) struct SymbolicTermsStorageGc<C: Coeff, P: OperatorStringStorage<W>, const W: usize = 2>
{
    pub(crate) terms: Vec<SymbolicTermGc<C>>,
    pub(crate) trig: TrigTree,
    pub(crate) ops: SymbolicOperatorStrings<P, W>,
}

/// Symbolic terms using the selected basis's concrete representation.
#[derive(Clone, Debug)]
pub(crate) enum SymbolicTermsGc<C: Coeff, const W: usize = 2> {
    Ternary(crate::basis::ternary::symbolic::SymbolicTermsTernary<C, W>),
    Quinary(crate::basis::quinary::symbolic::SymbolicTermsQuinary<C, W>),
}

/// One symbolic string with borrowed coefficients and trig-expression leaves.
pub(crate) struct SymbolicTermViewGc<'a, C: Coeff, const W: usize = 2> {
    pub(crate) operators: SmallVec<[GcOperator<SpinOrbitalBitString<W>>; 2]>,
    pub(crate) coeffs: &'a [C],
    pub(crate) trig_leaves: &'a [u32],
}

impl<C: Coeff, const W: usize> SymbolicTermViewGc<'_, C, W> {
    /// Count coefficient and expression pairs for this string.
    pub(crate) fn n_pairs(&self) -> usize {
        self.coeffs.len()
    }
}

impl<C: Coeff, const W: usize> Default for SymbolicTermsGc<C, W> {
    /// Create empty ternary terms.
    fn default() -> Self {
        Self::empty()
    }
}

impl<C: Coeff, const W: usize> SymbolicTermsGc<C, W> {
    /// Create empty ternary terms.
    pub(crate) fn empty() -> Self {
        Self::with_basis(Basis::Ternary)
    }

    /// Create empty terms directly in the selected GC basis.
    pub(crate) fn with_basis(basis: Basis) -> Self {
        match basis {
            Basis::Ternary => Self::Ternary(crate::basis::ternary::symbolic::SymbolicTermsTernary(
                SymbolicTermsStorageGc {
                    terms: Vec::new(),
                    trig: TrigTree::new(),
                    ops: SymbolicOperatorStrings::<_, W>::default(),
                },
            )),
            Basis::Quinary => Self::Quinary(Default::default()),
            _ => panic!("GC terms require Ternary or Quinary"),
        }
    }

    /// Return the selected operator basis.
    pub(crate) fn basis(&self) -> Basis {
        match self {
            Self::Ternary(_) => Basis::Ternary,
            Self::Quinary(_) => Basis::Quinary,
        }
    }

    /// Borrow the expression tree belonging to these terms.
    pub(crate) fn trig(&self) -> &TrigTree {
        match self {
            Self::Ternary(t) => &t.0.trig,
            Self::Quinary(t) => &t.trig,
        }
    }

    /// Replace the expression tree with `trig`, preserving all expression leaf IDs.
    pub(crate) fn set_trig(&mut self, trig: TrigTree) {
        match self {
            Self::Ternary(t) => t.0.trig = trig,
            Self::Quinary(t) => t.trig = trig,
        }
    }

    /// Visit strings directly, borrowing coefficient pairs from their concrete representation.
    pub(crate) fn iter(&self) -> Box<dyn Iterator<Item = SymbolicTermViewGc<'_, C, W>> + '_> {
        match self {
            Self::Ternary(t) => Box::new(t.0.terms.iter().map(|term| SymbolicTermViewGc {
                operators: t.0.ops.compact_operators(term.ops_id).collect(),
                coeffs: &term.coeffs,
                trig_leaves: &term.trig_leaves,
            })),
            Self::Quinary(t) => {
                Box::new(t.terms.iter().map(|(string, pairs)| SymbolicTermViewGc {
                    operators: string.operators().collect(),
                    coeffs: pairs.coefficients(),
                    trig_leaves: pairs.leaves(),
                }))
            }
        }
    }

    /// Merge `coefficient` for `operators` and the expression identified by `leaf`.
    pub(crate) fn add(&mut self, operators: Vec<Operator>, leaf: u32, coefficient: C) {
        match self {
            Self::Ternary(t) => {
                // Intern the string and find its term without assuming IDs remain contiguous after truncation.
                let previous_strings = t.0.ops.len();
                let id = t.0.ops.intern(operators);
                let index = if t
                    .0
                    .terms
                    .get(id as usize)
                    .is_some_and(|term| term.ops_id == id)
                {
                    Some(id as usize)
                } else if id as usize >= previous_strings {
                    None
                } else {
                    t.0.terms.iter().position(|term| term.ops_id == id)
                };
                if let Some(index) = index {
                    let term = &mut t.0.terms[index];
                    if let Some(index) = term.trig_leaves.iter().position(|&value| value == leaf) {
                        term.coeffs[index] = term.coeffs[index].add(coefficient);
                    } else {
                        term.trig_leaves.push(leaf);
                        term.coeffs.push(coefficient);
                    }
                } else {
                    t.0.terms.push(SymbolicTermGc {
                        ops_id: id,
                        coeffs: vec![coefficient],
                        trig_leaves: vec![leaf],
                    });
                }
            }
            Self::Quinary(t) => {
                // Preserve nonzero coefficients even when their squared magnitudes underflow.
                let string = crate::basis::quinary::string::QuinaryString::<W>::from_operators(
                    operators.iter().map(GcOperator::from_op),
                );
                t.terms.get_or_insert_default(string).add(leaf, coefficient);
            }
        }
    }

    /// Copy operator strings into `basis`, preserving their coefficient pairs and expression tree.
    pub(crate) fn to_basis(&self, basis: Basis) -> Self {
        if basis == self.basis() {
            return self.clone();
        }
        if basis == Basis::Quinary {
            return crate::basis::quinary::algebra::reduce_prop_terms(self, 0.0);
        }

        // Copy expressions without changing their leaf IDs or evaluating any angles.
        let mut out = Self::with_basis(basis);
        out.set_trig(self.trig().clone());
        for term in self.iter() {
            let ops: Vec<_> = term.operators.iter().map(GcOperator::to_op).collect();
            for (&leaf, &coefficient) in term.trig_leaves.iter().zip(term.coeffs) {
                out.add(ops.clone(), leaf, coefficient);
            }
        }
        out
    }

    /// Canonicalize input strings and construct expressions directly in `basis`.
    pub(crate) fn from_constant_strings_with_basis(
        strings: impl IntoIterator<Item = (Vec<Operator>, C)>,
        basis: Basis,
    ) -> Self {
        let mut out = Self::with_basis(basis);
        for (operators, coefficient) in strings {
            let Some((prefactor, operators)) = canonicalize_op_string(
                operators
                    .into_iter()
                    .map(GcOperator::try_from)
                    .collect::<Result<Vec<_>, _>>()
                    .expect("GC construction requires G or C operators"),
            ) else {
                continue;
            };
            if basis == Basis::Quinary {
                for (value, ops) in crate::basis::quinary::algebra::reduce_op_string(&operators) {
                    out.add(
                        ops.into_iter().map(Into::into).collect(),
                        TRIG_ROOT,
                        coefficient.mul_real(prefactor * value),
                    );
                }
            } else {
                out.add(
                    operators.into_iter().map(Into::into).collect(),
                    TRIG_ROOT,
                    coefficient.mul_real(prefactor),
                );
            }
        }
        if basis == Basis::Quinary {
            out.remove_zeros();
        }
        out
    }

    /// Remove coefficient pairs equal to zero and strings with no pairs.
    pub(crate) fn remove_zeros(&mut self) {
        match self {
            Self::Ternary(t) => {
                for term in &mut t.0.terms {
                    let mut index = 0;
                    while index < term.coeffs.len() {
                        if term.coeffs[index].norm_sqr() == 0.0 {
                            term.coeffs.remove(index);
                            term.trig_leaves.remove(index);
                        } else {
                            index += 1;
                        }
                    }
                }
                t.0.terms.retain(|term| !term.coeffs.is_empty());
            }
            Self::Quinary(t) => t.terms.filter_entries(|_, pairs| {
                pairs.truncate(0.0);
                pairs.len() != 0
            }),
        }
    }

    /// Count distinct operator strings.
    pub(crate) fn n_ops(&self) -> usize {
        match self {
            Self::Ternary(t) => t.0.terms.len(),
            Self::Quinary(t) => t.terms.len(),
        }
    }

    /// Count coefficient and expression pairs.
    pub(crate) fn n_pairs(&self) -> usize {
        match self {
            Self::Ternary(t) => t.0.terms.iter().map(SymbolicTermGc::n_pairs).sum(),
            Self::Quinary(t) => t.terms.values().map(|pairs| pairs.len()).sum(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct NumericTermGc<C: Coeff, const W: usize = 2> {
    pub ops: SmallVec<[GcOperator<SpinOrbitalBitString<W>>; 2]>,
    pub coeff: C,
}

impl<C: Coeff, const W: usize> From<NumericTermsGc<C, W>> for SymbolicTermsGc<C, W> {
    /// Convert numeric coefficients into constant symbolic expressions.
    fn from(value: NumericTermsGc<C, W>) -> Self {
        let mut out = Self::with_basis(value.basis());
        for term in value.all_terms() {
            out.add(decode_ops(&term.ops), TRIG_ROOT, term.coeff);
        }
        out
    }
}

/// Basis-specific numeric storage with one dispatch per propagation call.
#[derive(Clone, Debug)]
pub(crate) enum NumericTermsGc<C: Coeff, const W: usize = 2> {
    Ternary(NumericTermsTernary<C, W>),
    Quinary(NumericTermsQuinary<C, W>),
}

impl<C: Coeff, const W: usize> Default for NumericTermsGc<C, W> {
    /// Create empty Ternary numeric terms.
    fn default() -> Self {
        Self::empty()
    }
}

impl<C: Coeff, const W: usize> FromIterator<NumericTermGc<C, W>> for NumericTermsGc<C, W> {
    /// Merge input operator strings into Ternary numeric terms.
    fn from_iter<I: IntoIterator<Item = NumericTermGc<C, W>>>(iter: I) -> Self {
        let mut terms = Self::empty();
        for term in iter {
            terms.insert_or_add(term.ops, term.coeff);
        }
        terms
    }
}

impl<C: Coeff, const W: usize> NumericTermsGc<C, W> {
    /// Create empty Ternary numeric terms.
    pub(crate) fn empty() -> Self {
        Self::with_basis(Basis::Ternary)
    }
    /// Select operator IDs for Ternary and complete operator strings for Quinary.
    pub(crate) fn with_basis(basis: Basis) -> Self {
        match basis {
            Basis::Ternary => Self::Ternary(NumericTermsTernary::<C, W>::empty()),
            Basis::Quinary => Self::Quinary(NumericTermsQuinary::<C, W>::empty()),
            _ => panic!("GC storage requires Ternary or Quinary"),
        }
    }
    /// Return the basis used for numeric operator string storage.
    pub(crate) fn basis(&self) -> Basis {
        match self {
            Self::Ternary(_) => Basis::Ternary,
            Self::Quinary(_) => Basis::Quinary,
        }
    }
    /// Merge matching operator strings using basis-specific storage.
    pub(crate) fn insert_or_add(
        &mut self,
        ops: impl IntoIterator<Item = GcOperator<SpinOrbitalBitString<W>>>,
        coeff: C,
    ) {
        match self {
            Self::Ternary(t) => t.insert_or_add(ops, coeff),
            Self::Quinary(t) => t.insert_or_add(ops, coeff),
        }
    }
    /// Count distinct stored operator strings.
    pub(crate) fn n_ops(&self) -> usize {
        match self {
            Self::Ternary(t) => t.n_ops(),
            Self::Quinary(t) => t.n_ops(),
        }
    }
    /// Copy each numeric operator string with its coefficient.
    pub(crate) fn all_terms(&self) -> impl Iterator<Item = NumericTermGc<C, W>> {
        let (a, b) = match self {
            Self::Ternary(t) => (Some(t), None),
            Self::Quinary(t) => (None, Some(t)),
        };
        a.into_iter()
            .flat_map(|terms| terms.all_terms())
            .chain(b.into_iter().flat_map(|terms| terms.all_terms()))
    }
    /// Remove zero coefficients and rebuild the affected lookups.
    pub(crate) fn remove_zeros(&mut self) {
        match self {
            Self::Ternary(t) => t.remove_zeros(),
            Self::Quinary(t) => t.remove_zeros(),
        }
    }
}

#[cfg(test)]
#[path = "tests/gc_terms_test_support.rs"]
mod test_support;

#[cfg(test)]
#[path = "tests/gc_terms.rs"]
mod numeric_terms_tests;
