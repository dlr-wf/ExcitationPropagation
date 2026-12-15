use crate::basis::gc_operators::SpinOrbitalBitString;
use std::fmt::Debug;

use crate::basis::gc_operators::GcOperator;
#[cfg(test)]
use crate::basis::quinary::string::QuinaryString;

#[cfg(test)]
use crate::basis::Basis;
#[cfg(test)]
use crate::basis::ternary::operator_table::OperatorTable;
use crate::operator::Operator;

/// Store ordered operator strings directly or as IDs in a shared operator table.
pub(crate) trait OperatorStringStorage<const W: usize = 2>:
    Clone + Debug + Default + Send + Sync
{
    type OperatorString: Default + Clone + Debug + Eq + std::hash::Hash + Send + Sync;

    /// Encode `operators` as a complete string or IDs in the shared operator table.
    fn encode_operator_string(
        &mut self,
        operators: impl IntoIterator<Item = GcOperator<SpinOrbitalBitString<W>>>,
    ) -> Self::OperatorString;
    /// Visit full operators in their stored order.
    fn iter<'a>(
        &'a self,
        operator_string: &'a Self::OperatorString,
    ) -> impl Iterator<Item = GcOperator<SpinOrbitalBitString<W>>> + Clone;
}

/// Complete operator strings used by Quinary, with no individual operator table.
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct DirectOperatorStrings;

#[cfg(test)]
impl<const W: usize> OperatorStringStorage<W> for DirectOperatorStrings {
    type OperatorString = QuinaryString<W>;

    /// Encode `operators` directly as a reduced quinary string.
    fn encode_operator_string(
        &mut self,
        operators: impl IntoIterator<Item = GcOperator<SpinOrbitalBitString<W>>>,
    ) -> QuinaryString<W> {
        QuinaryString::<W>::from_operators(operators)
    }
    /// Iterate the directly stored operators in their canonical order.
    fn iter<'a>(
        &'a self,
        operator_string: &'a QuinaryString<W>,
    ) -> impl Iterator<Item = GcOperator<SpinOrbitalBitString<W>>> + Clone {
        operator_string.operators()
    }
}

/// Unique symbolic operator strings with full equality checks after hash matches.
#[derive(Clone, Debug, Default)]
pub(crate) struct SymbolicOperatorStrings<P: OperatorStringStorage<W>, const W: usize = 2> {
    storage: crate::operator_string_table::DenseStringTable<P::OperatorString, ()>,
    pool: P,
}

impl<P: OperatorStringStorage<W>, const W: usize> SymbolicOperatorStrings<P, W> {
    /// Count distinct operator strings used to distinguish a newly interned string.
    pub(crate) fn len(&self) -> usize {
        self.storage.len()
    }

    /// Intern operators and their operator string together, then reuse an equal operator string.
    pub(crate) fn intern(&mut self, ops: Vec<Operator>) -> u32 {
        let operator_string = self
            .pool
            .encode_operator_string(ops.iter().map(GcOperator::from_op));
        self.storage.intern_with(operator_string, || ())
    }

    /// Intern compact operators without decoding their indices into lists.
    pub(crate) fn intern_compact(
        &mut self,
        operators: impl IntoIterator<Item = GcOperator<SpinOrbitalBitString<W>>>,
    ) -> u32 {
        let operator_string = self.pool.encode_operator_string(operators);
        self.storage.intern_with(operator_string, || ())
    }

    /// Read compact operators for a symbolic propagation step.
    pub(crate) fn compact_operators(
        &self,
        id: u32,
    ) -> impl Iterator<Item = GcOperator<SpinOrbitalBitString<W>>> + Clone + '_ {
        self.pool.iter(self.storage.string(id))
    }

    /// Copy the indexed operator string into index-list operators.
    #[cfg(test)]
    pub(crate) fn get(&self, id: u32) -> Vec<Operator> {
        self.pool
            .iter(self.storage.string(id))
            .map(|op| op.to_op())
            .collect()
    }
}

#[cfg(test)]
impl<const W: usize> SymbolicOperatorStrings<DirectOperatorStrings, W> {
    /// Return the fixed quinary string at the supplied ID.
    pub(crate) fn get_quinary(&self, id: u32) -> crate::basis::quinary::string::QuinaryString<W> {
        *self.storage.string(id)
    }
}

/// Basis-specific storage for symbolic operator strings.
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) enum OperatorStringTable {
    Ternary(SymbolicOperatorStrings<OperatorTable, 2>),
    Quinary(SymbolicOperatorStrings<DirectOperatorStrings, 2>),
}

#[cfg(test)]
impl Default for OperatorStringTable {
    /// Create an empty Ternary symbolic operator string table.
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
impl OperatorStringTable {
    /// Create an empty Ternary operator table.
    pub(crate) fn new() -> Self {
        Self::with_basis(Basis::Ternary)
    }

    /// Select shared operators for Ternary and complete operator strings for Quinary.
    pub(crate) fn with_basis(basis: Basis) -> Self {
        match basis {
            Basis::Ternary => Self::Ternary(SymbolicOperatorStrings::<_, 2>::default()),
            Basis::Quinary => Self::Quinary(SymbolicOperatorStrings::<_, 2>::default()),
            _ => panic!("GC storage requires Ternary or Quinary"),
        }
    }

    /// Return the basis that determines how operator strings are stored.
    pub(crate) fn basis(&self) -> Basis {
        match self {
            Self::Ternary(_) => Basis::Ternary,
            Self::Quinary(_) => Basis::Quinary,
        }
    }

    /// Change operator string storage while preserving every operator string ID.
    pub(crate) fn set_basis(&mut self, basis: Basis) {
        if self.basis() == basis {
            return;
        }
        let n = match self {
            Self::Ternary(s) => s.storage.len(),
            Self::Quinary(s) => s.storage.len(),
        };
        let mut target = Self::with_basis(basis);
        for id in 0..n {
            assert_eq!(target.intern(self.get(id as u32)), id as u32);
        }
        *self = target;
    }

    /// Store an ordered operator string and return its collision-checked ID.
    pub(crate) fn intern(&mut self, ops: Vec<Operator>) -> u32 {
        match self {
            Self::Ternary(s) => s.intern(ops),
            Self::Quinary(s) => s.intern(ops),
        }
    }

    /// Copy the operators of the indexed symbolic operator string in stored order.
    #[cfg(test)]
    pub(crate) fn get(&self, id: u32) -> Vec<Operator> {
        match self {
            Self::Ternary(s) => s.get(id),
            Self::Quinary(s) => s.get(id),
        }
    }
}

#[cfg(test)]
#[path = "tests/gc_operator_strings.rs"]
mod tests;
