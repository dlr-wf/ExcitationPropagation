use super::*;
use crate::basis::gc_operators::{GcOperator, SpinOrbitalBitString, decode_ops};
use crate::operator::COperator;
use smallvec::SmallVec;

/// Build a symmetric C operator string on the two supplied indices.
fn op(lower: i64, upper: i64) -> SmallVec<[GcOperator<SpinOrbitalBitString>; 2]> {
    // C(1)_{{lower}}^{{upper}}
    [Operator::C(COperator {
        sign: 1,
        lower: vec![lower],
        upper: vec![upper],
    })]
    .iter()
    .map(GcOperator::from_op)
    .collect()
}

/// Growing symbolic string tables preserves all IDs used by coefficient expressions.
#[test]
fn symbolic_operator_strings_preserve_ids_through_growth() {
    /// Check repeated lookup, growth, and cloning for either operator representation.
    fn check<P: OperatorStringStorage>() {
        let mut table = SymbolicOperatorStrings::<P>::default();
        let strings: Vec<_> = (0..100).map(|index| op(index, index + 1)).collect();
        for (index, string) in strings.iter().enumerate() {
            assert_eq!(table.intern_compact(string.iter().copied()), index as u32);
        }
        let mut cloned = table.clone();
        for (index, string) in strings.iter().enumerate().rev() {
            assert_eq!(table.intern_compact(string.iter().copied()), index as u32);
            assert_eq!(table.get(index as u32), decode_ops(string));
            assert_eq!(cloned.intern_compact(string.iter().copied()), index as u32);
            assert_eq!(cloned.get(index as u32), decode_ops(string));
        }
    }
    check::<OperatorTable>();
    check::<DirectOperatorStrings>();
}
