use super::*;
use crate::basis::gc_operators::GcOperator;
use crate::basis::gc_operators::SpinOrbitalBitString;
use crate::operator::{COperator, GOperator};
use smallvec::SmallVec;

/// Check that C reduction branches are checked independently for frozen occupations.
#[test]
fn dooming_checks_each_reduced_c_branch() {
    // C(1)_{{0}}^{{2}}
    let c = GcOperator::C(COperator {
        sign: 1,
        lower: SpinOrbitalBitString::from_indices(&[0]),
        upper: SpinOrbitalBitString::from_indices(&[2]),
    });
    // G(1)_{{0}}^{{1}}
    let exc = GcOperator::G(GOperator {
        sign: 1,
        lower: SpinOrbitalBitString::from_indices(&[0]),
        upper: SpinOrbitalBitString::from_indices(&[1]),
    });
    let dooming_index_sets = DoomingIndexSetsGc::<2>::build(Some(&[]), Some(&[1, 2])).unwrap();
    let mut all = Vec::new();
    let mut surviving = Vec::new();
    for (dooming_index_sets, output) in [
        (None, &mut all),
        (Some(&dooming_index_sets), &mut surviving),
    ] {
        propagate_single_term_through_exc(
            QuinaryString::<2>::from_operators([c]),
            1.0_f64,
            &exc.g().unwrap(),
            TrigFunctionValues::new(0.4),
            CoefficientTruncationMode::Flat(0.0),
            dooming_index_sets,
            None,
            &mut CiDoomingCacheGc::default(),
            TruncationModeGc::NoTruncation,
            &mut |ops, coeff| {
                output.push((
                    ops.operators()
                        .collect::<SmallVec<[GcOperator<SpinOrbitalBitString>; 2]>>(),
                    coeff,
                ))
            },
            crate::trig::EvolutionMode::Unitary,
        );
    }
    let c_branches: Vec<_> = all
        .iter()
        .filter(|(ops, _)| ops.len() == 1 && !ops[0].is_g())
        .collect();
    assert_eq!(c_branches.len(), 2);
    assert_ne!(
        term_is_doomed_gc(&c_branches[0].0, &dooming_index_sets),
        term_is_doomed_gc(&c_branches[1].0, &dooming_index_sets)
    );
    let expected: Vec<_> = all
        .into_iter()
        .filter(|(ops, _)| !term_is_doomed_gc(ops, &dooming_index_sets))
        .collect();
    assert_eq!(surviving, expected);
    assert!(!surviving.is_empty());
}
