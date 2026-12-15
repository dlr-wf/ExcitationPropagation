use super::*;
use crate::basis::gc_operators::GcOperator;
use crate::basis::gc_operators::SpinOrbitalBitString;
use crate::basis::quinary::algebra::reduce_op_string_bits;
use crate::basis::ternary::propagation_core::{propagate_operator_string_ternary, push_op};
use crate::basis::ternary::string::TernaryString;
use crate::operator::GOperator;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

/// Compare every reduced propagation branch with the general GC algebra.
#[test]
fn direct_branches_match_general_reduction() {
    let mut random = 17_u64;
    let mut cases = 0;
    for _ in 0..30_000 {
        let mut next = || {
            random = random
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (random >> 32) as usize
        };
        let mut groups = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for index in 0..8_i64 {
            let choice = next() % 5;
            if choice < 4 {
                groups[choice].push(index);
            }
        }
        if groups[0].len() != groups[1].len() {
            continue;
        }
        let sign_g = if next() % 2 == 0 { 1 } else { -1 };
        let sign_c = if next() % 2 == 0 { 1 } else { -1 };
        let mut ops = TernaryString::new();
        let mut original_coeff = Complex::new(1.0, 0.0);
        for (kind, sign, lower, upper) in [
            (true, sign_g, &groups[0], &groups[1]),
            (false, sign_c, &groups[2], &groups[3]),
        ] {
            if lower.is_empty() && upper.is_empty() {
                continue;
            }
            let op = GcOperator::new(
                kind,
                sign,
                SpinOrbitalBitString::from_indices(lower),
                SpinOrbitalBitString::from_indices(upper),
            );
            push_op(&mut ops, &mut original_coeff, op);
        }
        let mut indices: Vec<i64> = (0..8).collect();
        for i in (1..8).rev() {
            let j = next() % (i + 1);
            indices.swap(i, j);
        }
        let count = 1 + next() % 2;
        // G(if next() % 2 == 0 { 1 } else { -1 })_{indices[..count]}^{indices[count..2 * count]}
        let exc = GcOperator::G(GOperator {
            sign: if next() % 2 == 0 { 1 } else { -1 },
            lower: SpinOrbitalBitString::from_indices(&indices[..count]),
            upper: SpinOrbitalBitString::from_indices(&indices[count..2 * count]),
        });
        let mut expected: FxHashMap<
            (TrigKind, SmallVec<[GcOperator<SpinOrbitalBitString>; 2]>),
            Complex<f64>,
        > = FxHashMap::default();
        propagate_operator_string_ternary(
            &ops,
            &exc.g().unwrap(),
            crate::trig::EvolutionMode::Unitary,
            &mut |kind, coeff, ops| {
                for (prefactor, reduced) in reduce_op_string_bits(&ops) {
                    *expected.entry((kind, reduced)).or_default() += coeff * prefactor;
                }
            },
        );
        let mut actual: FxHashMap<
            (TrigKind, SmallVec<[GcOperator<SpinOrbitalBitString>; 2]>),
            Complex<f64>,
        > = FxHashMap::default();
        propagate_operator_string_quinary(
            QuinaryString::<2>::from_operators(ops.iter().copied()),
            &exc.g().unwrap(),
            crate::trig::EvolutionMode::Unitary,
            &mut |kind, coeff, ops| {
                *actual.entry((kind, ops.operators().collect())).or_default() += coeff;
            },
        );
        expected.retain(|_, c| c.norm_sqr() > 1e-20);
        actual.retain(|_, c| c.norm_sqr() > 1e-20);
        assert_eq!(actual, expected, "ops={ops:?} exc={exc:?}");
        cases += 1;
    }
    assert!(cases > 1000);
}

/// Skip a commuting G/C string before requiring at most 1 operator without overlap.
#[test]
fn two_operators_without_overlap_produce_no_branches() {
    // Put both input operators outside the excitation indices.
    let ops = QuinaryString::<2>::from_operators([
        GcOperator::new(
            true,
            1,
            SpinOrbitalBitString::from_indices(&[0]),
            SpinOrbitalBitString::from_indices(&[1]),
        ),
        GcOperator::new(
            false,
            1,
            SpinOrbitalBitString::from_indices(&[2]),
            SpinOrbitalBitString::empty(),
        ),
    ]);
    // G(-1)_{{3}}^{{4}}
    let exc = GOperator {
        sign: -1,
        lower: SpinOrbitalBitString::from_indices(&[3]),
        upper: SpinOrbitalBitString::from_indices(&[4]),
    };

    // Check that commuting input does not reach branch generation.
    propagate_operator_string_quinary(
        ops,
        &exc,
        crate::trig::EvolutionMode::Unitary,
        &mut |_, _, _| panic!("commuting input must produce no propagation branches"),
    );
}
