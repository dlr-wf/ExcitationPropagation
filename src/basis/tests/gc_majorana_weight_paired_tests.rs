use super::*;
use crate::basis::gc_operators::{GcOperator, SpinOrbitalBitString};

/// Build a symmetric bit-string operator of the supplied kind on the index sets.
fn op(kind: bool, lower: &[i64], upper: &[i64]) -> GcOperator<SpinOrbitalBitString> {
    GcOperator::new(
        kind,
        1,
        SpinOrbitalBitString::from_indices(lower),
        SpinOrbitalBitString::from_indices(upper),
    )
}

/// A C-only string is fully paired, so it survives every threshold, including threshold 0 and C's
/// far wider than the threshold. This is the purpose of the G-less exception.
#[test]
fn c_only_strings_are_never_truncated() {
    for m in 0..6u32 {
        for w in 1..8usize {
            let idx: Vec<i64> = (0..w as i64).collect();
            let ops = [op(false, &idx, &[])];
            assert!(
                !TruncationModeGc::MajoranaWeightPaired(m).is_term_truncated(&ops),
                "C-only string of weight {w} was dropped at weight threshold {m}"
            );
        }
    }
    let ops = [op(false, &[0, 1], &[2, 3]), op(false, &[4], &[5])];
    assert!(!TruncationModeGc::MajoranaWeightPaired(0).is_term_truncated(&ops));
}

/// With a G present the threshold is `g + 2c`, and a C index costs twice a G index because it carries a
/// whole Majorana pair.
#[test]
fn threshold_counts_c_indices_double() {
    let g2 = op(true, &[0], &[1]); // g_weight 2
    let c1 = op(false, &[2], &[]); // c_weight 1  -> total 4
    let ops = [g2, c1];
    assert!(!TruncationModeGc::MajoranaWeightPaired(4).is_term_truncated(&ops));
    assert!(TruncationModeGc::MajoranaWeightPaired(3).is_term_truncated(&ops));
    let ops_g = [op(true, &[0], &[1]), op(true, &[2], &[3])]; // g_weight 4
    assert!(!TruncationModeGc::MajoranaWeightPaired(4).is_term_truncated(&ops_g));
    assert!(TruncationModeGc::MajoranaWeightPaired(3).is_term_truncated(&ops_g));
}

/// The G-less exception is `!has_g`, not `c_weight == 0`: the predicate must key on the presence of a G,
/// never on the absence of a C. A G-only string is truncated by weight, a C-only one is not.
#[test]
fn g_less_exception_keys_on_g_not_on_c() {
    let g_only = [op(true, &[0, 1], &[2, 3])]; // g_weight 4
    let c_only = [op(false, &[0, 1], &[2, 3])]; // c_weight 4, total bound 8
    assert!(TruncationModeGc::MajoranaWeightPaired(2).is_term_truncated(&g_only));
    assert!(!TruncationModeGc::MajoranaWeightPaired(2).is_term_truncated(&c_only));
}

/// Reduce invariance, which is what lets this mode score the pre-reduction string.
#[test]
fn verdict_is_invariant_under_reduce() {
    let (p, q, r, s): (&[i64], &[i64], &[i64], &[i64]) = (&[0, 1], &[2], &[3], &[4, 5]);
    let pre = [op(false, p, q), op(false, r, s)];
    let piece_a = [op(false, &[0, 1, 3], &[2, 4, 5])]; // p∪r , q∪s
    let piece_b = [op(false, &[0, 1, 4, 5], &[2, 3])]; // p∪s , q∪r
    let g = op(true, &[6], &[7]);
    for m in 0..16u32 {
        let mode = TruncationModeGc::MajoranaWeightPaired(m);
        let with_g = |ops: &[GcOperator<SpinOrbitalBitString>]| {
            let mut v = ops.to_vec();
            v.push(g);
            mode.is_term_truncated(&v)
        };
        assert_eq!(
            with_g(&pre),
            with_g(&piece_a),
            "weight threshold {m}, piece A"
        );
        assert_eq!(
            with_g(&pre),
            with_g(&piece_b),
            "weight threshold {m}, piece B"
        );
    }
}

/// Check total weight is whole string.
#[test]
fn total_weight_is_whole_string() {
    let ops = [
        op(true, &[0], &[1]),
        op(false, &[2], &[3]),
        op(true, &[4], &[5]),
    ];
    assert!(TruncationModeGc::GWeight(2).is_term_truncated(&ops));
    assert!(!TruncationModeGc::GWeight(4).is_term_truncated(&ops));
    assert!(!TruncationModeGc::CWeight(2).is_term_truncated(&ops));
    for m in 0..6u32 {
        assert!(
            TruncationModeGc::TotalWeight(m).is_term_truncated(&ops),
            "weight threshold {m}"
        );
    }
    assert!(!TruncationModeGc::TotalWeight(6).is_term_truncated(&ops));
    assert!(!TruncationModeGc::TotalWeight(7).is_term_truncated(&ops));
    let c_only = [op(false, &[0, 1], &[2, 3])];
    assert!(TruncationModeGc::TotalWeight(3).is_term_truncated(&c_only));
    assert!(!TruncationModeGc::TotalWeight(4).is_term_truncated(&c_only));
    assert!(!TruncationModeGc::TotalWeight(0).is_term_truncated::<2>(&[]));
}

/// The permissive reading of the threshold (bound the SHORTEST monomial, `g_weight`) collapses onto
/// `GWeight`, which is why the strict reading is the only non-degenerate one. Pinned here so the
/// claim in the doc comment cannot rot.
#[test]
fn permissive_reading_would_be_gweight() {
    let cases = [
        vec![op(true, &[0], &[1]), op(false, &[2, 3], &[4])],
        vec![op(true, &[0, 1], &[2, 3])],
        vec![op(false, &[0], &[1])],
        vec![op(true, &[0], &[1]), op(true, &[2], &[3])],
    ];
    for ops in &cases {
        for m in 0..8u32 {
            let g: u32 = ops
                .iter()
                .filter(|o| o.is_g())
                .map(|o| o.lower().count() + o.upper().count())
                .sum();
            let permissive = g > 0 && g > m;
            assert_eq!(
                permissive,
                TruncationModeGc::GWeight(m).is_term_truncated(ops),
                "weight threshold {m}"
            );
        }
    }
}

/// Check summed weights, equality at the threshold, and strings without the selected kind.
#[test]
fn g_and_c_weights_count_the_whole_string() {
    for kind in [true, false] {
        let ops = [op(kind, &[0], &[1]), op(kind, &[2, 3], &[4, 5])];
        let mode = |threshold| match kind {
            true => TruncationModeGc::GWeight(threshold),
            false => TruncationModeGc::CWeight(threshold),
        };
        for threshold in 0..6 {
            assert!(mode(threshold).is_term_truncated(&ops));
        }
        assert!(!mode(6).is_term_truncated(&ops));
        assert!(!mode(7).is_term_truncated(&ops));
        assert!(!mode(0).is_term_truncated::<2>(&[]));
        let other = match kind {
            true => false,
            false => true,
        };
        assert!(!mode(0).is_term_truncated(&[op(other, &[0, 1], &[2, 3])]));
    }
}

/// Check that reducing disjoint G or C operators preserves both weight decisions.
#[test]
fn g_and_c_weight_decisions_are_invariant_under_reduction() {
    use crate::basis::gc_canonical::insert_in_sorted_bits;
    use crate::basis::quinary::algebra::reduce_op_string_bits;
    use crate::basis::ternary::string::TernaryString;

    for kind in [true, false] {
        let mut ops = TernaryString::new();
        insert_in_sorted_bits(&mut ops, op(kind, &[0], &[1]));
        insert_in_sorted_bits(&mut ops, op(kind, &[2, 3], &[4, 5]));
        let reduced = reduce_op_string_bits(&ops);
        assert!(!reduced.is_empty());
        for threshold in 0..8 {
            for mode in [
                TruncationModeGc::GWeight(threshold),
                TruncationModeGc::CWeight(threshold),
            ] {
                for (_, string) in &reduced {
                    assert_eq!(mode.is_term_truncated(&ops), mode.is_term_truncated(string));
                }
            }
        }
    }
}
