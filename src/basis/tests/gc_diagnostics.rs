use super::*;
use crate::basis::gc_operators::GcOperator;
use crate::operator::Operator;
use crate::operator::{COperator, GOperator};
use num_complex::Complex;

/// Build a C operator from the lower and upper indices.
fn c(lower: i64, upper: i64, sign: i8) -> Operator {
    // C(sign)_{{lower}}^{{upper}}
    Operator::C(COperator {
        sign,
        lower: vec![lower],
        upper: vec![upper],
    })
}

/// Build a G operator from the sign and lower and upper indices.
fn g(lower: i64, upper: i64, sign: i8) -> Operator {
    // G(sign)_{{lower}}^{{upper}}
    Operator::G(GOperator {
        sign,
        lower: vec![lower],
        upper: vec![upper],
    })
}

/// Build numeric terms from the supplied operator strings.
fn build_terms(strings: &[Vec<Operator>]) -> NumericTermsGc<Complex<f64>> {
    let mut s = NumericTermsGc::<Complex<f64>>::empty();
    for (i, ops) in strings.iter().enumerate() {
        s.insert_or_add(
            ops.iter().map(GcOperator::from_op),
            Complex::new(1.0 + i as f64, 0.0),
        );
    }
    s
}

/// Terms whose counts are known by hand.
#[test]
fn counts_match_hand_built_terms() {
    let c1 = c(0, 1, 1);
    let c2 = c(2, 3, 1);
    let c3 = c(4, 5, 1);
    let g1 = g(0, 1, 1);
    let g2 = g(2, 3, 1);
    let s = build_terms(&[
        vec![c1.clone(), g1.clone()],
        vec![c1.clone(), g2.clone()],
        vec![c2.clone(), g1.clone()],
        vec![g1.clone(), c1.clone()],
        vec![c3.clone()],
    ]);

    let st = terms_stats_gc(&s, true);
    assert_eq!(st.n_terms, 5);
    assert_eq!(st.len_hist[1], 1);
    assert_eq!(st.len_hist[2], 4);
    assert_eq!(st.len_hist[0], 0);

    assert_eq!(st.n_slots_c, 5); // one per string
    assert_eq!(st.n_slots_g, 4); // string 5 has none
    assert_eq!(st.n_distinct_c_ops, 3); // C1, C2, C3
    assert_eq!(st.n_distinct_g_ops, 2); // G1, G2
    assert_eq!(st.n_distinct_c_proj, 3); // {C1}, {C2}, {C3}
    assert_eq!(st.n_distinct_g_proj, 3); // {G1}, {G2}, {}
    assert_eq!(st.n_distinct_unordered, 4);
    assert_eq!(st.n_slots_in_c_proj, 3);
    assert_eq!(st.n_slots_in_g_proj, 2);

    assert_eq!(st.n_terms_no_c, 0);
    assert_eq!(st.n_terms_no_g, 1);
}

/// Sign and kind are both part of the operator key.
#[test]
fn sign_and_kind_are_part_of_the_key() {
    let s = build_terms(&[
        vec![c(0, 1, 1)],
        vec![c(0, 1, -1)],
        vec![g(0, 1, 1)],
        vec![g(0, 1, -1)],
    ]);
    let st = terms_stats_gc(&s, true);
    assert_eq!(st.n_terms, 4);
    assert_eq!(
        st.n_distinct_c_ops, 2,
        "C(+1) and C(-1) must count separately"
    );
    assert_eq!(
        st.n_distinct_g_ops, 2,
        "G(+1) and G(-1) must count separately"
    );
    assert_eq!(st.n_distinct_c_proj, 3);
    assert_eq!(st.n_distinct_g_proj, 3);
}

/// Order inside a string does NOT matter: its operators act on index sets that do not overlap and commute, so
/// two orderings denote one operator and must share a projection.
#[test]
fn projections_ignore_order() {
    let c1 = c(0, 1, 1);
    let c2 = c(2, 3, 1);
    let s = build_terms(&[vec![c1.clone(), c2.clone()], vec![c2.clone(), c1.clone()]]);
    let st = terms_stats_gc(&s, true);
    assert_eq!(
        st.n_terms, 2,
        "the operator table uses ordered strings as keys, so it holds two rows"
    );
    assert_eq!(st.n_distinct_c_ops, 2);
    assert_eq!(
        st.n_distinct_c_proj, 1,
        "{{C1,C2}} is one unordered collection"
    );
    assert_eq!(
        st.n_distinct_unordered, 1,
        "the two rows are the same operator"
    );
    assert_eq!(st.n_terms_no_g, 2);
}

/// A repeated operator must not cancel. XOR would give the empty collection for `{X, X}`, while
/// `wrapping_add` plus the element count keeps them apart.
#[test]
fn a_repeated_operator_does_not_cancel() {
    let x = c(0, 1, 1);
    let empty_key = hash_set::<_, 2>([].into_iter());
    let doubled_key = hash_set(
        [
            GcOperator::<crate::basis::gc_operators::SpinOrbitalBitString>::from_op(&x),
            GcOperator::<crate::basis::gc_operators::SpinOrbitalBitString>::from_op(&x),
        ]
        .into_iter(),
    );
    assert_ne!(
        empty_key, doubled_key,
        "{{X, X}} must not hash like the empty collection"
    );
    let single_key = hash_set(
        [GcOperator::<crate::basis::gc_operators::SpinOrbitalBitString>::from_op(&x)].into_iter(),
    );
    assert_ne!(single_key, doubled_key);
}

/// The identities that must hold for any terms, checked on mixed terms.
#[test]
fn invariants_hold() {
    let s = build_terms(&[
        vec![c(0, 1, 1), g(2, 3, 1)],
        vec![g(2, 3, 1)],
        vec![c(0, 1, 1), c(4, 5, 1), g(2, 3, -1)],
        vec![],
    ]);
    let st = terms_stats_gc(&s, true);

    let slots_from_hist: u64 = st
        .len_hist
        .iter()
        .enumerate()
        .map(|(l, n)| l as u64 * n)
        .sum();
    assert_eq!(
        slots_from_hist as usize,
        st.n_slots_c + st.n_slots_g,
        "the length histogram and the slot counts must describe the same terms"
    );
    let terms_from_hist: u64 = st.len_hist.iter().sum();
    assert_eq!(terms_from_hist as usize, st.n_terms);

    assert!(st.n_distinct_c_ops <= st.n_slots_c);
    assert!(st.n_distinct_g_ops <= st.n_slots_g);
    assert!(st.n_distinct_c_proj <= st.n_terms);
    assert!(st.n_distinct_g_proj <= st.n_terms);
    assert!(st.n_distinct_unordered <= st.n_terms);
    assert!(st.n_distinct_unordered <= st.n_distinct_c_proj * st.n_distinct_g_proj);
    assert!(st.n_slots_in_c_proj <= st.n_slots_c);
    assert!(st.n_slots_in_g_proj <= st.n_slots_g);
    assert!(st.n_slots_in_c_proj >= st.n_distinct_c_ops);
    assert!(st.n_slots_in_g_proj >= st.n_distinct_g_ops);
    assert_eq!(st.n_terms_no_c, 2);
    assert_eq!(st.n_terms_no_g, 1);
    assert_eq!(
        st.len_hist[0], 1,
        "exactly one string is the identity, and it is in both counts"
    );
    assert_eq!(st.n_index_entries + st.n_overflow_entries, st.n_terms);
    assert!(st.term_bytes >= st.opstring_bytes);
    assert!(st.opstring_bytes >= st.opstring_inline_cap * std::mem::size_of::<u32>());
    assert!(st.opstring_bytes < st.opstring_inline_cap * st.bitop_bytes);
    assert_eq!(st.len_hist[0], 1);
    assert!(st.bitop_bytes >= 2 * 8 * 2);
}

/// `count_distinct = false` must change nothing except the distinct counts, which stay zero.
#[test]
fn skipping_distinct_counts_leaves_the_rest_identical() {
    let s = build_terms(&[vec![c(0, 1, 1), g(2, 3, 1)], vec![c(0, 1, 1)]]);
    let full = terms_stats_gc(&s, true);
    let cheap = terms_stats_gc(&s, false);
    assert_eq!(full.n_terms, cheap.n_terms);
    assert_eq!(full.len_hist, cheap.len_hist);
    assert_eq!(full.n_slots_c, cheap.n_slots_c);
    assert_eq!(full.n_slots_g, cheap.n_slots_g);
    assert_eq!(full.n_terms_no_c, cheap.n_terms_no_c);
    assert_eq!(full.n_terms_no_g, cheap.n_terms_no_g);
    assert_eq!(cheap.n_distinct_c_ops, 0);
    assert_eq!(cheap.n_distinct_g_ops, 0);
    assert_eq!(cheap.n_distinct_unordered, 0);
}

/// Empty terms report zero counts without panicking.
#[test]
fn empty_terms_report_zeros() {
    let s = NumericTermsGc::<Complex<f64>>::empty();
    let st = terms_stats_gc(&s, true);
    assert_eq!(st.n_terms, 0);
    assert_eq!(st.n_slots_c, 0);
    assert_eq!(st.n_distinct_c_ops, 0);
    assert_eq!(st.n_distinct_c_proj, 0);
    assert_eq!(st.n_distinct_unordered, 0);
}

/// Check symbolic sizes and repeated trig_functions for both compact string representations.
#[test]
fn symbolic_stats_count_compact_strings() {
    use crate::basis::Basis;
    use crate::trig::{TRIG_ROOT, TrigFunction, TrigKind};

    // Include identity, C, CG, and a ternary string longer than the inline operator space.
    for basis in [Basis::Ternary, Basis::Quinary] {
        let mut terms = SymbolicTermsGc::<f64>::with_basis(basis);
        let mut trig = crate::trig::TrigTree::new();
        let first = trig.push_nodes(&[TrigFunction::new(TrigKind::S2, 0)], &[TRIG_ROOT]);
        let second = trig.push_nodes(&[TrigFunction::new(TrigKind::C1, 1)], &[first]);
        let mut strings = vec![vec![], vec![c(0, 127, 1)], vec![c(0, 1, 1), g(2, 3, -1)]];
        if basis == Basis::Ternary {
            strings.push(vec![c(0, 1, 1), c(2, 3, -1), g(4, 127, 1)]);
        }
        for ops in strings {
            for (leaf, coefficient) in [(TRIG_ROOT, 1.0), (first, 0.5), (second, -0.25)] {
                terms.add(ops.clone(), leaf, coefficient);
            }
        }

        terms.set_trig(trig);

        // Verify sizes and the repeated S2 node in the multiplied expression.
        let stats = symbolic_terms_stats_gc(&terms);
        let lengths = if basis == Basis::Ternary {
            vec![0, 1, 2, 3]
        } else {
            vec![0, 1, 2]
        };
        let weights: Vec<_> = lengths.iter().map(|length| 2 * length).collect();
        let differences: Vec<_> = lengths.iter().map(|&length| -(length as i64)).collect();
        let counts = HashMap::from([("S2".to_string(), 2), ("C1".to_string(), 1)]);
        assert_eq!(stats.n_pairs_list, vec![3; lengths.len()]);
        assert_eq!(stats.op_lengths_list, lengths);
        assert_eq!(stats.op_weights_list, weights);
        assert_eq!(stats.op_lens_minus_weights_list, differences);
        assert_eq!(
            stats.trig_function_counts_by_string_length,
            lengths.iter().map(|&key| (key, counts.clone())).collect()
        );
        assert_eq!(
            stats.trig_function_counts_by_total_weight,
            weights.iter().map(|&key| (key, counts.clone())).collect()
        );
        assert_eq!(
            stats.trig_function_counts_by_length_minus_weight,
            differences
                .iter()
                .map(|&key| (key, counts.clone()))
                .collect()
        );
    }
}
