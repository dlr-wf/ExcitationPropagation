use super::*;
use crate::basis::Basis;
use crate::basis::gc_from_operator::prop_terms_from_op_strings_with_basis;
use crate::basis::ternary::symbolic::test_branches::prop_operator_string;
use crate::operator::GOperator;
use crate::operator::Operator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use num_complex::Complex;

/// Build an operator from its kind, sign, and lower and upper indices.
fn make_op(op_kind: bool, sign: i8, lower: Vec<i64>, upper: Vec<i64>) -> Operator {
    Operator::new(op_kind, sign, lower, upper)
}

/// Check that an empty plus C operator contributes a scalar prefactor of 2.
#[test]
fn test_filter_empty_ops_identity() {
    let op = make_op(false, 1, vec![], vec![]);
    let result = filter_empty_ops(Complex::new(1.0, 0.0), vec![op]);
    assert!(result.is_some());
    let (c, ops) = result.unwrap();
    assert!((c - Complex::new(2.0, 0.0)).norm_sqr() < 1e-15);
    assert!(ops.is_empty());
}

/// Check that an empty minus C operator gives a zero contribution.
#[test]
fn test_filter_empty_ops_zero() {
    let op = make_op(false, -1, vec![], vec![]);
    let result = filter_empty_ops(Complex::new(1.0, 0.0), vec![op]);
    assert!(result.is_none());
}

/// Apply the scalar values of empty G and C operators to quinary coefficients before saving the string.
#[test]
fn quinary_constructor_folds_empty_operators() {
    let strings = vec![
        (vec![make_op(true, 1, vec![], vec![])], 1.0_f64),
        (vec![make_op(false, 1, vec![], vec![])], 1.0_f64),
        (vec![make_op(true, -1, vec![], vec![])], 9.0_f64),
        (vec![make_op(false, -1, vec![], vec![])], 9.0_f64),
    ];
    let terms = prop_terms_from_op_strings_with_basis::<_, 2>(strings, Basis::Quinary);
    assert_eq!(terms.n_ops(), 1);
    assert!(terms.iter().next().unwrap().operators.is_empty());
    assert_eq!(terms.iter().next().unwrap().coeffs, &[4.0]);
}

/// Check that disjoint excitation indices produce no angle-dependent branches.
#[test]
fn test_prop_operator_string_no_overlap() {
    let obs = vec![make_op(true, 1, vec![0], vec![1])];
    let exc = make_op(true, -1, vec![2], vec![3]);
    let result = prop_operator_string(&obs, &exc);
    assert!(result.all_zero());
}

/// Build a generator from its lower and upper indices.
fn mkgen(lower: Vec<i64>, upper: Vec<i64>) -> GOperator<SpinOrbitalBitString<4>> {
    // G(-1)_{lower}^{upper}
    GOperator {
        sign: -1,
        lower: SpinOrbitalBitString::<4>::from_indices(&lower),
        upper: SpinOrbitalBitString::<4>::from_indices(&upper),
    }
}

/// Collect creation and annihilation indices across all supplied generators.
fn idc(gens: &[GOperator<SpinOrbitalBitString<4>>]) -> (Vec<i64>, Vec<i64>) {
    let lo = gens
        .iter()
        .flat_map(|g| g.lower.iter_bits().map(|index| index as i64))
        .collect();
    let up = gens
        .iter()
        .flat_map(|g| g.upper.iter_bits().map(|index| index as i64))
        .collect();
    (lo, up)
}

/// Check sound t3 counterexample not doomed.
#[test]
fn test_sound_t3_counterexample_not_doomed() {
    let ops = vec![make_op(true, 1, vec![7], vec![2])];
    let gens = vec![mkgen(vec![9], vec![7]), mkgen(vec![7, 2], vec![9])];
    let (lo, up) = idc(&gens);
    assert!(!term_is_doomed_gc(&ops, &gens, &lo, &up, None));
}

/// The G-coverage check catches a G-index in no future excitation, while the op is not frozen (it has
/// a valid overlap via the covered index).
#[test]
fn test_g_coverage_doomed() {
    let ops = vec![make_op(true, 1, vec![5, 1], vec![])];
    let gens = vec![mkgen(vec![1], vec![2])]; // parallel/valid via index 1 ⇒ not frozen
    let (lo, up) = idc(&gens);
    assert!(term_is_doomed_gc(&ops, &gens, &lo, &up, None)); // index 5 uncovered
}

/// The frozen-G check catches a G-op whose only future overlap is Invalid, even though every index
/// is covered (so the G-coverage check is silent). Neither check implies the other, so both are needed.
#[test]
fn test_frozen_g_doomed_when_coverage_silent() {
    let ops = vec![make_op(true, 1, vec![1], vec![2])];
    let gens = vec![mkgen(vec![1, 2], vec![5])]; // lolo&hilo ⇒ Invalid ⇒ frozen
    let (lo, up) = idc(&gens);
    assert!(
        ops[0]
            .lower()
            .iter()
            .chain(ops[0].upper().iter())
            .all(|i| lo.contains(i) || up.contains(i))
    );
    assert!(term_is_doomed_gc(&ops, &gens, &lo, &up, None)); // the frozen-G check dooms
}

/// The C share-set check: a C-op with no future generator sharing an index (empty share-set ⇒
/// frozen-C) that is HF-incompatible is doomed.
#[test]
fn test_c_sharesets_frozen_hf_doomed() {
    let occupied = [0u16, 1u16]; // O = {0,1}
    let ops = vec![make_op(false, 1, vec![0], vec![1])]; // O on lower and upper
    let gens = vec![mkgen(vec![3], vec![4])]; // disjoint from {0,1} ⇒ share-set empty
    let (lo, up) = idc(&gens);
    assert!(term_is_doomed_gc(&ops, &gens, &lo, &up, Some(&occupied)));
}

/// Preserve expression IDs and concrete basis selection through construction and GC conversions.
#[test]
fn concrete_symbolic_gc_terms_preserve_expression_ids() {
    use crate::basis::gc_statistics::symbolic_terms_stats_gc;
    use crate::trig::{TRIG_ROOT, TrigFunction, TrigTree};

    // Construct each concrete basis with duplicate constant strings and an identity.
    for basis in [Basis::Ternary, Basis::Quinary] {
        let original = prop_terms_from_op_strings_with_basis::<_, 2>(
            [
                (vec![], 0.25_f64),
                (vec![make_op(false, 1, vec![0], vec![1])], 1.0),
                (vec![make_op(false, 1, vec![0], vec![1])], 0.5),
            ],
            basis,
        );
        assert_eq!(original.basis(), basis);
        assert_eq!(original.n_ops(), 2);
        assert!(matches!(
            (&original, basis),
            (SymbolicTermsGc::Ternary(_), Basis::Ternary)
                | (SymbolicTermsGc::Quinary(_), Basis::Quinary)
        ));

        // Attach expressions with shared parent nodes without evaluating them.
        let mut trig = TrigTree::new();
        let first = trig.push_nodes(&[TrigFunction::S1(3)], &[TRIG_ROOT]);
        let second = trig.push_nodes(&[TrigFunction::C1(5)], &[first]);
        let mut terms = SymbolicTermsGc::<_, 2>::with_basis(basis);
        terms.set_trig(trig);
        for term in original.iter() {
            let operators: Vec<_> = term.operators.iter().map(|op| op.to_op()).collect();
            terms.add(operators.clone(), first, term.coeffs[0]);
            terms.add(operators, second, -0.25 * term.coeffs[0]);
        }

        // Check inspection, statistics, and unchanged expression IDs in both directions.
        for target in [Basis::Ternary, Basis::Quinary, basis] {
            terms = terms.to_basis(target);
            assert_eq!(terms.basis(), target);
            assert_eq!(terms.n_pairs(), 4);
            assert_eq!(symbolic_terms_stats_gc(&terms).n_pairs_list, vec![2, 2]);
            for term in terms.iter() {
                assert_eq!(term.trig_leaves, &[first, second]);
                assert_eq!(
                    terms.trig().materialize(first).as_slice(),
                    &[TrigFunction::S1(3)]
                );
                assert_eq!(
                    terms.trig().materialize(second).as_slice(),
                    &[TrigFunction::S1(3), TrigFunction::C1(5)]
                );
            }
            let numeric = evaluate(&terms, &[0.0, 0.0, 0.0, 0.3, 0.0, -0.4]).unwrap();
            assert_eq!(numeric.basis(), target);
            assert_eq!(numeric.n_ops(), 2);
        }
    }
}

/// Apply squared coefficient thresholds only after duplicate expression contributions combine.
#[test]
fn quinary_reduction_merges_before_coefficient_truncation() {
    use crate::basis::gc_term_tables::SymbolicTermGc;
    use crate::trig::TRIG_ROOT;

    // Include duplicate contributions on the identity to exercise merging during reduction.
    for (coefficients, threshold, expected) in [
        (vec![0.25, 0.25], 0.0625, Some(0.5)),
        (vec![0.25, -0.25], 0.0, None),
        (vec![0.25, 0.25], 0.25, None),
        (vec![0.25], 0.0, Some(0.25)),
        (vec![1e-200], 0.0, Some(1e-200)),
        (vec![1e-200], 1e-300, None),
    ] {
        let mut terms = SymbolicTermsGc::<f64>::empty();
        let SymbolicTermsGc::Ternary(ternary) = &mut terms else {
            unreachable!()
        };
        let ops_id = ternary.0.ops.intern(vec![]);
        ternary.0.terms.push(SymbolicTermGc {
            ops_id,
            trig_leaves: vec![TRIG_ROOT; coefficients.len()],
            coeffs: coefficients,
        });

        // Check cancellation and the strict squared-magnitude comparison at the threshold.
        let reduced = crate::basis::quinary::algebra::reduce_prop_terms(&terms, threshold);
        match expected {
            Some(coefficient) => {
                assert_eq!(reduced.n_ops(), 1);
                assert_eq!(reduced.n_pairs(), 1);
                assert_eq!(reduced.iter().next().unwrap().coeffs, &[coefficient]);
            }
            None => assert_eq!(reduced.n_ops(), 0),
        }
    }
}
