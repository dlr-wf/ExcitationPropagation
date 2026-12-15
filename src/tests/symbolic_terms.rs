use crate::symbolic_expressions::SymbolicTerms;
use crate::trig::{TRIG_ROOT, TrigFunction, TrigKind};

#[test]
fn merges_matching_expressions_and_removes_cancelled_terms() {
    // Combine matching leaves while keeping different expressions separate.
    let mut terms = SymbolicTerms::<u8, f64>::default();
    let sine = terms
        .trig
        .push_nodes(&[TrigFunction::new(TrigKind::S1, 0)], &[TRIG_ROOT]);
    terms.add(1, TRIG_ROOT, 2.0);
    terms.add(1, TRIG_ROOT, -0.5);
    terms.add(1, sine, 3.0);
    terms.add(2, TRIG_ROOT, 4.0);
    terms.add(2, TRIG_ROOT, -4.0);
    terms.remove_zeros();

    // Evaluate the remaining expressions and check both the sum and string count.
    let evaluated = terms.evaluate(&[std::f64::consts::FRAC_PI_2]).unwrap();
    assert_eq!(evaluated, vec![(1, 4.5)]);
    assert_eq!(terms.terms.len(), 1);
}

#[test]
fn evaluation_checks_parameter_values_and_indices() {
    // Attach an expression to the second parameter.
    let mut terms = SymbolicTerms::<u8, f64>::default();
    let sine = terms
        .trig
        .push_nodes(&[TrigFunction::new(TrigKind::S1, 1)], &[TRIG_ROOT]);
    terms.add(0, sine, 1.0);

    // Reject nonfinite parameters and a missing parameter.
    assert!(terms.evaluate(&[0.0]).is_err());
    assert!(terms.evaluate(&[0.0, f64::NAN]).is_err());
    assert_eq!(terms.evaluate(&[0.0, 0.0]).unwrap(), vec![]);
}

#[test]
fn merges_branches_and_shares_trig_nodes_across_strings() {
    // Combine branches for the same string and cancel branches for another string.
    let mut terms = SymbolicTerms::<u8, f64>::default();
    let sine = TrigFunction::new(TrigKind::S1, 0);
    terms.merge_branches(vec![
        vec![(1, TRIG_ROOT, sine, 2.0), (2, TRIG_ROOT, sine, 3.0)],
        vec![(1, TRIG_ROOT, sine, 1.0), (3, TRIG_ROOT, sine, 4.0)],
        vec![(3, TRIG_ROOT, sine, -4.0)],
    ]);

    // The 2 remaining strings use the same trig-expression leaf.
    let leaves: Vec<_> = terms
        .terms
        .iter()
        .map(|(_, pairs)| *pairs.iter().next().unwrap().0)
        .collect();
    assert_eq!(leaves.len(), 2);
    assert_eq!(leaves[0], leaves[1]);
    let mut evaluated = terms.evaluate(&[std::f64::consts::FRAC_PI_2]).unwrap();
    evaluated.sort_unstable_by_key(|&(op, _)| op);
    assert_eq!(evaluated, vec![(1, 3.0), (2, 3.0)]);
}
