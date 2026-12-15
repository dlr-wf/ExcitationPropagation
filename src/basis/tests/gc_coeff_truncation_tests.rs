use super::*;
use crate::basis::gc_operators::{GcOperator, SpinOrbitalBitString};
use crate::operator::{COperator, GOperator};

/// Build a symmetric bit-string operator of the supplied kind on the index sets.
fn op(kind: bool, lower: &[i64], upper: &[i64]) -> GcOperator<SpinOrbitalBitString> {
    GcOperator::new(
        kind,
        1,
        SpinOrbitalBitString::from_indices(lower),
        SpinOrbitalBitString::from_indices(upper),
    )
}

/// Check whether coefficient truncation keeps a propagation branch on `ops` with squared magnitude `n2`.
fn keeps(
    mode: CoefficientTruncationMode,
    ops: &[GcOperator<SpinOrbitalBitString>],
    n2: f64,
) -> bool {
    !mode.is_branch_truncated(ops, n2)
}

/// `TotalWeightPaired` itself: unweighted `g + c`, not `g + 2c`
/// ([`TruncationModeGc::MajoranaWeightPaired`]'s measure), pinned so the two modes cannot silently
/// converge.
#[test]
fn total_weight_paired_uses_unweighted_sum() {
    let ops = [op(true, &[0], &[1]), op(false, &[2], &[3])];
    assert!(TruncationModeGc::TotalWeightPaired(3).is_term_truncated(&ops));
    assert!(!TruncationModeGc::TotalWeightPaired(4).is_term_truncated(&ops));
    assert!(TruncationModeGc::MajoranaWeightPaired(4).is_term_truncated(&ops));
    assert!(TruncationModeGc::MajoranaWeightPaired(5).is_term_truncated(&ops));
    assert!(!TruncationModeGc::MajoranaWeightPaired(6).is_term_truncated(&ops));
    let c_only = [op(false, &[0, 1, 2, 3], &[4, 5, 6, 7])];
    assert!(!TruncationModeGc::TotalWeightPaired(0).is_term_truncated(&c_only));
}

/// Check the identity and non-finite exemptions of every coefficient truncation mode.
#[test]
fn coeff_truncation_exemptions() {
    let g2 = [op(true, &[0], &[1])];
    for mode in [
        CoefficientTruncationMode::Flat(0.25),
        CoefficientTruncationMode::GWeightScaled(0.25),
        CoefficientTruncationMode::TotalWeightScaled(0.25),
    ] {
        assert!(keeps(mode, &[], 0.0), "{mode:?}");
        assert!(keeps(mode, &g2, f64::NAN), "{mode:?}");
        assert!(keeps(mode, &g2, f64::INFINITY), "{mode:?}");
    }
}

/// `Flat` uses `tol` for every term, independent of G weight and C weight.
#[test]
fn flat_boundary_ignores_weights() {
    let mode = CoefficientTruncationMode::Flat(0.25);
    for ops in [
        vec![op(true, &[0], &[1])],
        vec![op(true, &[0, 1], &[2, 3])],
        vec![op(false, &[0, 1], &[2, 3])],
        vec![op(true, &[0], &[1]), op(false, &[2], &[3])],
    ] {
        assert!(!keeps(mode, &ops, 0.25 * 0.25), "{ops:?}");
        assert!(keeps(mode, &ops, 0.250_001 * 0.250_001), "{ops:?}");
    }
    assert!(!keeps(
        CoefficientTruncationMode::Flat(0.0),
        &[op(true, &[0], &[1])],
        0.0
    ));
}

/// Check the G-scaled threshold boundaries.
/// The threshold is `tol * 2^(g_weight - 1)`, or `tol` for terms without a G operator, compared with squared magnitudes.
#[test]
fn gweight_scaled_boundary() {
    let g2 = [op(true, &[0], &[1])]; // g_weight 2, c_weight 0
    let g4 = [op(true, &[0, 1], &[2, 3])]; // g_weight 4
    let c_only = [op(false, &[0, 1], &[2, 3])]; // g_weight 0, c_weight 4

    let mode = CoefficientTruncationMode::GWeightScaled(0.25);
    assert!(!keeps(mode, &g2, 0.5 * 0.5));
    assert!(keeps(mode, &g2, 0.500_001 * 0.500_001));
    assert!(!keeps(mode, &g4, 2.0 * 2.0));
    assert!(keeps(mode, &g4, 2.000_001 * 2.000_001));
    assert!(!keeps(mode, &c_only, 0.25 * 0.25));
    assert!(keeps(mode, &c_only, 0.250_001 * 0.250_001));
}

/// With `c_weight > 0` the `GWeightScaled` and `TotalWeightScaled` thresholds differ because
/// `TotalWeightScaled` also scales by the C weight, so a coefficient between the two thresholds is
/// kept under `GWeightScaled` and truncated under `TotalWeightScaled`.
#[test]
fn gweight_scaled_vs_total_weight_scaled_diverge_when_c_weight_positive() {
    let ops = [op(true, &[0], &[1]), op(false, &[2], &[3])];
    let tol = 0.1;
    let between = 0.3f64; // GWeightScaled threshold 0.2, TotalWeightScaled threshold 0.4
    assert!(keeps(
        CoefficientTruncationMode::GWeightScaled(tol),
        &ops,
        between * between
    ));
    assert!(!keeps(
        CoefficientTruncationMode::TotalWeightScaled(tol),
        &ops,
        between * between
    ));
}

/// For terms without a G operator `TotalWeightScaled` uses `tol * 2^(c_weight - 1)`, while `GWeightScaled` uses `tol`.
#[test]
fn total_weight_scaled_g_weight_zero_edge_case_is_literal_formula() {
    let c_only = [op(false, &[0, 1], &[2, 3])]; // g_weight 0, c_weight 4
    let tol = 0.1;
    let mode = CoefficientTruncationMode::TotalWeightScaled(tol);
    assert!(!keeps(mode, &c_only, 0.8 * 0.8));
    assert!(keeps(mode, &c_only, 0.800_001 * 0.800_001));
    let mode = CoefficientTruncationMode::GWeightScaled(tol);
    assert!(!keeps(mode, &c_only, tol * tol));
    assert!(keeps(mode, &c_only, (tol + 1e-9) * (tol + 1e-9)));
}

/// Coefficient truncation applies without any weight truncation.
/// A threshold above every propagation branch coefficient leaves the terms unchanged, while a zero
/// threshold adds the propagation branches.
#[test]
fn coeff_truncation_applies_without_weight_truncation() {
    use crate::basis::gc_term_tables::NumericTermsGc;
    use crate::operator::Operator;
    let build_terms = || {
        let mut t = NumericTermsGc::<f64>::empty();
        // C(1)_{{3}}^{{2}}
        let c_seed = Operator::C(COperator {
            sign: 1,
            lower: vec![3],
            upper: vec![2],
        });
        t.insert_or_add(
            [c_seed]
                .iter()
                .map(crate::basis::gc_operators::GcOperator::from_op),
            1.0,
        );
        t
    };
    // G(-1)_{{6}}^{{2}}
    let exc = Operator::G(GOperator {
        sign: -1,
        lower: vec![6],
        upper: vec![2],
    });
    let run = |coeff_truncation| {
        propagate_terms_gc(
            build_terms(),
            exc.clone(),
            0.6,
            coeff_truncation,
            None,
            None,
            None,
            None,
            Basis::Ternary,
            DoomMode::Off,
            TruncationModeGc::NoTruncation,
        )
        .n_ops()
    };
    let n_before = build_terms().n_ops();
    assert!(run(CoefficientTruncationMode::Flat(0.0)) > n_before);
    for mode in [
        CoefficientTruncationMode::Flat(1e9),
        CoefficientTruncationMode::GWeightScaled(1e9),
        CoefficientTruncationMode::TotalWeightScaled(1e9),
    ] {
        assert_eq!(run(mode), n_before, "{mode:?}");
    }
}
