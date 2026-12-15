use super::*;

/// Check that finite nonnegative thresholds pass unchanged for every coefficient truncation mode.
#[test]
fn accepts_finite_nonnegative_thresholds() {
    for tol in [0.0, -0.0, 1e-8, 1.0] {
        for mode in [
            CoefficientTruncationMode::Flat(tol),
            CoefficientTruncationMode::GWeightScaled(tol),
            CoefficientTruncationMode::TotalWeightScaled(tol),
        ] {
            assert_eq!(validate_coeff_truncation(mode).unwrap(), mode);
        }
    }
}

/// Check that negative and non-finite thresholds are rejected for every coefficient truncation mode.
#[test]
fn rejects_negative_or_non_finite_thresholds() {
    for tol in [-1e-12, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for mode in [
            CoefficientTruncationMode::Flat(tol),
            CoefficientTruncationMode::GWeightScaled(tol),
            CoefficientTruncationMode::TotalWeightScaled(tol),
        ] {
            assert!(validate_coeff_truncation(mode).is_err(), "{mode:?}");
        }
    }
}
