#![allow(non_snake_case)]
//! Python bindings for propagation and truncation modes.

use crate::trig::{EvolutionMode, TrigFunctionValues};
use crate::truncation::{CoefficientTruncationMode, DoomMode};
use pyo3::prelude::*;

/// Check that the coefficient threshold of `coeff_truncation` is finite and nonnegative.
/// Return `coeff_truncation` unchanged when it is, otherwise a `ValueError`.
#[inline]
pub(crate) fn validate_coeff_truncation(
    coeff_truncation: CoefficientTruncationMode,
) -> PyResult<CoefficientTruncationMode> {
    let tol = coeff_truncation.tolerance();
    if !tol.is_finite() || tol < 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "CoefficientTruncationMode.{} threshold must be finite and nonnegative, got {tol}",
            coeff_truncation.name()
        )));
    }
    Ok(coeff_truncation)
}

/// Select the evolution mode and check the dooming rule and any numeric imaginary-time parameter.
pub(crate) fn evolution_mode(
    imaginary_time: bool,
    doom: DoomMode,
    parameter: Option<f64>,
) -> PyResult<EvolutionMode> {
    // Apply the current imaginary-time dooming and parameter restrictions.
    if !imaginary_time {
        return Ok(EvolutionMode::Unitary);
    }
    if doom != DoomMode::Off {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "imaginary-time propagation requires DoomMode.Off",
        ));
    }
    let mode = EvolutionMode::ImaginaryTime;
    if parameter.is_some_and(|theta| !TrigFunctionValues::for_mode(theta, mode).is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "imaginary-time parameter must give finite hyperbolic values",
        ));
    }
    Ok(mode)
}

#[cfg(test)]
#[path = "tests/modes_validate_coeff_truncation_tests.rs"]
mod validate_coeff_truncation_tests;
