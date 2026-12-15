#![allow(non_snake_case)]
//! Python bindings for energy evaluation.

use crate::basis::gc_energy::numeric_hf_energy_with_cancellation_gc as rs_hf_energy_numeric_with_cancellation;
use crate::basis::gc_energy::symbolic_energy_gc as rs_energy;
use crate::basis::gc_energy::symbolic_energy_with_stats_gc as rs_energy_with_stats;
use crate::basis::gc_energy::symbolic_hf_energy_gc as rs_hf_energy;
use crate::python::types::PyEnergyStats;
use crate::python::types_gc::PyNumericTermsGc;
use crate::python::types_gc::PySymbolicTermsGc;
use crate::python::types_gn_gz::AnyNumericTermsGn;
use crate::python::types_gn_gz::AnyNumericTermsGz;
use crate::python::types_gn_gz::PyNumericTermsGn;
use crate::python::types_gn_gz::PyNumericTermsGz;
use pyo3::prelude::*;

/// Evaluate symbolic coefficients on the reference, treating every trig_function as one.
///
/// Args:
///     terms (SymbolicTermsGc): Terms in the basis required by this operation.
///     mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
///         blocks.
///     core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
///         energies when needed.
///
/// Returns:
///     float: Reference expectation plus the constant energy shift, in hartree.
#[pyfunction]
#[pyo3(signature = (terms, mo_occ, core_constant = 0.0))]
pub fn symbolic_hf_energy_gc(
    terms: &PySymbolicTermsGc,
    mo_occ: Vec<f64>,
    core_constant: f64,
) -> f64 {
    match &terms.0 {
        crate::python::types_gc::AnySymbolicTermsGc::C64W1(t) => {
            rs_hf_energy(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::C64W2(t) => {
            rs_hf_energy(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::C64W3(t) => {
            rs_hf_energy(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::C64W4(t) => {
            rs_hf_energy(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W1(t) => {
            rs_hf_energy(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W2(t) => {
            rs_hf_energy(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W3(t) => {
            rs_hf_energy(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W4(t) => {
            rs_hf_energy(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W1(t) => {
            rs_hf_energy(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W2(t) => {
            rs_hf_energy(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W3(t) => {
            rs_hf_energy(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W4(t) => {
            rs_hf_energy(t, &mo_occ, core_constant)
        }
    }
}

/// Evaluate numeric GC terms on the supplied reference occupations.
///
/// Args:
///     terms (NumericTermsGc): Terms in the basis required by this operation.
///     mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
///         blocks.
///     core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
///         energies when needed.
///
/// Returns:
///     float: Reference expectation plus the constant energy shift, in hartree.
#[pyfunction]
#[pyo3(signature = (terms, mo_occ, core_constant = 0.0))]
pub fn numeric_hf_energy_gc(terms: &PyNumericTermsGc, mo_occ: Vec<f64>, core_constant: f64) -> f64 {
    numeric_hf_energy_with_cancellation_gc(terms, mo_occ, core_constant).0
}

/// Return the reference energy and absolute sum of numeric GC contributions.
///
/// Args:
///     terms (NumericTermsGc): Terms in the basis required by this operation.
///     mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
///         blocks.
///     core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
///         energies when needed.
///
/// Returns:
///     tuple[float, float]: Energy and absolute sum of term contributions in hartree. The constant
///         shift is added only to the energy.
#[pyfunction]
#[pyo3(signature = (terms, mo_occ, core_constant = 0.0))]
pub fn numeric_hf_energy_with_cancellation_gc(
    terms: &PyNumericTermsGc,
    mo_occ: Vec<f64>,
    core_constant: f64,
) -> (f64, f64) {
    match &terms.0 {
        crate::python::types_gc::AnyNumericTermsGc::C64W1(t) => {
            rs_hf_energy_numeric_with_cancellation(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnyNumericTermsGc::C64W2(t) => {
            rs_hf_energy_numeric_with_cancellation(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnyNumericTermsGc::C64W3(t) => {
            rs_hf_energy_numeric_with_cancellation(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnyNumericTermsGc::C64W4(t) => {
            rs_hf_energy_numeric_with_cancellation(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnyNumericTermsGc::F64W1(t) => {
            rs_hf_energy_numeric_with_cancellation(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnyNumericTermsGc::F64W2(t) => {
            rs_hf_energy_numeric_with_cancellation(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnyNumericTermsGc::F64W3(t) => {
            rs_hf_energy_numeric_with_cancellation(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnyNumericTermsGc::F64W4(t) => {
            rs_hf_energy_numeric_with_cancellation(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnyNumericTermsGc::F32W1(t) => {
            rs_hf_energy_numeric_with_cancellation(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnyNumericTermsGc::F32W2(t) => {
            rs_hf_energy_numeric_with_cancellation(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnyNumericTermsGc::F32W3(t) => {
            rs_hf_energy_numeric_with_cancellation(t, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnyNumericTermsGc::F32W4(t) => {
            rs_hf_energy_numeric_with_cancellation(t, &mo_occ, core_constant)
        }
    }
}

/// Evaluate symbolic terms at the supplied angles and reference occupations.
///
/// Args:
///     terms (SymbolicTermsGc): Terms in the basis required by this operation.
///     params (list[float]): Angles in radians, in parameter-index order.
///     mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
///         blocks.
///     core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
///         energies when needed.
///
/// Returns:
///     float: Reference expectation plus the constant energy shift, in hartree.
#[pyfunction]
#[pyo3(signature = (terms, params, mo_occ, core_constant = 0.0))]
pub fn symbolic_energy_gc(
    terms: &PySymbolicTermsGc,
    params: Vec<f64>,
    mo_occ: Vec<f64>,
    core_constant: f64,
) -> f64 {
    match &terms.0 {
        crate::python::types_gc::AnySymbolicTermsGc::C64W1(t) => {
            rs_energy(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::C64W2(t) => {
            rs_energy(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::C64W3(t) => {
            rs_energy(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::C64W4(t) => {
            rs_energy(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W1(t) => {
            rs_energy(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W2(t) => {
            rs_energy(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W3(t) => {
            rs_energy(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W4(t) => {
            rs_energy(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W1(t) => {
            rs_energy(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W2(t) => {
            rs_energy(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W3(t) => {
            rs_energy(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W4(t) => {
            rs_energy(t, &params, &mo_occ, core_constant)
        }
    }
}

/// Evaluate symbolic energy and group contributions by string length and weight.
///
/// Args:
///     terms (SymbolicTermsGc): Terms in the basis required by this operation.
///     params (list[float]): Angles in radians, in parameter-index order.
///     mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
///         blocks.
///     core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
///         energies when needed.
///
/// Returns:
///     EnergyStats: Energy and contributions grouped by length and weight, in hartree.
#[pyfunction]
#[pyo3(signature = (terms, params, mo_occ, core_constant = 0.0))]
pub fn symbolic_energy_with_stats_gc(
    terms: &PySymbolicTermsGc,
    params: Vec<f64>,
    mo_occ: Vec<f64>,
    core_constant: f64,
) -> PyEnergyStats {
    let r = match &terms.0 {
        crate::python::types_gc::AnySymbolicTermsGc::C64W1(t) => {
            rs_energy_with_stats(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::C64W2(t) => {
            rs_energy_with_stats(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::C64W3(t) => {
            rs_energy_with_stats(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::C64W4(t) => {
            rs_energy_with_stats(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W1(t) => {
            rs_energy_with_stats(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W2(t) => {
            rs_energy_with_stats(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W3(t) => {
            rs_energy_with_stats(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W4(t) => {
            rs_energy_with_stats(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W1(t) => {
            rs_energy_with_stats(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W2(t) => {
            rs_energy_with_stats(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W3(t) => {
            rs_energy_with_stats(t, &params, &mo_occ, core_constant)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W4(t) => {
            rs_energy_with_stats(t, &params, &mo_occ, core_constant)
        }
    };
    PyEnergyStats {
        energy: r.energy,
        energy_by_string_length: r.energy_by_string_length,
        energy_by_total_weight: r.energy_by_total_weight,
        energy_by_length_minus_weight: r.energy_by_length_minus_weight,
        constant_energy_by_string_length: r.constant_energy_by_string_length,
        constant_energy_by_total_weight: r.constant_energy_by_total_weight,
        constant_energy_by_length_minus_weight: r.constant_energy_by_length_minus_weight,
        parameter_dependent_energy_by_string_length: r.parameter_dependent_energy_by_string_length,
        parameter_dependent_energy_by_total_weight: r.parameter_dependent_energy_by_total_weight,
        parameter_dependent_energy_by_length_minus_weight: r
            .parameter_dependent_energy_by_length_minus_weight,
    }
}

/// Evaluate G/N terms on the supplied reference occupations.
///
/// Args:
///     terms (NumericTermsGn): G/N terms.
///     mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
///         blocks.
///     core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
///         energies when needed.
///
/// Returns:
///     float: Reference expectation plus the constant energy shift, in hartree.
#[pyfunction]
#[pyo3(signature = (terms, mo_occ, core_constant = 0.0))]
pub fn numeric_hf_energy_gn(terms: &PyNumericTermsGn, mo_occ: Vec<f64>, core_constant: f64) -> f64 {
    numeric_hf_energy_with_cancellation_gn(terms, mo_occ, core_constant).0
}

/// Return the reference energy and absolute sum of G/N term contributions.
///
/// Args:
///     terms (NumericTermsGn): G/N terms.
///     mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
///         blocks.
///     core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
///         energies when needed.
///
/// Returns:
///     tuple[float, float]: Energy and absolute sum of term contributions in hartree. The constant
///         shift is added only to the energy.
#[pyfunction]
#[pyo3(signature = (terms, mo_occ, core_constant = 0.0))]
pub fn numeric_hf_energy_with_cancellation_gn(
    terms: &PyNumericTermsGn,
    mo_occ: Vec<f64>,
    core_constant: f64,
) -> (f64, f64) {
    match &terms.0 {
        AnyNumericTermsGn::C64W1(t) => {
            crate::basis::gn::energy::numeric_hf_energy_with_cancellation_gn(
                t,
                &mo_occ,
                core_constant,
            )
        }
        AnyNumericTermsGn::C64W2(t) => {
            crate::basis::gn::energy::numeric_hf_energy_with_cancellation_gn(
                t,
                &mo_occ,
                core_constant,
            )
        }
        AnyNumericTermsGn::C64W3(t) => {
            crate::basis::gn::energy::numeric_hf_energy_with_cancellation_gn(
                t,
                &mo_occ,
                core_constant,
            )
        }
        AnyNumericTermsGn::C64W4(t) => {
            crate::basis::gn::energy::numeric_hf_energy_with_cancellation_gn(
                t,
                &mo_occ,
                core_constant,
            )
        }
        AnyNumericTermsGn::F64W1(t) => {
            crate::basis::gn::energy::numeric_hf_energy_with_cancellation_gn(
                t,
                &mo_occ,
                core_constant,
            )
        }
        AnyNumericTermsGn::F64W2(t) => {
            crate::basis::gn::energy::numeric_hf_energy_with_cancellation_gn(
                t,
                &mo_occ,
                core_constant,
            )
        }
        AnyNumericTermsGn::F64W3(t) => {
            crate::basis::gn::energy::numeric_hf_energy_with_cancellation_gn(
                t,
                &mo_occ,
                core_constant,
            )
        }
        AnyNumericTermsGn::F64W4(t) => {
            crate::basis::gn::energy::numeric_hf_energy_with_cancellation_gn(
                t,
                &mo_occ,
                core_constant,
            )
        }
    }
}

/// Evaluate G/Z terms on the supplied reference occupations.
///
/// Args:
///     terms (NumericTermsGz): G/Z terms.
///     mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
///         blocks.
///     core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
///         energies when needed.
///
/// Returns:
///     float: Reference expectation plus the constant energy shift, in hartree.
#[pyfunction]
#[pyo3(signature = (terms, mo_occ, core_constant = 0.0))]
pub fn numeric_hf_energy_gz(terms: &PyNumericTermsGz, mo_occ: Vec<f64>, core_constant: f64) -> f64 {
    numeric_hf_energy_with_cancellation_gz(terms, mo_occ, core_constant).0
}

/// Return the reference energy and absolute sum of G/Z term contributions.
///
/// Args:
///     terms (NumericTermsGz): G/Z terms.
///     mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
///         blocks.
///     core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
///         energies when needed.
///
/// Returns:
///     tuple[float, float]: Energy and absolute sum of term contributions in hartree. The constant
///         shift is added only to the energy.
#[pyfunction]
#[pyo3(signature = (terms, mo_occ, core_constant = 0.0))]
pub fn numeric_hf_energy_with_cancellation_gz(
    terms: &PyNumericTermsGz,
    mo_occ: Vec<f64>,
    core_constant: f64,
) -> (f64, f64) {
    match &terms.0 {
        AnyNumericTermsGz::C64W1(t) => {
            crate::basis::gz::energy::numeric_hf_energy_with_cancellation_gz(
                t,
                &mo_occ,
                core_constant,
            )
        }
        AnyNumericTermsGz::C64W2(t) => {
            crate::basis::gz::energy::numeric_hf_energy_with_cancellation_gz(
                t,
                &mo_occ,
                core_constant,
            )
        }
        AnyNumericTermsGz::C64W3(t) => {
            crate::basis::gz::energy::numeric_hf_energy_with_cancellation_gz(
                t,
                &mo_occ,
                core_constant,
            )
        }
        AnyNumericTermsGz::C64W4(t) => {
            crate::basis::gz::energy::numeric_hf_energy_with_cancellation_gz(
                t,
                &mo_occ,
                core_constant,
            )
        }
        AnyNumericTermsGz::F64W1(t) => {
            crate::basis::gz::energy::numeric_hf_energy_with_cancellation_gz(
                t,
                &mo_occ,
                core_constant,
            )
        }
        AnyNumericTermsGz::F64W2(t) => {
            crate::basis::gz::energy::numeric_hf_energy_with_cancellation_gz(
                t,
                &mo_occ,
                core_constant,
            )
        }
        AnyNumericTermsGz::F64W3(t) => {
            crate::basis::gz::energy::numeric_hf_energy_with_cancellation_gz(
                t,
                &mo_occ,
                core_constant,
            )
        }
        AnyNumericTermsGz::F64W4(t) => {
            crate::basis::gz::energy::numeric_hf_energy_with_cancellation_gz(
                t,
                &mo_occ,
                core_constant,
            )
        }
    }
}
