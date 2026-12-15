#![allow(non_snake_case)]
//! Python bindings for term statistics and energy diagnostics.

use crate::basis::gc_statistics::debug_duplicate_trig_pairs;
use crate::python::types_gc::PyNumericTermsGc;
use crate::python::types_gc::PySymbolicTermsGc;
use crate::python::types_gn_gz::AnyNumericTermsGz;
use crate::python::types_gn_gz::PyNumericTermsGz;
use pyo3::prelude::*;

/// Count numeric GC terms, operators, and storage sizes.
///
/// Args:
///     terms (NumericTermsGc): Terms in the basis required by this operation.
///     count_distinct (bool): Count distinct operator index sets when True.
///
/// Returns:
///     dict: Counts and histograms for the requested terms or propagation step.
#[pyfunction]
#[pyo3(signature = (terms, count_distinct = true))]
pub fn numeric_terms_stats_gc<'py>(
    py: Python<'py>,
    terms: &PyNumericTermsGc,
    count_distinct: bool,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let st = match &terms.0 {
        crate::python::types_gc::AnyNumericTermsGc::C64W1(t) => {
            crate::basis::gc_statistics::terms_stats_gc(t, count_distinct)
        }
        crate::python::types_gc::AnyNumericTermsGc::C64W2(t) => {
            crate::basis::gc_statistics::terms_stats_gc(t, count_distinct)
        }
        crate::python::types_gc::AnyNumericTermsGc::C64W3(t) => {
            crate::basis::gc_statistics::terms_stats_gc(t, count_distinct)
        }
        crate::python::types_gc::AnyNumericTermsGc::C64W4(t) => {
            crate::basis::gc_statistics::terms_stats_gc(t, count_distinct)
        }
        crate::python::types_gc::AnyNumericTermsGc::F64W1(t) => {
            crate::basis::gc_statistics::terms_stats_gc(t, count_distinct)
        }
        crate::python::types_gc::AnyNumericTermsGc::F64W2(t) => {
            crate::basis::gc_statistics::terms_stats_gc(t, count_distinct)
        }
        crate::python::types_gc::AnyNumericTermsGc::F64W3(t) => {
            crate::basis::gc_statistics::terms_stats_gc(t, count_distinct)
        }
        crate::python::types_gc::AnyNumericTermsGc::F64W4(t) => {
            crate::basis::gc_statistics::terms_stats_gc(t, count_distinct)
        }
        crate::python::types_gc::AnyNumericTermsGc::F32W1(t) => {
            crate::basis::gc_statistics::terms_stats_gc(t, count_distinct)
        }
        crate::python::types_gc::AnyNumericTermsGc::F32W2(t) => {
            crate::basis::gc_statistics::terms_stats_gc(t, count_distinct)
        }
        crate::python::types_gc::AnyNumericTermsGc::F32W3(t) => {
            crate::basis::gc_statistics::terms_stats_gc(t, count_distinct)
        }
        crate::python::types_gc::AnyNumericTermsGc::F32W4(t) => {
            crate::basis::gc_statistics::terms_stats_gc(t, count_distinct)
        }
    };
    let d = pyo3::types::PyDict::new(py);
    d.set_item("n_terms", st.n_terms)?;
    d.set_item("len_hist", st.len_hist)?;
    d.set_item("n_slots_c", st.n_slots_c)?;
    d.set_item("n_slots_g", st.n_slots_g)?;
    d.set_item("n_distinct_c_ops", st.n_distinct_c_ops)?;
    d.set_item("n_distinct_g_ops", st.n_distinct_g_ops)?;
    d.set_item("n_distinct_c_proj", st.n_distinct_c_proj)?;
    d.set_item("n_distinct_g_proj", st.n_distinct_g_proj)?;
    d.set_item("n_distinct_unordered", st.n_distinct_unordered)?;
    d.set_item("n_slots_in_c_proj", st.n_slots_in_c_proj)?;
    d.set_item("n_slots_in_g_proj", st.n_slots_in_g_proj)?;
    d.set_item("n_index_entries", st.n_index_entries)?;
    d.set_item("n_overflow_entries", st.n_overflow_entries)?;
    d.set_item("n_terms_no_c", st.n_terms_no_c)?;
    d.set_item("n_terms_no_g", st.n_terms_no_g)?;
    d.set_item("bitop_bytes", st.bitop_bytes)?;
    d.set_item("opstring_bytes", st.opstring_bytes)?;
    d.set_item("term_bytes", st.term_bytes)?;
    d.set_item("opstring_inline_cap", st.opstring_inline_cap)?;
    Ok(d)
}

/// Print groups of duplicate trig_function operator strings to standard error.
///
/// Args:
///     terms (SymbolicTermsGc): Terms in the basis required by this operation.
///     max_groups (int): Maximum number of duplicate groups to print.
#[pyfunction]
#[pyo3(signature = (terms, max_groups = 20))]
pub fn debug_trig_pairs_gc(terms: &PySymbolicTermsGc, max_groups: usize) {
    match &terms.0 {
        crate::python::types_gc::AnySymbolicTermsGc::C64W1(t) => {
            debug_duplicate_trig_pairs(t, max_groups)
        }
        crate::python::types_gc::AnySymbolicTermsGc::C64W2(t) => {
            debug_duplicate_trig_pairs(t, max_groups)
        }
        crate::python::types_gc::AnySymbolicTermsGc::C64W3(t) => {
            debug_duplicate_trig_pairs(t, max_groups)
        }
        crate::python::types_gc::AnySymbolicTermsGc::C64W4(t) => {
            debug_duplicate_trig_pairs(t, max_groups)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W1(t) => {
            debug_duplicate_trig_pairs(t, max_groups)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W2(t) => {
            debug_duplicate_trig_pairs(t, max_groups)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W3(t) => {
            debug_duplicate_trig_pairs(t, max_groups)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F64W4(t) => {
            debug_duplicate_trig_pairs(t, max_groups)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W1(t) => {
            debug_duplicate_trig_pairs(t, max_groups)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W2(t) => {
            debug_duplicate_trig_pairs(t, max_groups)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W3(t) => {
            debug_duplicate_trig_pairs(t, max_groups)
        }
        crate::python::types_gc::AnySymbolicTermsGc::F32W4(t) => {
            debug_duplicate_trig_pairs(t, max_groups)
        }
    };
}

/// Return statistics for all terms for G/Z terms.
///
/// Args:
///     terms (NumericTermsGz): G/Z terms.
///     count_distinct (bool): Count distinct G and Z parts when True. Otherwise both counts are zero.
///
/// Returns:
///     dict[str, Any]: `n_terms`, the distinct counts `n_distinct_g` and `n_distinct_z`, the
///         dimension-normalized squared Hilbert-Schmidt norm `hs_norm2`, the coefficient sum `abs_sum`,
///         and the lists `w_count`, `w_abs`, and `w_sq` indexed by Majorana weight.
#[pyfunction]
#[pyo3(signature = (terms, count_distinct = true))]
pub fn terms_stats_gz<'py>(
    py: Python<'py>,
    terms: &PyNumericTermsGz,
    count_distinct: bool,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let st = match &terms.0 {
        AnyNumericTermsGz::C64W1(t) => {
            crate::basis::gz::statistics::terms_stats_gz(t, count_distinct)
        }
        AnyNumericTermsGz::C64W2(t) => {
            crate::basis::gz::statistics::terms_stats_gz(t, count_distinct)
        }
        AnyNumericTermsGz::C64W3(t) => {
            crate::basis::gz::statistics::terms_stats_gz(t, count_distinct)
        }
        AnyNumericTermsGz::C64W4(t) => {
            crate::basis::gz::statistics::terms_stats_gz(t, count_distinct)
        }
        AnyNumericTermsGz::F64W1(t) => {
            crate::basis::gz::statistics::terms_stats_gz(t, count_distinct)
        }
        AnyNumericTermsGz::F64W2(t) => {
            crate::basis::gz::statistics::terms_stats_gz(t, count_distinct)
        }
        AnyNumericTermsGz::F64W3(t) => {
            crate::basis::gz::statistics::terms_stats_gz(t, count_distinct)
        }
        AnyNumericTermsGz::F64W4(t) => {
            crate::basis::gz::statistics::terms_stats_gz(t, count_distinct)
        }
    };
    let d = pyo3::types::PyDict::new(py);
    d.set_item("n_terms", st.n_terms)?;
    d.set_item("n_distinct_g", st.n_distinct_g)?;
    d.set_item("n_distinct_z", st.n_distinct_z)?;
    d.set_item("hs_norm2", st.hs_norm2)?;
    d.set_item("abs_sum", st.abs_sum)?;
    d.set_item("w_count", st.w_count)?;
    d.set_item("w_abs", st.w_abs)?;
    d.set_item("w_sq", st.w_sq)?;
    Ok(d)
}

/// Return coefficient sums on the joint grid of G weight and Z weight.
///
/// Args:
///     terms (NumericTermsGz): G/Z terms.
///
/// Returns:
///     dict[str, Any]: Grid sizes `n_g` and `n_z`, and the flat row-major lists `count`, `abs`,
///         and `sq` of length `n_g * n_z`, indexed by `g_weight * n_z + z_weight`.
#[pyfunction]
#[pyo3(signature = (terms))]
pub fn weight_joint_gz<'py>(
    py: Python<'py>,
    terms: &PyNumericTermsGz,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let j = match &terms.0 {
        AnyNumericTermsGz::C64W1(t) => crate::basis::gz::statistics::weight_joint_gz(t),
        AnyNumericTermsGz::C64W2(t) => crate::basis::gz::statistics::weight_joint_gz(t),
        AnyNumericTermsGz::C64W3(t) => crate::basis::gz::statistics::weight_joint_gz(t),
        AnyNumericTermsGz::C64W4(t) => crate::basis::gz::statistics::weight_joint_gz(t),
        AnyNumericTermsGz::F64W1(t) => crate::basis::gz::statistics::weight_joint_gz(t),
        AnyNumericTermsGz::F64W2(t) => crate::basis::gz::statistics::weight_joint_gz(t),
        AnyNumericTermsGz::F64W3(t) => crate::basis::gz::statistics::weight_joint_gz(t),
        AnyNumericTermsGz::F64W4(t) => crate::basis::gz::statistics::weight_joint_gz(t),
    };
    let d = pyo3::types::PyDict::new(py);
    d.set_item("n_g", j.n_g)?;
    d.set_item("n_z", j.n_z)?;
    d.set_item("count", j.count)?;
    d.set_item("abs", j.abs)?;
    d.set_item("sq", j.sq)?;
    Ok(d)
}
