#![allow(non_snake_case)]
//! Python bindings for building terms from integrals and operator strings.

use crate::basis::Basis;
use crate::basis::gc_term_tables::SymbolicTermsGc;
use crate::coefficient::Coeff;
use crate::operator::Operator;
use crate::python::types::PyOperator;
use crate::python::types_gc::AnyNumericTermsGc;
use crate::python::types_gc::AnySymbolicTermsGc;
use crate::python::types_gc::PyNumericTermsGc;
use crate::python::types_gc::PySymbolicTermsGc;
use crate::python::types_gn_gz::AnyNumericTermsGn;
use crate::python::types_gn_gz::AnyNumericTermsGz;
use crate::python::types_gn_gz::PyNumericTermsGn;
use crate::python::types_gn_gz::PyNumericTermsGz;
use num_complex::Complex;
use numpy::PyReadonlyArray2;
use numpy::PyReadonlyArray4;
use pyo3::prelude::*;

/// Build symbolic GC Hamiltonian terms from spatial integrals.
///
/// Args:
///     one_mo (numpy.ndarray): Spatial one-electron integrals in hartree, shape (n, n).
///     two_mo (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n).
///         two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂.
///         Thus two_mo[p,q,r,s] equals (ps|qr) in chemist notation.
///         Indices p,s share one electron coordinate and spin label, and q,r share the other.
///     basis (Basis): Ternary uses shared operators, and Quinary stores complete operator strings.
///     coeff_dtype (str): Coefficient type: "c64", "f64", or GC-only "f32".
///
/// Returns:
///     SymbolicTermsGc: Independent terms containing the result.
///
/// Raises:
///     ValueError: The shapes, spin orbital indices, coefficient type, or target basis are unsupported.
#[pyfunction]
#[pyo3(signature = (one_mo, two_mo, coeff_dtype = "c64", basis = Basis::Ternary))]
pub fn from_integrals_gc(
    one_mo: PyReadonlyArray2<Complex<f64>>,
    two_mo: PyReadonlyArray4<Complex<f64>>,
    coeff_dtype: &str,
    basis: Basis,
) -> PyResult<PySymbolicTermsGc> {
    // Check the GC basis before constructing terms in the selected coefficient type.
    if !matches!(basis, Basis::Ternary | Basis::Quinary) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "GC storage requires Ternary or Quinary",
        ));
    }
    let h_pq = one_mo.as_array();
    let h_pqrs = two_mo.as_array();
    let word_count = crate::basis::bit_string_word_count(2 * h_pq.shape()[0]).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("number of spin orbitals exceeds 256")
    })?;
    let any = match (coeff_dtype, word_count) {
        ("c64", 1) => AnySymbolicTermsGc::C64W1(crate::basis::gc_from_operator::from_integrals_gc(
            &h_pq, &h_pqrs, basis,
        )),
        ("c64", 2) => AnySymbolicTermsGc::C64W2(crate::basis::gc_from_operator::from_integrals_gc(
            &h_pq, &h_pqrs, basis,
        )),
        ("c64", 3) => AnySymbolicTermsGc::C64W3(crate::basis::gc_from_operator::from_integrals_gc(
            &h_pq, &h_pqrs, basis,
        )),
        ("c64", 4) => AnySymbolicTermsGc::C64W4(crate::basis::gc_from_operator::from_integrals_gc(
            &h_pq, &h_pqrs, basis,
        )),
        ("f64", 1) => AnySymbolicTermsGc::F64W1(crate::basis::gc_from_operator::from_integrals_gc(
            &h_pq, &h_pqrs, basis,
        )),
        ("f64", 2) => AnySymbolicTermsGc::F64W2(crate::basis::gc_from_operator::from_integrals_gc(
            &h_pq, &h_pqrs, basis,
        )),
        ("f64", 3) => AnySymbolicTermsGc::F64W3(crate::basis::gc_from_operator::from_integrals_gc(
            &h_pq, &h_pqrs, basis,
        )),
        ("f64", 4) => AnySymbolicTermsGc::F64W4(crate::basis::gc_from_operator::from_integrals_gc(
            &h_pq, &h_pqrs, basis,
        )),
        ("f32", 1) => AnySymbolicTermsGc::F32W1(crate::basis::gc_from_operator::from_integrals_gc(
            &h_pq, &h_pqrs, basis,
        )),
        ("f32", 2) => AnySymbolicTermsGc::F32W2(crate::basis::gc_from_operator::from_integrals_gc(
            &h_pq, &h_pqrs, basis,
        )),
        ("f32", 3) => AnySymbolicTermsGc::F32W3(crate::basis::gc_from_operator::from_integrals_gc(
            &h_pq, &h_pqrs, basis,
        )),
        ("f32", 4) => AnySymbolicTermsGc::F32W4(crate::basis::gc_from_operator::from_integrals_gc(
            &h_pq, &h_pqrs, basis,
        )),
        (other, _) => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown coeff_dtype {other:?}; expected \"c64\", \"f64\", or \"f32\""
            )));
        }
    };
    Ok(PySymbolicTermsGc(any))
}

/// Borrow the five UHF arrays as `Integrals::SpinResolved`, checking their common size `n`.
/// Each two-electron block uses `block[p,q,r,s] = (ps|qr)` in chemist notation.
pub(crate) fn spin_resolved_integrals<'a>(
    one_mo_s0: &'a PyReadonlyArray2<'_, Complex<f64>>,
    one_mo_s1: &'a PyReadonlyArray2<'_, Complex<f64>>,
    two_mo_s0s0: &'a PyReadonlyArray4<'_, Complex<f64>>,
    two_mo_s0s1: &'a PyReadonlyArray4<'_, Complex<f64>>,
    two_mo_s1s1: &'a PyReadonlyArray4<'_, Complex<f64>>,
) -> PyResult<crate::hamiltonian::Integrals<'a>> {
    // Borrow the spin blocks and require matching spatial-orbital dimensions.
    let h_pq = [one_mo_s0.as_array(), one_mo_s1.as_array()];
    let h_pqrs_same = [two_mo_s0s0.as_array(), two_mo_s1s1.as_array()];
    let h_pqrs_01 = two_mo_s0s1.as_array();
    let n = h_pq[0].shape()[0];
    let ok = h_pq.iter().all(|a| a.shape() == [n, n])
        && h_pqrs_same
            .iter()
            .chain(std::iter::once(&h_pqrs_01))
            .all(|a| a.shape() == [n, n, n, n]);
    if !ok {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "spin-resolved integrals must share one n (= {n}): one_mo_* (n, n), two_mo_* (n, n, n, n)"
        )));
    }
    Ok(crate::hamiltonian::Integrals::SpinResolved {
        h_pq,
        h_pqrs_same,
        h_pqrs_01,
    })
}

/// Build symbolic GC Hamiltonian terms from spin-dependent spatial integrals.
///
/// Each two-electron block uses spatial-orbital indices with the following order:
/// two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂.
/// The p,s indices share spin σ, and q,r share spin τ.
///
/// Args:
///     one_mo_s0 (numpy.ndarray): Spin-0 spatial one-electron integrals in hartree, shape (n, n).
///     one_mo_s1 (numpy.ndarray): Spin-1 spatial one-electron integrals in hartree, shape (n, n).
///     two_mo_s0s0 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
///         with block[p,q,r,s] = (ps|qr) in chemist notation. All indices use the indicated spin.
///     two_mo_s0s1 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
///         with block[p,q,r,s] = (ps|qr) in chemist notation. The p,s indices use spin 0 and q,r use spin 1.
///     two_mo_s1s1 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
///         with block[p,q,r,s] = (ps|qr) in chemist notation. All indices use the indicated spin.
///     basis (Basis): Ternary uses shared operators, and Quinary stores complete operator strings.
///     coeff_dtype (str): Coefficient type: "c64", "f64", or GC-only "f32".
///
/// Returns:
///     SymbolicTermsGc: Independent terms containing the result.
///
/// Raises:
///     ValueError: The shapes, spin orbital indices, coefficient type, or target basis are unsupported.
#[pyfunction]
#[pyo3(signature = (one_mo_s0, one_mo_s1, two_mo_s0s0, two_mo_s0s1, two_mo_s1s1, coeff_dtype = "c64", basis = Basis::Ternary))]
pub fn from_integrals_uhf_gc(
    one_mo_s0: PyReadonlyArray2<Complex<f64>>,
    one_mo_s1: PyReadonlyArray2<Complex<f64>>,
    two_mo_s0s0: PyReadonlyArray4<Complex<f64>>,
    two_mo_s0s1: PyReadonlyArray4<Complex<f64>>,
    two_mo_s1s1: PyReadonlyArray4<Complex<f64>>,
    coeff_dtype: &str,
    basis: Basis,
) -> PyResult<PySymbolicTermsGc> {
    // Check the GC basis before constructing terms in the selected coefficient type.
    if !matches!(basis, Basis::Ternary | Basis::Quinary) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "GC storage requires Ternary or Quinary",
        ));
    }
    let ints = spin_resolved_integrals(
        &one_mo_s0,
        &one_mo_s1,
        &two_mo_s0s0,
        &two_mo_s0s1,
        &two_mo_s1s1,
    )?;
    let word_count = crate::basis::bit_string_word_count(2 * one_mo_s0.as_array().shape()[0])
        .ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("number of spin orbitals exceeds 256")
        })?;
    let raw = || crate::hamiltonian::hamiltonian_raw_terms(&ints);
    let any =
        match (coeff_dtype, word_count) {
            ("c64", 1) => AnySymbolicTermsGc::C64W1(
                crate::basis::gc_from_operator::from_raw_terms_gc(raw(), basis),
            ),
            ("c64", 2) => AnySymbolicTermsGc::C64W2(
                crate::basis::gc_from_operator::from_raw_terms_gc(raw(), basis),
            ),
            ("c64", 3) => AnySymbolicTermsGc::C64W3(
                crate::basis::gc_from_operator::from_raw_terms_gc(raw(), basis),
            ),
            ("c64", 4) => AnySymbolicTermsGc::C64W4(
                crate::basis::gc_from_operator::from_raw_terms_gc(raw(), basis),
            ),
            ("f64", 1) => AnySymbolicTermsGc::F64W1(
                crate::basis::gc_from_operator::from_raw_terms_gc(raw(), basis),
            ),
            ("f64", 2) => AnySymbolicTermsGc::F64W2(
                crate::basis::gc_from_operator::from_raw_terms_gc(raw(), basis),
            ),
            ("f64", 3) => AnySymbolicTermsGc::F64W3(
                crate::basis::gc_from_operator::from_raw_terms_gc(raw(), basis),
            ),
            ("f64", 4) => AnySymbolicTermsGc::F64W4(
                crate::basis::gc_from_operator::from_raw_terms_gc(raw(), basis),
            ),
            ("f32", 1) => AnySymbolicTermsGc::F32W1(
                crate::basis::gc_from_operator::from_raw_terms_gc(raw(), basis),
            ),
            ("f32", 2) => AnySymbolicTermsGc::F32W2(
                crate::basis::gc_from_operator::from_raw_terms_gc(raw(), basis),
            ),
            ("f32", 3) => AnySymbolicTermsGc::F32W3(
                crate::basis::gc_from_operator::from_raw_terms_gc(raw(), basis),
            ),
            ("f32", 4) => AnySymbolicTermsGc::F32W4(
                crate::basis::gc_from_operator::from_raw_terms_gc(raw(), basis),
            ),
            (other, _) => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown coeff_dtype {other:?}; expected \"c64\", \"f64\", or \"f32\""
                )));
            }
        };
    Ok(PySymbolicTermsGc(any))
}

/// Reject an operator string that uses a spin orbital index twice. Both propagation engines (and the
/// C/G reduction) require operator index sets that do not overlap.
pub(crate) fn check_disjoint_indices(i: usize, ops: &[Operator]) -> PyResult<()> {
    crate::operator::validate_disjoint(ops).map_err(|message| {
        pyo3::exceptions::PyValueError::new_err(format!("ops_list[{i}]: {message}"))
    })
}

/// Expand disjoint G, C, N, and Z operator strings into G and C operator strings.
///
/// Args:
///     ops_list (list[list[Operator]]): Operator strings with disjoint spin-orbital indices.
///     coeffs (list[complex] | None): One coefficient per string, set to 1.0 if None.
///         Defaults to None.
///
/// Returns:
///     tuple[list[list[Operator]], list[complex]]: Expanded strings and their coefficients.
///
/// Raises:
///     ValueError: The coefficient count or an operator string is invalid.
#[pyfunction]
pub(crate) fn expand_input_operators(
    ops_list: Vec<Vec<PyOperator>>,
    coeffs: Option<Vec<Complex<f64>>>,
) -> PyResult<(Vec<Vec<PyOperator>>, Vec<Complex<f64>>)> {
    // Convert and validate Python input before expanding it with the core operator algebra.
    if coeffs.as_ref().is_some_and(|cs| cs.len() != ops_list.len()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "coeffs and ops_list must have equal lengths",
        ));
    }
    let mut output = Vec::new();
    let mut coefficients = Vec::new();
    for (i, ops) in ops_list.iter().enumerate() {
        let input = ops
            .iter()
            .map(PyOperator::to_inner)
            .collect::<PyResult<Vec<_>>>()?;
        let coefficient = coeffs.as_ref().map_or(Complex::new(1.0, 0.0), |cs| cs[i]);
        let terms = crate::operator::expand_gc(input, coefficient)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        for term in terms {
            output.push(term.ops.iter().map(PyOperator::from_inner).collect());
            coefficients.push(term.coeff);
        }
    }
    Ok((output, coefficients))
}

/// Build symbolic GC terms from disjoint operator strings, merging matching operator strings.
///
/// Args:
///     ops_list (list[list[Operator]]): Operator strings with disjoint, zero-based spin-orbital
///         indices within each operator string.
///     coeffs (list[complex] or None): One coefficient per operator string.
///         Set to 1.0 for each string if None. Defaults to None.
///     basis (Basis): Ternary uses shared operators, and Quinary stores complete operator strings.
///     coeff_dtype (str): Coefficient type: "c64", "f64", or GC-only "f32".
///
/// Returns:
///     SymbolicTermsGc: Independent terms containing the result.
///
/// Raises:
///     ValueError: The shapes, spin orbital indices, coefficient type, or target basis are unsupported.
#[pyfunction]
#[pyo3(signature = (ops_list, coeffs = None, coeff_dtype = "c64", basis = Basis::Ternary, n_spin_orbitals = None))]
pub fn symbolic_from_ops_gc(
    ops_list: Vec<Vec<PyOperator>>,
    coeffs: Option<Vec<Complex<f64>>>,
    coeff_dtype: &str,
    basis: Basis,
    n_spin_orbitals: Option<usize>,
) -> PyResult<PySymbolicTermsGc> {
    let largest = ops_list
        .iter()
        .flatten()
        .flat_map(|op| op.lower.iter().chain(&op.upper))
        .copied()
        .max()
        .unwrap_or(-1);
    let n = n_spin_orbitals.unwrap_or((largest + 1) as usize);
    let word_count = crate::basis::bit_string_word_count(n).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("number of spin orbitals exceeds 256")
    })?;
    // Check the GC basis before constructing terms in the selected coefficient type.
    if !matches!(basis, Basis::Ternary | Basis::Quinary) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "GC storage requires Ternary or Quinary",
        ));
    }
    if let Some(cs) = &coeffs {
        if cs.len() != ops_list.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "coeffs length ({}) must match ops_list length ({})",
                cs.len(),
                ops_list.len()
            )));
        }
    }
    let mut strings: Vec<(Vec<Operator>, Complex<f64>)> = Vec::with_capacity(ops_list.len());
    for (i, ops) in ops_list.iter().enumerate() {
        let inner: Vec<Operator> = ops
            .iter()
            .map(PyOperator::to_inner)
            .collect::<PyResult<_>>()?;
        check_disjoint_indices(i, &inner)?;
        strings.push((
            inner,
            coeffs.as_ref().map_or(Complex::new(1.0, 0.0), |cs| cs[i]),
        ));
    }
    /// Convert complex coefficients and merge constant symbolic operator strings.
    fn build<C: Coeff, const W: usize>(
        strings: Vec<(Vec<Operator>, Complex<f64>)>,
        basis: Basis,
    ) -> SymbolicTermsGc<C, W> {
        crate::basis::gc_from_operator::prop_terms_from_op_strings_with_basis(
            strings.into_iter().map(|(o, c)| (o, C::from_complex(c))),
            basis,
        )
    }
    let any = match (coeff_dtype, word_count) {
        ("c64", 1) => AnySymbolicTermsGc::C64W1(build(strings, basis)),
        ("c64", 2) => AnySymbolicTermsGc::C64W2(build(strings, basis)),
        ("c64", 3) => AnySymbolicTermsGc::C64W3(build(strings, basis)),
        ("c64", 4) => AnySymbolicTermsGc::C64W4(build(strings, basis)),
        ("f64", 1) => AnySymbolicTermsGc::F64W1(build(strings, basis)),
        ("f64", 2) => AnySymbolicTermsGc::F64W2(build(strings, basis)),
        ("f64", 3) => AnySymbolicTermsGc::F64W3(build(strings, basis)),
        ("f64", 4) => AnySymbolicTermsGc::F64W4(build(strings, basis)),
        ("f32", 1) => AnySymbolicTermsGc::F32W1(build(strings, basis)),
        ("f32", 2) => AnySymbolicTermsGc::F32W2(build(strings, basis)),
        ("f32", 3) => AnySymbolicTermsGc::F32W3(build(strings, basis)),
        ("f32", 4) => AnySymbolicTermsGc::F32W4(build(strings, basis)),
        (other, _) => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown coeff_dtype {other:?}; expected \"c64\", \"f64\", or \"f32\""
            )));
        }
    };
    Ok(PySymbolicTermsGc(any))
}

/// Build numeric GC terms from disjoint operator strings and merge matching strings.
///
/// Args:
///     ops_list (list[list[Operator]]): Operator strings with disjoint spin-orbital indices.
///     coeffs (list[complex] or None): One coefficient per string, set to 1.0 if None.
///         Defaults to None.
///     coeff_dtype (str): Coefficient type, "c64", "f64", or "f32".
///     basis (Basis): Ternary or Quinary output basis.
///
/// Returns:
///     NumericTermsGc: Independent numeric terms in the selected basis.
///
/// Raises:
///     ValueError: The strings, coefficients, coefficient type, or basis are invalid.
#[pyfunction]
#[pyo3(signature = (ops_list, coeffs = None, coeff_dtype = "c64", basis = Basis::Ternary, n_spin_orbitals = None))]
pub fn numeric_from_ops_gc(
    ops_list: Vec<Vec<PyOperator>>,
    coeffs: Option<Vec<Complex<f64>>>,
    coeff_dtype: &str,
    basis: Basis,
    n_spin_orbitals: Option<usize>,
) -> PyResult<PyNumericTermsGc> {
    let largest = ops_list
        .iter()
        .flatten()
        .flat_map(|op| op.lower.iter().chain(&op.upper))
        .copied()
        .max()
        .unwrap_or(-1);
    let n = n_spin_orbitals.unwrap_or((largest + 1) as usize);
    let word_count = crate::basis::bit_string_word_count(n).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("number of spin orbitals exceeds 256")
    })?;
    // Check the GC basis before constructing terms in the selected coefficient type.
    if !matches!(basis, Basis::Ternary | Basis::Quinary) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "GC storage requires Ternary or Quinary",
        ));
    }
    if coeffs.as_ref().is_some_and(|cs| cs.len() != ops_list.len()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "coeffs and ops_list must have equal lengths",
        ));
    }
    let mut raw = Vec::with_capacity(ops_list.len());
    for (i, ops) in ops_list.iter().enumerate() {
        let ops: Vec<Operator> = ops
            .iter()
            .map(PyOperator::to_inner)
            .collect::<PyResult<_>>()?;
        check_disjoint_indices(i, &ops)?;
        raw.push(crate::operator::OperatorStringWithCoeff {
            ops,
            coeff: coeffs.as_ref().map_or(Complex::new(1.0, 0.0), |cs| cs[i]),
        });
    }
    let raw = crate::basis::conversion::prepare_gc(raw, basis == Basis::Quinary);
    let terms = match (coeff_dtype, word_count) {
        ("c64", 1) => AnyNumericTermsGc::C64W1(crate::basis::conversion::build_gc(raw, basis)),
        ("c64", 2) => AnyNumericTermsGc::C64W2(crate::basis::conversion::build_gc(raw, basis)),
        ("c64", 3) => AnyNumericTermsGc::C64W3(crate::basis::conversion::build_gc(raw, basis)),
        ("c64", 4) => AnyNumericTermsGc::C64W4(crate::basis::conversion::build_gc(raw, basis)),
        ("f64", 1) => AnyNumericTermsGc::F64W1(crate::basis::conversion::build_gc(raw, basis)),
        ("f64", 2) => AnyNumericTermsGc::F64W2(crate::basis::conversion::build_gc(raw, basis)),
        ("f64", 3) => AnyNumericTermsGc::F64W3(crate::basis::conversion::build_gc(raw, basis)),
        ("f64", 4) => AnyNumericTermsGc::F64W4(crate::basis::conversion::build_gc(raw, basis)),
        ("f32", 1) => AnyNumericTermsGc::F32W1(crate::basis::conversion::build_gc(raw, basis)),
        ("f32", 2) => AnyNumericTermsGc::F32W2(crate::basis::conversion::build_gc(raw, basis)),
        ("f32", 3) => AnyNumericTermsGc::F32W3(crate::basis::conversion::build_gc(raw, basis)),
        ("f32", 4) => AnyNumericTermsGc::F32W4(crate::basis::conversion::build_gc(raw, basis)),
        (other, _) => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown coeff_dtype {other:?}; expected \"c64\", \"f64\", or \"f32\""
            )));
        }
    };
    Ok(PyNumericTermsGc(terms))
}

/// Build number-basis terms using the smallest spin-orbital bit-string word count and requested coefficient type.
pub(crate) fn build_any_numeric_terms_gn(
    raw: Vec<crate::operator::OperatorStringWithCoeff>,
    n_spin_orbitals: usize,
    coeff_dtype: &str,
) -> PyResult<AnyNumericTermsGn> {
    let word_count = crate::basis::bit_string_word_count(n_spin_orbitals).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "n_spin_orbitals {n_spin_orbitals} exceeds the maximum number of spin orbitals \
             (the minimal G/N basis supports at most {} spin-orbitals)",
            crate::basis::MAX_SPIN_ORBITALS
        ))
    })?;
    let any =
        match (coeff_dtype, word_count) {
            ("c64", 1) => AnyNumericTermsGn::C64W1(
                crate::basis::gn::from_operator::from_raw_terms_gn(raw, n_spin_orbitals),
            ),
            ("c64", 2) => AnyNumericTermsGn::C64W2(
                crate::basis::gn::from_operator::from_raw_terms_gn(raw, n_spin_orbitals),
            ),
            ("c64", 3) => AnyNumericTermsGn::C64W3(
                crate::basis::gn::from_operator::from_raw_terms_gn(raw, n_spin_orbitals),
            ),
            ("c64", 4) => AnyNumericTermsGn::C64W4(
                crate::basis::gn::from_operator::from_raw_terms_gn(raw, n_spin_orbitals),
            ),
            ("f64", 1) => AnyNumericTermsGn::F64W1(
                crate::basis::gn::from_operator::from_raw_terms_gn(raw, n_spin_orbitals),
            ),
            ("f64", 2) => AnyNumericTermsGn::F64W2(
                crate::basis::gn::from_operator::from_raw_terms_gn(raw, n_spin_orbitals),
            ),
            ("f64", 3) => AnyNumericTermsGn::F64W3(
                crate::basis::gn::from_operator::from_raw_terms_gn(raw, n_spin_orbitals),
            ),
            ("f64", 4) => AnyNumericTermsGn::F64W4(
                crate::basis::gn::from_operator::from_raw_terms_gn(raw, n_spin_orbitals),
            ),
            (other, _) => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown coeff_dtype {other:?}; expected \"c64\" or \"f64\" (no \"f32\": the \
                 minimal basis relies on exact ± cancellation, which f32 cannot deliver)"
                )));
            }
        };
    Ok(any)
}

/// Build G/N Hamiltonian terms from spatial integrals.
///
/// Args:
///     one_mo (numpy.ndarray): Spatial one-electron integrals in hartree, shape (n, n).
///     two_mo (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n).
///         two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂.
///         Thus two_mo[p,q,r,s] equals (ps|qr) in chemist notation.
///         Indices p,s share one electron coordinate and spin label, and q,r share the other.
///     coeff_dtype (str): Coefficient type: "c64" or "f64".
///
/// Returns:
///     NumericTermsGn: Independent terms containing the Hamiltonian.
///
/// Raises:
///     ValueError: The shapes or coefficient type are unsupported.
#[pyfunction]
#[pyo3(signature = (one_mo, two_mo, coeff_dtype = "c64"))]
pub fn from_integrals_gn(
    one_mo: PyReadonlyArray2<Complex<f64>>,
    two_mo: PyReadonlyArray4<Complex<f64>>,
    coeff_dtype: &str,
) -> PyResult<PyNumericTermsGn> {
    let h_pq = one_mo.as_array();
    let h_pqrs = two_mo.as_array();
    let n_spin_orbitals = 2 * h_pq.shape()[0];
    let raw =
        crate::hamiltonian::hamiltonian_raw_terms(&crate::hamiltonian::Integrals::Restricted {
            h_pq: h_pq.view(),
            h_pqrs: h_pqrs.view(),
        });
    let any = build_any_numeric_terms_gn(raw, n_spin_orbitals, coeff_dtype)?;
    Ok(PyNumericTermsGn(any))
}

/// Build G/N Hamiltonian terms from spin-dependent spatial integrals.
///
/// Each two-electron block uses spatial-orbital indices with the following order:
/// two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂.
/// The p,s indices share spin σ, and q,r share spin τ.
///
/// Args:
///     one_mo_s0 (numpy.ndarray): Spin-0 spatial one-electron integrals in hartree, shape (n, n).
///     one_mo_s1 (numpy.ndarray): Spin-1 spatial one-electron integrals in hartree, shape (n, n).
///     two_mo_s0s0 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
///         with block[p,q,r,s] = (ps|qr) in chemist notation. All indices use spin 0.
///     two_mo_s0s1 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
///         with block[p,q,r,s] = (ps|qr) in chemist notation. The p,s indices use spin 0 and q,r use spin 1.
///     two_mo_s1s1 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
///         with block[p,q,r,s] = (ps|qr) in chemist notation. All indices use spin 1.
///     coeff_dtype (str): Coefficient type: "c64" or "f64".
///
/// Returns:
///     NumericTermsGn: Independent terms containing the Hamiltonian.
///
/// Raises:
///     ValueError: The shapes or coefficient type are unsupported.
#[pyfunction]
#[pyo3(signature = (one_mo_s0, one_mo_s1, two_mo_s0s0, two_mo_s0s1, two_mo_s1s1, coeff_dtype = "c64"))]
pub fn from_integrals_uhf_gn(
    one_mo_s0: PyReadonlyArray2<Complex<f64>>,
    one_mo_s1: PyReadonlyArray2<Complex<f64>>,
    two_mo_s0s0: PyReadonlyArray4<Complex<f64>>,
    two_mo_s0s1: PyReadonlyArray4<Complex<f64>>,
    two_mo_s1s1: PyReadonlyArray4<Complex<f64>>,
    coeff_dtype: &str,
) -> PyResult<PyNumericTermsGn> {
    let ints = crate::python::construction::spin_resolved_integrals(
        &one_mo_s0,
        &one_mo_s1,
        &two_mo_s0s0,
        &two_mo_s0s1,
        &two_mo_s1s1,
    )?;
    let n_spin_orbitals = 2 * one_mo_s0.as_array().shape()[0];
    let any = build_any_numeric_terms_gn(
        crate::hamiltonian::hamiltonian_raw_terms(&ints),
        n_spin_orbitals,
        coeff_dtype,
    )?;
    Ok(PyNumericTermsGn(any))
}

/// Build G/N terms from disjoint G, C, N, and Z strings, merging matching strings.
///
/// Args:
///     ops_list (list[list[Operator]]): G/C/N/Z strings with disjoint, zero-based spin-orbital
///         indices within each operator string.
///     n_spin_orbitals (int): Number of spin orbitals, at most 256.
///     coeffs (list[complex] or None): One coefficient per operator string.
///         Set to 1.0 for each string if None. Defaults to None.
///     coeff_dtype (str): Coefficient type: "c64" or "f64".
///
/// Returns:
///     NumericTermsGn: Independent terms containing the result.
///
/// Raises:
///     ValueError: The operator strings, spin orbital indices, coefficients, or coefficient type are
///         invalid.
#[pyfunction]
#[pyo3(signature=(ops_list, n_spin_orbitals, coeffs=None, coeff_dtype="c64"))]
pub(crate) fn numeric_from_ops_gn(
    ops_list: Vec<Vec<PyOperator>>,
    n_spin_orbitals: usize,
    coeffs: Option<Vec<Complex<f64>>>,
    coeff_dtype: &str,
) -> PyResult<PyNumericTermsGn> {
    let raw = crate::python::conversion::raw_operators(ops_list, coeffs, n_spin_orbitals)?;
    Ok(PyNumericTermsGn(build_any_numeric_terms_gn(
        raw,
        n_spin_orbitals,
        coeff_dtype,
    )?))
}

/// Build parity-basis terms using the smallest spin-orbital bit-string word count and requested coefficient type.
pub(crate) fn build_any_numeric_terms_gz(
    raw: Vec<crate::operator::OperatorStringWithCoeff>,
    n_spin_orbitals: usize,
    coeff_dtype: &str,
) -> PyResult<AnyNumericTermsGz> {
    let word_count = crate::basis::bit_string_word_count(n_spin_orbitals).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "n_spin_orbitals {n_spin_orbitals} exceeds the maximum number of spin orbitals \
             (the minimal G/Z basis supports at most {} spin-orbitals)",
            crate::basis::MAX_SPIN_ORBITALS
        ))
    })?;
    let any =
        match (coeff_dtype, word_count) {
            ("c64", 1) => AnyNumericTermsGz::C64W1(
                crate::basis::gz::from_operator::from_raw_terms_gz(raw, n_spin_orbitals),
            ),
            ("c64", 2) => AnyNumericTermsGz::C64W2(
                crate::basis::gz::from_operator::from_raw_terms_gz(raw, n_spin_orbitals),
            ),
            ("c64", 3) => AnyNumericTermsGz::C64W3(
                crate::basis::gz::from_operator::from_raw_terms_gz(raw, n_spin_orbitals),
            ),
            ("c64", 4) => AnyNumericTermsGz::C64W4(
                crate::basis::gz::from_operator::from_raw_terms_gz(raw, n_spin_orbitals),
            ),
            ("f64", 1) => AnyNumericTermsGz::F64W1(
                crate::basis::gz::from_operator::from_raw_terms_gz(raw, n_spin_orbitals),
            ),
            ("f64", 2) => AnyNumericTermsGz::F64W2(
                crate::basis::gz::from_operator::from_raw_terms_gz(raw, n_spin_orbitals),
            ),
            ("f64", 3) => AnyNumericTermsGz::F64W3(
                crate::basis::gz::from_operator::from_raw_terms_gz(raw, n_spin_orbitals),
            ),
            ("f64", 4) => AnyNumericTermsGz::F64W4(
                crate::basis::gz::from_operator::from_raw_terms_gz(raw, n_spin_orbitals),
            ),
            (other, _) => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown coeff_dtype {other:?}; expected \"c64\" or \"f64\" (no \"f32\": the \
                 minimal bases rely on exact ± cancellation, which f32 cannot deliver)"
                )));
            }
        };
    Ok(any)
}

/// Build G/Z Hamiltonian terms from spatial integrals.
///
/// Args:
///     one_mo (numpy.ndarray): Spatial one-electron integrals in hartree, shape (n, n).
///     two_mo (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n).
///         two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂.
///         Thus two_mo[p,q,r,s] equals (ps|qr) in chemist notation.
///         Indices p,s share one electron coordinate and spin label, and q,r share the other.
///     coeff_dtype (str): Coefficient type: "c64" or "f64".
///
/// Returns:
///     NumericTermsGz: Independent terms containing the Hamiltonian.
///
/// Raises:
///     ValueError: The shapes or coefficient type are unsupported.
#[pyfunction]
#[pyo3(signature = (one_mo, two_mo, coeff_dtype = "c64"))]
pub fn from_integrals_gz(
    one_mo: PyReadonlyArray2<Complex<f64>>,
    two_mo: PyReadonlyArray4<Complex<f64>>,
    coeff_dtype: &str,
) -> PyResult<PyNumericTermsGz> {
    let h_pq = one_mo.as_array();
    let h_pqrs = two_mo.as_array();
    let n_spin_orbitals = 2 * h_pq.shape()[0];
    let raw =
        crate::hamiltonian::hamiltonian_raw_terms(&crate::hamiltonian::Integrals::Restricted {
            h_pq: h_pq.view(),
            h_pqrs: h_pqrs.view(),
        });
    let any = build_any_numeric_terms_gz(raw, n_spin_orbitals, coeff_dtype)?;
    Ok(PyNumericTermsGz(any))
}

/// Build G/Z Hamiltonian terms from spin-dependent spatial integrals.
///
/// Each two-electron block uses spatial-orbital indices with the following order:
/// two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂.
/// The p,s indices share spin σ, and q,r share spin τ.
///
/// Args:
///     one_mo_s0 (numpy.ndarray): Spin-0 spatial one-electron integrals in hartree, shape (n, n).
///     one_mo_s1 (numpy.ndarray): Spin-1 spatial one-electron integrals in hartree, shape (n, n).
///     two_mo_s0s0 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
///         with block[p,q,r,s] = (ps|qr) in chemist notation. All indices use spin 0.
///     two_mo_s0s1 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
///         with block[p,q,r,s] = (ps|qr) in chemist notation. The p,s indices use spin 0 and q,r use spin 1.
///     two_mo_s1s1 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
///         with block[p,q,r,s] = (ps|qr) in chemist notation. All indices use spin 1.
///     coeff_dtype (str): Coefficient type: "c64" or "f64".
///
/// Returns:
///     NumericTermsGz: Independent terms containing the Hamiltonian.
///
/// Raises:
///     ValueError: The shapes or coefficient type are unsupported.
#[pyfunction]
#[pyo3(signature = (one_mo_s0, one_mo_s1, two_mo_s0s0, two_mo_s0s1, two_mo_s1s1, coeff_dtype = "c64"))]
pub fn from_integrals_uhf_gz(
    one_mo_s0: PyReadonlyArray2<Complex<f64>>,
    one_mo_s1: PyReadonlyArray2<Complex<f64>>,
    two_mo_s0s0: PyReadonlyArray4<Complex<f64>>,
    two_mo_s0s1: PyReadonlyArray4<Complex<f64>>,
    two_mo_s1s1: PyReadonlyArray4<Complex<f64>>,
    coeff_dtype: &str,
) -> PyResult<PyNumericTermsGz> {
    let ints = crate::python::construction::spin_resolved_integrals(
        &one_mo_s0,
        &one_mo_s1,
        &two_mo_s0s0,
        &two_mo_s0s1,
        &two_mo_s1s1,
    )?;
    let n_spin_orbitals = 2 * one_mo_s0.as_array().shape()[0];
    let any = build_any_numeric_terms_gz(
        crate::hamiltonian::hamiltonian_raw_terms(&ints),
        n_spin_orbitals,
        coeff_dtype,
    )?;
    Ok(PyNumericTermsGz(any))
}

/// Build G/Z terms from disjoint G, C, N, and Z strings, merging matching strings.
///
/// Args:
///     ops_list (list[list[Operator]]): G/C/N/Z strings with disjoint, zero-based spin-orbital
///         indices within each operator string.
///     n_spin_orbitals (int): Number of spin orbitals, at most 256.
///     coeffs (list[complex] or None): One coefficient per operator string.
///         Set to 1.0 for each string if None. Defaults to None.
///     coeff_dtype (str): Coefficient type: "c64" or "f64".
///
/// Returns:
///     NumericTermsGz: Independent terms containing the result.
///
/// Raises:
///     ValueError: The operator strings, spin orbital indices, coefficients, or coefficient type are
///         invalid.
#[pyfunction]
#[pyo3(signature=(ops_list, n_spin_orbitals, coeffs=None, coeff_dtype="c64"))]
pub(crate) fn numeric_from_ops_gz(
    ops_list: Vec<Vec<PyOperator>>,
    n_spin_orbitals: usize,
    coeffs: Option<Vec<Complex<f64>>>,
    coeff_dtype: &str,
) -> PyResult<PyNumericTermsGz> {
    let raw = crate::python::conversion::raw_operators(ops_list, coeffs, n_spin_orbitals)?;
    Ok(PyNumericTermsGz(build_any_numeric_terms_gz(
        raw,
        n_spin_orbitals,
        coeff_dtype,
    )?))
}
