#![allow(non_snake_case)]
//! Python bindings for basis and term conversions and operator export.

use crate::basis::Basis;
use crate::basis::conversion;
use crate::basis::conversion::GnGzString;
use crate::basis::conversion::TermGnGz;
use crate::basis::gc_term_tables::SymbolicTermsGc;
use crate::basis::gn::string::GnString;
use crate::basis::gz::string::GzString;
use crate::coefficient::Coeff;
use crate::operator::OperatorStringWithCoeff;
use crate::operator::{NString, ZString};
use crate::python::construction::build_any_numeric_terms_gn;
use crate::python::construction::build_any_numeric_terms_gz;
use crate::python::types::PyOperator;
use crate::python::types_gc::AnyNumericTermsGc;
use crate::python::types_gc::AnySymbolicTermsGc;
use crate::python::types_gc::PyNumericTermsGc;
use crate::python::types_gc::PySymbolicTermsGc;
use crate::python::types_gn_gz::AnyNumericTermsGn;
use crate::python::types_gn_gz::AnyNumericTermsGz;
use crate::python::types_gn_gz::PyNumericTermsGn;
use crate::python::types_gn_gz::PyNumericTermsGz;
use crate::python::types_gn_gz::{AnySymbolicTermsGnGz, PySymbolicTermsGnGz};
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::trig::TRIG_ROOT;
use crate::trig::TrigTree;
use num_complex::Complex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(crate) enum Source {
    Gc(Vec<OperatorStringWithCoeff>),
    GnGz(Vec<TermGnGz>, bool),
}

/// Copy numeric source terms while preserving their basis representation.
pub(crate) fn source(terms: &Bound<'_, PyAny>) -> PyResult<Source> {
    if let Ok(t) = terms.extract::<PyRef<'_, PyNumericTermsGc>>() {
        let raw = match &t.0 {
            AnyNumericTermsGc::C64W1(t) => conversion::sources_gc(t),
            AnyNumericTermsGc::C64W2(t) => conversion::sources_gc(t),
            AnyNumericTermsGc::C64W3(t) => conversion::sources_gc(t),
            AnyNumericTermsGc::C64W4(t) => conversion::sources_gc(t),
            AnyNumericTermsGc::F64W1(t) => conversion::sources_gc(t),
            AnyNumericTermsGc::F64W2(t) => conversion::sources_gc(t),
            AnyNumericTermsGc::F64W3(t) => conversion::sources_gc(t),
            AnyNumericTermsGc::F64W4(t) => conversion::sources_gc(t),
            AnyNumericTermsGc::F32W1(t) => conversion::sources_gc(t),
            AnyNumericTermsGc::F32W2(t) => conversion::sources_gc(t),
            AnyNumericTermsGc::F32W3(t) => conversion::sources_gc(t),
            AnyNumericTermsGc::F32W4(t) => conversion::sources_gc(t),
        };
        return Ok(Source::Gc(raw));
    }
    if let Ok(t) = terms.extract::<PyRef<'_, PyNumericTermsGn>>() {
        let raw = match &t.0 {
            AnyNumericTermsGn::C64W1(t) => conversion::sources_gn(t),
            AnyNumericTermsGn::C64W2(t) => conversion::sources_gn(t),
            AnyNumericTermsGn::C64W3(t) => conversion::sources_gn(t),
            AnyNumericTermsGn::C64W4(t) => conversion::sources_gn(t),
            AnyNumericTermsGn::F64W1(t) => conversion::sources_gn(t),
            AnyNumericTermsGn::F64W2(t) => conversion::sources_gn(t),
            AnyNumericTermsGn::F64W3(t) => conversion::sources_gn(t),
            AnyNumericTermsGn::F64W4(t) => conversion::sources_gn(t),
        };
        return Ok(Source::GnGz(raw, false));
    }
    if let Ok(t) = terms.extract::<PyRef<'_, PyNumericTermsGz>>() {
        let raw = match &t.0 {
            AnyNumericTermsGz::C64W1(t) => conversion::sources_gz(t),
            AnyNumericTermsGz::C64W2(t) => conversion::sources_gz(t),
            AnyNumericTermsGz::C64W3(t) => conversion::sources_gz(t),
            AnyNumericTermsGz::C64W4(t) => conversion::sources_gz(t),
            AnyNumericTermsGz::F64W1(t) => conversion::sources_gz(t),
            AnyNumericTermsGz::F64W2(t) => conversion::sources_gz(t),
            AnyNumericTermsGz::F64W3(t) => conversion::sources_gz(t),
            AnyNumericTermsGz::F64W4(t) => conversion::sources_gz(t),
        };
        return Ok(Source::GnGz(raw, true));
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "expected numeric terms",
    ))
}

/// Convert GN/GZ source terms directly, without expanding through a GC representation.
pub(crate) fn target_gn_gz(
    py: Python<'_>,
    terms: &[TermGnGz],
    parity: bool,
    target: Basis,
    n: usize,
    dtype: &str,
) -> PyResult<Py<PyAny>> {
    let word_count =
        crate::basis::bit_string_word_count(n).expect("validated number of spin orbitals");
    if target == Basis::GN {
        let terms = match (dtype, word_count) {
            ("c64", 1) => AnyNumericTermsGn::C64W1(conversion::build_gn(terms, n, parity)),
            ("c64", 2) => AnyNumericTermsGn::C64W2(conversion::build_gn(terms, n, parity)),
            ("c64", 3) => AnyNumericTermsGn::C64W3(conversion::build_gn(terms, n, parity)),
            ("c64", 4) => AnyNumericTermsGn::C64W4(conversion::build_gn(terms, n, parity)),
            ("f64", 1) => AnyNumericTermsGn::F64W1(conversion::build_gn(terms, n, parity)),
            ("f64", 2) => AnyNumericTermsGn::F64W2(conversion::build_gn(terms, n, parity)),
            ("f64", 3) => AnyNumericTermsGn::F64W3(conversion::build_gn(terms, n, parity)),
            ("f64", 4) => AnyNumericTermsGn::F64W4(conversion::build_gn(terms, n, parity)),
            _ => unreachable!("validated target coefficient type and word count"),
        };
        return Ok(Py::new(py, PyNumericTermsGn(terms))?.into_any());
    }
    let terms = match (dtype, word_count) {
        ("c64", 1) => AnyNumericTermsGz::C64W1(conversion::build_gz(terms, n, parity)),
        ("c64", 2) => AnyNumericTermsGz::C64W2(conversion::build_gz(terms, n, parity)),
        ("c64", 3) => AnyNumericTermsGz::C64W3(conversion::build_gz(terms, n, parity)),
        ("c64", 4) => AnyNumericTermsGz::C64W4(conversion::build_gz(terms, n, parity)),
        ("f64", 1) => AnyNumericTermsGz::F64W1(conversion::build_gz(terms, n, parity)),
        ("f64", 2) => AnyNumericTermsGz::F64W2(conversion::build_gz(terms, n, parity)),
        ("f64", 3) => AnyNumericTermsGz::F64W3(conversion::build_gz(terms, n, parity)),
        ("f64", 4) => AnyNumericTermsGz::F64W4(conversion::build_gz(terms, n, parity)),
        _ => unreachable!("validated target coefficient type and word count"),
    };
    Ok(Py::new(py, PyNumericTermsGz(terms))?.into_any())
}

/// Convert numeric terms into independent terms in the target basis.
///
/// Args:
///     terms (object): Terms in the basis required by this operation.
///     target (Basis): Basis of the returned independent terms.
///     n_spin_orbitals (int): Number of spin orbitals. Indices are zero-based and less than this
///         count.
///     coeff_dtype (str): Coefficient type: "c64", "f64", or GC-only "f32".
///
/// Returns:
///     object: Independent numeric terms in the requested target basis.
///
/// Raises:
///     ValueError: The shapes, spin orbital indices, coefficient type, or target basis are unsupported.
#[pyfunction]
pub(crate) fn convert_numeric(
    py: Python<'_>,
    terms: &Bound<'_, PyAny>,
    target: Basis,
    n_spin_orbitals: usize,
    coeff_dtype: &str,
) -> PyResult<Py<PyAny>> {
    conversion::validate_target(target, n_spin_orbitals, coeff_dtype)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let source = source(terms)?;
    let gc = matches!(target, Basis::Ternary | Basis::Quinary);
    let raw = match source {
        Source::Gc(raw) => raw,
        Source::GnGz(terms, parity) => {
            // Convert GN/GZ directly to avoid an intermediate expansion into G and C strings.
            if !gc {
                return target_gn_gz(py, &terms, parity, target, n_spin_orbitals, coeff_dtype);
            }
            conversion::gn_gz_to_gc(terms, parity)
        }
    };
    let raw = conversion::prepare_gc(raw, target != Basis::Ternary);
    match target {
        Basis::Ternary | Basis::Quinary => {
            let terms = match (
                coeff_dtype,
                crate::basis::bit_string_word_count(n_spin_orbitals)
                    .expect("validated spin-orbital count"),
            ) {
                ("c64", 1) => AnyNumericTermsGc::C64W1(conversion::build_gc(raw, target)),
                ("c64", 2) => AnyNumericTermsGc::C64W2(conversion::build_gc(raw, target)),
                ("c64", 3) => AnyNumericTermsGc::C64W3(conversion::build_gc(raw, target)),
                ("c64", 4) => AnyNumericTermsGc::C64W4(conversion::build_gc(raw, target)),
                ("f64", 1) => AnyNumericTermsGc::F64W1(conversion::build_gc(raw, target)),
                ("f64", 2) => AnyNumericTermsGc::F64W2(conversion::build_gc(raw, target)),
                ("f64", 3) => AnyNumericTermsGc::F64W3(conversion::build_gc(raw, target)),
                ("f64", 4) => AnyNumericTermsGc::F64W4(conversion::build_gc(raw, target)),
                ("f32", 1) => AnyNumericTermsGc::F32W1(conversion::build_gc(raw, target)),
                ("f32", 2) => AnyNumericTermsGc::F32W2(conversion::build_gc(raw, target)),
                ("f32", 3) => AnyNumericTermsGc::F32W3(conversion::build_gc(raw, target)),
                ("f32", 4) => AnyNumericTermsGc::F32W4(conversion::build_gc(raw, target)),
                _ => unreachable!("validated coefficient type"),
            };
            Ok(Py::new(py, PyNumericTermsGc(terms))?.into_any())
        }
        Basis::GN => Ok(Py::new(
            py,
            PyNumericTermsGn(build_any_numeric_terms_gn(
                raw,
                n_spin_orbitals,
                coeff_dtype,
            )?),
        )?
        .into_any()),
        Basis::GZ => Ok(Py::new(
            py,
            PyNumericTermsGz(build_any_numeric_terms_gz(
                raw,
                n_spin_orbitals,
                coeff_dtype,
            )?),
        )?
        .into_any()),
    }
}

/// Convert symbolic GC terms into independent terms in the target GC basis.
///
/// Args:
///     terms (SymbolicTermsGc): Terms in the basis required by this operation.
///     target (Basis): Basis of the returned independent terms.
///
/// Returns:
///     SymbolicTermsGc: Independent terms containing the result.
///
/// Raises:
///     ValueError: The shapes, spin orbital indices, coefficient type, or target basis are unsupported.
#[pyfunction]
pub(crate) fn convert_symbolic_gc(
    terms: &PySymbolicTermsGc,
    target: Basis,
) -> PyResult<PySymbolicTermsGc> {
    match target {
        Basis::Quinary => Ok(crate::python::propagation_symbolic::reduce_symbolic_gc(
            terms,
        )),
        Basis::Ternary => {
            /// Copy the terms with their operator-string table set to the target basis.
            fn with_basis<C: Coeff, const W: usize>(
                terms: &crate::basis::gc_term_tables::SymbolicTermsGc<C, W>,
                target: Basis,
            ) -> crate::basis::gc_term_tables::SymbolicTermsGc<C, W> {
                terms.to_basis(target)
            }
            Ok(PySymbolicTermsGc(match &terms.0 {
                crate::python::types_gc::AnySymbolicTermsGc::C64W1(t) => {
                    crate::python::types_gc::AnySymbolicTermsGc::C64W1(with_basis(t, target))
                }
                crate::python::types_gc::AnySymbolicTermsGc::C64W2(t) => {
                    crate::python::types_gc::AnySymbolicTermsGc::C64W2(with_basis(t, target))
                }
                crate::python::types_gc::AnySymbolicTermsGc::C64W3(t) => {
                    crate::python::types_gc::AnySymbolicTermsGc::C64W3(with_basis(t, target))
                }
                crate::python::types_gc::AnySymbolicTermsGc::C64W4(t) => {
                    crate::python::types_gc::AnySymbolicTermsGc::C64W4(with_basis(t, target))
                }
                crate::python::types_gc::AnySymbolicTermsGc::F64W1(t) => {
                    crate::python::types_gc::AnySymbolicTermsGc::F64W1(with_basis(t, target))
                }
                crate::python::types_gc::AnySymbolicTermsGc::F64W2(t) => {
                    crate::python::types_gc::AnySymbolicTermsGc::F64W2(with_basis(t, target))
                }
                crate::python::types_gc::AnySymbolicTermsGc::F64W3(t) => {
                    crate::python::types_gc::AnySymbolicTermsGc::F64W3(with_basis(t, target))
                }
                crate::python::types_gc::AnySymbolicTermsGc::F64W4(t) => {
                    crate::python::types_gc::AnySymbolicTermsGc::F64W4(with_basis(t, target))
                }
                crate::python::types_gc::AnySymbolicTermsGc::F32W1(t) => {
                    crate::python::types_gc::AnySymbolicTermsGc::F32W1(with_basis(t, target))
                }
                crate::python::types_gc::AnySymbolicTermsGc::F32W2(t) => {
                    crate::python::types_gc::AnySymbolicTermsGc::F32W2(with_basis(t, target))
                }
                crate::python::types_gc::AnySymbolicTermsGc::F32W3(t) => {
                    crate::python::types_gc::AnySymbolicTermsGc::F32W3(with_basis(t, target))
                }
                crate::python::types_gc::AnySymbolicTermsGc::F32W4(t) => {
                    crate::python::types_gc::AnySymbolicTermsGc::F32W4(with_basis(t, target))
                }
            }))
        }
        _ => Err(pyo3::exceptions::PyValueError::new_err(
            "symbolic terms support only Ternary and Quinary",
        )),
    }
}

/// Export every stored G/Z operator and its coefficient as plain Python data.
///
/// Args:
///     terms (NumericTermsGz): G/Z terms, left unchanged.
///
/// Returns:
///     list[tuple[list[int], list[int], list[int], int, float, float]]: One tuple per operator
///         with the G lower indices, G upper indices, Z indices, G sign, and the real and
///         imaginary coefficient parts. Indices are zero-based spin-orbital indices.
#[pyfunction]
pub fn export_ops_gz(
    terms: &PyNumericTermsGz,
) -> Vec<(Vec<i64>, Vec<i64>, Vec<i64>, i8, f64, f64)> {
    /// Append each operator of one coefficient type and bit-string word count as plain data.
    fn export<C: Coeff, const W: usize>(
        terms: &crate::basis::gz::numeric::NumericTermsGz<C, W>,
        out: &mut Vec<(Vec<i64>, Vec<i64>, Vec<i64>, i8, f64, f64)>,
    ) {
        for hash_partition in &terms.hash_partitions {
            for (op, coeff) in hash_partition.iter() {
                let g_lower: Vec<i64> = op.g_lower.to_indices();
                let g_upper: Vec<i64> = op.g_upper.to_indices();
                let z: Vec<i64> = op.z.0.to_indices();
                let c = coeff.to_complex();
                out.push((g_lower, g_upper, z, op.g_sign, c.re, c.im));
            }
        }
    }
    // The coefficient type and spin-orbital bit-string word count differ between arms, so Rust selects each separately.
    let mut out = Vec::new();
    match &terms.0 {
        AnyNumericTermsGz::C64W1(t) => export(t, &mut out),
        AnyNumericTermsGz::C64W2(t) => export(t, &mut out),
        AnyNumericTermsGz::C64W3(t) => export(t, &mut out),
        AnyNumericTermsGz::C64W4(t) => export(t, &mut out),
        AnyNumericTermsGz::F64W1(t) => export(t, &mut out),
        AnyNumericTermsGz::F64W2(t) => export(t, &mut out),
        AnyNumericTermsGz::F64W3(t) => export(t, &mut out),
        AnyNumericTermsGz::F64W4(t) => export(t, &mut out),
    };
    out
}

/// Canonicalize disjoint operator strings before expanding their basis.
pub(crate) fn raw_operators(
    ops: Vec<Vec<PyOperator>>,
    coeffs: Option<Vec<Complex<f64>>>,
    n_spin_orbitals: usize,
) -> PyResult<Vec<OperatorStringWithCoeff>> {
    if coeffs.as_ref().is_some_and(|cs| cs.len() != ops.len()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "coeffs and ops_list must have equal lengths",
        ));
    }
    let mut result = Vec::new();
    for (i, ops) in ops.into_iter().enumerate() {
        // Check target size before narrowing explicit indices to a basis bit-string word count.
        if ops
            .iter()
            .flat_map(|op| op.lower.iter().chain(&op.upper))
            .any(|&index| index < 0 || index as usize >= n_spin_orbitals)
        {
            return Err(PyValueError::new_err(
                "operator index exceeds the number of spin orbitals",
            ));
        }
        let operators: Vec<_> = ops
            .iter()
            .map(PyOperator::to_inner)
            .collect::<PyResult<_>>()?;
        crate::python::construction::check_disjoint_indices(i, &operators)?;
        let coefficient = coeffs.as_ref().map_or(Complex::new(1.0, 0.0), |cs| cs[i]);
        result.push(OperatorStringWithCoeff {
            coeff: coefficient,
            ops: operators,
        });
    }
    // Reduce only the G/C part, preserving explicit N/Z strings for target-specific construction.
    let mut prepared = Vec::new();
    for term in result {
        let (gc, nz): (Vec<_>, Vec<_>) = term.ops.into_iter().partition(|op| {
            matches!(
                op,
                crate::operator::Operator::G(_) | crate::operator::Operator::C(_)
            )
        });
        for mut reduced in conversion::prepare_gc(
            vec![OperatorStringWithCoeff {
                coeff: term.coeff,
                ops: gc,
            }],
            true,
        ) {
            reduced.ops.extend(nz.iter().cloned());
            prepared.push(reduced);
        }
    }
    Ok(prepared)
}

/// Conversion input before selecting a concrete symbolic basis.
pub(super) type SymbolicInputGnGz<C = num_complex::Complex<f64>> =
    crate::symbolic_expressions::SymbolicTerms<GnGzString, C>;

/// Copy numeric GC terms into constant symbolic expressions.
///
/// Args:
///     terms (NumericTermsGc): Terms in the basis required by this operation.
///
/// Returns:
///     SymbolicTermsGc: Independent terms containing the result.
#[pyfunction]
pub fn symbolic_from_numeric_gc(terms: &PyNumericTermsGc) -> PySymbolicTermsGc {
    PySymbolicTermsGc(match &terms.0 {
        AnyNumericTermsGc::C64W1(t) => AnySymbolicTermsGc::C64W1(t.clone().into()),
        AnyNumericTermsGc::C64W2(t) => AnySymbolicTermsGc::C64W2(t.clone().into()),
        AnyNumericTermsGc::C64W3(t) => AnySymbolicTermsGc::C64W3(t.clone().into()),
        AnyNumericTermsGc::C64W4(t) => AnySymbolicTermsGc::C64W4(t.clone().into()),
        AnyNumericTermsGc::F64W1(t) => AnySymbolicTermsGc::F64W1(t.clone().into()),
        AnyNumericTermsGc::F64W2(t) => AnySymbolicTermsGc::F64W2(t.clone().into()),
        AnyNumericTermsGc::F64W3(t) => AnySymbolicTermsGc::F64W3(t.clone().into()),
        AnyNumericTermsGc::F64W4(t) => AnySymbolicTermsGc::F64W4(t.clone().into()),
        AnyNumericTermsGc::F32W1(t) => AnySymbolicTermsGc::F32W1(t.clone().into()),
        AnyNumericTermsGc::F32W2(t) => AnySymbolicTermsGc::F32W2(t.clone().into()),
        AnyNumericTermsGc::F32W3(t) => AnySymbolicTermsGc::F32W3(t.clone().into()),
        AnyNumericTermsGc::F32W4(t) => AnySymbolicTermsGc::F32W4(t.clone().into()),
    })
}

/// Evaluate symbolic trig_functions to create independent numeric GC terms.
///
/// Args:
///     terms (SymbolicTermsGc): Terms in the basis required by this operation.
///     parameters (list[float]): Angles in radians, in parameter-index order.
///
/// Returns:
///     NumericTermsGc: Independent terms containing the result.
///
/// Raises:
///     ValueError: An angle parameter needed by the terms is missing.
#[pyfunction]
pub(crate) fn numeric_from_symbolic_gc(
    terms: &PySymbolicTermsGc,
    parameters: Vec<f64>,
) -> PyResult<PyNumericTermsGc> {
    let result = match &terms.0 {
        AnySymbolicTermsGc::C64W1(t) => AnyNumericTermsGc::C64W1(
            crate::basis::gc_conversion::evaluate(t, &parameters)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        ),
        AnySymbolicTermsGc::C64W2(t) => AnyNumericTermsGc::C64W2(
            crate::basis::gc_conversion::evaluate(t, &parameters)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        ),
        AnySymbolicTermsGc::C64W3(t) => AnyNumericTermsGc::C64W3(
            crate::basis::gc_conversion::evaluate(t, &parameters)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        ),
        AnySymbolicTermsGc::C64W4(t) => AnyNumericTermsGc::C64W4(
            crate::basis::gc_conversion::evaluate(t, &parameters)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        ),
        AnySymbolicTermsGc::F64W1(t) => AnyNumericTermsGc::F64W1(
            crate::basis::gc_conversion::evaluate(t, &parameters)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        ),
        AnySymbolicTermsGc::F64W2(t) => AnyNumericTermsGc::F64W2(
            crate::basis::gc_conversion::evaluate(t, &parameters)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        ),
        AnySymbolicTermsGc::F64W3(t) => AnyNumericTermsGc::F64W3(
            crate::basis::gc_conversion::evaluate(t, &parameters)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        ),
        AnySymbolicTermsGc::F64W4(t) => AnyNumericTermsGc::F64W4(
            crate::basis::gc_conversion::evaluate(t, &parameters)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        ),
        AnySymbolicTermsGc::F32W1(t) => AnyNumericTermsGc::F32W1(
            crate::basis::gc_conversion::evaluate(t, &parameters)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        ),
        AnySymbolicTermsGc::F32W2(t) => AnyNumericTermsGc::F32W2(
            crate::basis::gc_conversion::evaluate(t, &parameters)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        ),
        AnySymbolicTermsGc::F32W3(t) => AnyNumericTermsGc::F32W3(
            crate::basis::gc_conversion::evaluate(t, &parameters)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        ),
        AnySymbolicTermsGc::F32W4(t) => AnyNumericTermsGc::F32W4(
            crate::basis::gc_conversion::evaluate(t, &parameters)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        ),
    };
    Ok(PyNumericTermsGc(result))
}

/// Copy a GN or GZ operator string into the representation-independent conversion representation.
pub(super) fn source_gn_gz(op: GnGzString, coeff: Complex<f64>) -> TermGnGz {
    match op {
        GnGzString::Gn(op) => conversion::term_gn(&op, coeff),
        GnGzString::Gz(op) => conversion::term_gz(&op, coeff),
    }
}

/// Copy a conversion term into a fixed-size number or parity operator.
fn op_gn_gz(term: &TermGnGz, parity: bool) -> GnGzString {
    let lower = SpinOrbitalBitString::from_indices(&term.lower);
    let upper = SpinOrbitalBitString::from_indices(&term.upper);
    let n_or_z_indices = SpinOrbitalBitString::from_indices(&term.n_or_z_indices);
    if parity {
        GnGzString::Gz(GzString {
            g_lower: lower,
            g_upper: upper,
            g_sign: term.sign,
            // Z_{n_or_z_indices}
            z: ZString(n_or_z_indices),
        })
    } else {
        GnGzString::Gn(GnString {
            g_lower: lower,
            g_upper: upper,
            g_sign: term.sign,
            // N^{n_or_z_indices}
            n: NString(n_or_z_indices),
        })
    }
}

/// Convert one linear combination to the target GN or GZ basis.
fn conversion_gn_gz(source: Source, target: Basis, n: usize) -> Vec<TermGnGz> {
    let parity = target == Basis::GZ;
    match source {
        Source::Gc(raw) => {
            let raw = conversion::prepare_gc(raw, true);
            if parity {
                conversion::sources_gz(&crate::basis::gz::from_operator::from_raw_terms_gz::<
                    Complex<f64>,
                    4,
                >(raw, n))
            } else {
                conversion::sources_gn(&crate::basis::gn::from_operator::from_raw_terms_gn::<
                    Complex<f64>,
                    4,
                >(raw, n))
            }
        }
        Source::GnGz(raw, source_parity) => {
            if parity {
                conversion::sources_gz(&conversion::build_gz::<Complex<f64>, 4>(
                    &raw,
                    n,
                    source_parity,
                ))
            } else {
                conversion::sources_gn(&conversion::build_gn::<Complex<f64>, 4>(
                    &raw,
                    n,
                    source_parity,
                ))
            }
        }
    }
}

/// Build constant symbolic number or parity terms from numeric terms.
///
/// Args:
///     terms (object): Native numeric terms.
///     basis (Basis): GN or GZ target representation.
///     n_spin_orbitals (int): Number of spin orbitals, at most 256.
///     coeff_dtype (str): Stored coefficient type, c64 or f64.
///
/// Returns:
///     SymbolicTermsGnGz: Independent constant expressions.
///
/// Raises:
///     ValueError: The target basis, word count, or coefficient type is invalid.
#[pyfunction]
pub(crate) fn symbolic_from_numeric_gn_gz(
    terms: &Bound<'_, PyAny>,
    basis: Basis,
    n_spin_orbitals: usize,
    coeff_dtype: &str,
) -> PyResult<PySymbolicTermsGnGz> {
    conversion::validate_target(basis, n_spin_orbitals, coeff_dtype)
        .map_err(PyValueError::new_err)?;
    if !matches!(basis, Basis::GN | Basis::GZ) {
        return Err(PyValueError::new_err("expected GN or GZ basis"));
    }
    let mut data = SymbolicInputGnGz::default();
    let parity = basis == Basis::GZ;
    for term in conversion_gn_gz(source(terms)?, basis, n_spin_orbitals) {
        data.add(op_gn_gz(&term, parity), TRIG_ROOT, term.coeff);
    }
    data.remove_zeros();
    Ok(PySymbolicTermsGnGz {
        data: AnySymbolicTermsGnGz::from_complex(data, coeff_dtype, parity, n_spin_orbitals),
        parity,
        n: n_spin_orbitals,
        dtype: coeff_dtype.to_string(),
    })
}

/// A symbolic linear combination with its trig-expression tree.
pub(super) struct SymbolicSource {
    trig: TrigTree,
    terms: Vec<(Source, Vec<(u32, Complex<f64>)>)>,
}

/// Copy GN or GZ operator strings and expression coefficients without evaluating angles.
pub(super) fn symbolic_source_gn_gz<Op: Copy + Eq + std::hash::Hash, C: Coeff>(
    terms: &crate::symbolic_expressions::SymbolicTerms<Op, C>,
    parity: bool,
    convert: fn(Op) -> GnGzString,
) -> SymbolicSource {
    SymbolicSource {
        trig: terms.trig.clone(),
        terms: terms
            .terms
            .iter()
            .map(|(&op, pairs)| {
                (
                    Source::GnGz(
                        vec![source_gn_gz(convert(op), Complex::new(1.0, 0.0))],
                        parity,
                    ),
                    pairs
                        .iter()
                        .map(|(&leaf, &c)| (leaf, c.to_complex()))
                        .collect(),
                )
            })
            .collect(),
    }
}

/// Copy GC operators and expression coefficients without evaluating their angles.
fn symbolic_source_gc<C: Coeff, const W: usize>(terms: &SymbolicTermsGc<C, W>) -> SymbolicSource {
    SymbolicSource {
        trig: terms.trig().clone(),
        terms: terms
            .iter()
            .map(|t| {
                let raw = OperatorStringWithCoeff {
                    ops: t
                        .operators
                        .iter()
                        .map(crate::basis::gc_operators::GcOperator::to_op)
                        .collect(),
                    coeff: Complex::new(1.0, 0.0),
                };
                (
                    Source::Gc(vec![raw]),
                    t.trig_leaves
                        .iter()
                        .copied()
                        .zip(t.coeffs.iter().map(|c| c.to_complex()))
                        .collect(),
                )
            })
            .collect(),
    }
}

/// Merge converted GC operators with their unchanged trig-expression leaves.
fn symbolic_target_gc<C: Coeff, const W: usize>(
    source: SymbolicSource,
    target: Basis,
) -> SymbolicTermsGc<C, W> {
    let mut out = SymbolicTermsGc::with_basis(target);
    out.set_trig(source.trig);
    for (source, pairs) in source.terms {
        let raw = match source {
            Source::Gc(raw) => raw,
            Source::GnGz(raw, parity) => conversion::gn_gz_to_gc(raw, parity),
        };
        for term in conversion::prepare_gc(raw, target == Basis::Quinary) {
            for &(leaf, coefficient) in &pairs {
                out.add(
                    term.ops.clone(),
                    leaf,
                    C::from_complex(coefficient * term.coeff),
                );
            }
        }
    }
    out.remove_zeros();
    out
}

/// Convert symbolic terms between all four bases without evaluating trig expressions.
///
/// Args:
///     terms (object): Native symbolic terms.
///     target (Basis): Requested representation.
///     n_spin_orbitals (int): Number of spin orbitals.
///     coeff_dtype (str): Stored coefficient type.
///
/// Returns:
///     object: Independent symbolic terms with unchanged trig expressions.
///
/// Raises:
///     ValueError: The target word count or coefficient type is invalid.
#[pyfunction]
pub(crate) fn convert_symbolic_all(
    py: Python<'_>,
    terms: &Bound<'_, PyAny>,
    target: Basis,
    n_spin_orbitals: usize,
    coeff_dtype: &str,
) -> PyResult<Py<PyAny>> {
    conversion::validate_target(target, n_spin_orbitals, coeff_dtype)
        .map_err(PyValueError::new_err)?;
    let source = if let Ok(terms) = terms.extract::<PyRef<'_, PySymbolicTermsGnGz>>() {
        terms.data.source(terms.parity)
    } else {
        let terms = terms.extract::<PyRef<'_, PySymbolicTermsGc>>()?;
        match &terms.0 {
            AnySymbolicTermsGc::C64W1(t) => symbolic_source_gc(t),
            AnySymbolicTermsGc::C64W2(t) => symbolic_source_gc(t),
            AnySymbolicTermsGc::C64W3(t) => symbolic_source_gc(t),
            AnySymbolicTermsGc::C64W4(t) => symbolic_source_gc(t),
            AnySymbolicTermsGc::F64W1(t) => symbolic_source_gc(t),
            AnySymbolicTermsGc::F64W2(t) => symbolic_source_gc(t),
            AnySymbolicTermsGc::F64W3(t) => symbolic_source_gc(t),
            AnySymbolicTermsGc::F64W4(t) => symbolic_source_gc(t),
            AnySymbolicTermsGc::F32W1(t) => symbolic_source_gc(t),
            AnySymbolicTermsGc::F32W2(t) => symbolic_source_gc(t),
            AnySymbolicTermsGc::F32W3(t) => symbolic_source_gc(t),
            AnySymbolicTermsGc::F32W4(t) => symbolic_source_gc(t),
        }
    };
    if matches!(target, Basis::Ternary | Basis::Quinary) {
        let terms = match (
            coeff_dtype,
            crate::basis::bit_string_word_count(n_spin_orbitals)
                .expect("validated spin-orbital count"),
        ) {
            ("c64", 1) => AnySymbolicTermsGc::C64W1(symbolic_target_gc(source, target)),
            ("c64", 2) => AnySymbolicTermsGc::C64W2(symbolic_target_gc(source, target)),
            ("c64", 3) => AnySymbolicTermsGc::C64W3(symbolic_target_gc(source, target)),
            ("c64", 4) => AnySymbolicTermsGc::C64W4(symbolic_target_gc(source, target)),
            ("f64", 1) => AnySymbolicTermsGc::F64W1(symbolic_target_gc(source, target)),
            ("f64", 2) => AnySymbolicTermsGc::F64W2(symbolic_target_gc(source, target)),
            ("f64", 3) => AnySymbolicTermsGc::F64W3(symbolic_target_gc(source, target)),
            ("f64", 4) => AnySymbolicTermsGc::F64W4(symbolic_target_gc(source, target)),
            ("f32", 1) => AnySymbolicTermsGc::F32W1(symbolic_target_gc(source, target)),
            ("f32", 2) => AnySymbolicTermsGc::F32W2(symbolic_target_gc(source, target)),
            ("f32", 3) => AnySymbolicTermsGc::F32W3(symbolic_target_gc(source, target)),
            ("f32", 4) => AnySymbolicTermsGc::F32W4(symbolic_target_gc(source, target)),
            _ => unreachable!("validated coefficient type"),
        };
        return Ok(Py::new(py, PySymbolicTermsGc(terms))?.into_any());
    }
    let mut data = SymbolicInputGnGz {
        terms: Default::default(),
        trig: source.trig,
    };
    let parity = target == Basis::GZ;
    for (source, pairs) in source.terms {
        for term in conversion_gn_gz(source, target, n_spin_orbitals) {
            for &(leaf, coeff) in &pairs {
                data.add(op_gn_gz(&term, parity), leaf, coeff * term.coeff);
            }
        }
    }
    data.remove_zeros();
    Ok(Py::new(
        py,
        PySymbolicTermsGnGz {
            data: AnySymbolicTermsGnGz::from_complex(data, coeff_dtype, parity, n_spin_orbitals),
            parity,
            n: n_spin_orbitals,
            dtype: coeff_dtype.to_string(),
        },
    )?
    .into_any())
}
