#![allow(non_snake_case)]
//! Python bindings for symbolic terms and propagation.

use crate::python::types::{PyCiSpace, PyOperator};
use crate::python::types_gc::{AnySymbolicTermsGc, PySymbolicTermsGc};

use crate::basis::Basis;
use crate::basis::gc_term_tables::SymbolicTermsGc;
use crate::coefficient::Coeff;
use crate::python::types_gc::PyTruncationModeGc;
use crate::truncation::CoefficientTruncationMode;
use crate::truncation::DoomMode;
use pyo3::prelude::*;

/// Keep symbolic terms containing only C operators consistent with the optional occupied spin orbitals.
fn filter_c_only_symbolic_inner<C: crate::coefficient::Coeff, const W: usize>(
    src: &crate::basis::gc_term_tables::SymbolicTermsGc<C, W>,
    occupied_orbitals: Option<&[u16]>,
) -> crate::basis::gc_term_tables::SymbolicTermsGc<C, W> {
    let mut out = SymbolicTermsGc::with_basis(src.basis());
    out.set_trig(src.trig().clone());
    for term in src.iter() {
        let ops: Vec<_> = term
            .operators
            .iter()
            .map(crate::basis::gc_operators::GcOperator::to_op)
            .collect();
        if !ops.iter().all(|op| !op.is_g()) {
            continue;
        }
        if occupied_orbitals.is_some_and(|occupied| {
            !ops.iter().all(|op| {
                crate::python::types_gc::c_operator_matches_occupation(
                    op.lower().iter().map(|&idx| idx as usize),
                    op.upper().iter().map(|&idx| idx as usize),
                    occupied,
                )
            })
        }) {
            continue;
        }
        for (&leaf, &coefficient) in term.trig_leaves.iter().zip(term.coeffs) {
            out.add(ops.clone(), leaf, coefficient);
        }
    }
    out
}

/// Copy symbolic terms containing only C operators, optionally truncating terms with zero reference expectation.
///
/// Args:
///     terms (SymbolicTermsGc): Terms in the basis required by this operation.
///     occupied_orbitals (list[int] or None): Zero-based occupied spin-orbital indices of the
///         reference determinant.
///         If None, skip the reference-expectation check. Defaults to None.
///
/// Returns:
///     SymbolicTermsGc: Independent terms containing the result.
#[pyfunction]
#[pyo3(signature = (terms, occupied_orbitals = None))]
pub fn filter_c_only_symbolic_gc(
    terms: &PySymbolicTermsGc,
    occupied_orbitals: Option<Vec<u16>>,
) -> PySymbolicTermsGc {
    PySymbolicTermsGc(match &terms.0 {
        AnySymbolicTermsGc::C64W1(t) => AnySymbolicTermsGc::C64W1(filter_c_only_symbolic_inner(
            t,
            occupied_orbitals.as_deref(),
        )),
        AnySymbolicTermsGc::C64W2(t) => AnySymbolicTermsGc::C64W2(filter_c_only_symbolic_inner(
            t,
            occupied_orbitals.as_deref(),
        )),
        AnySymbolicTermsGc::C64W3(t) => AnySymbolicTermsGc::C64W3(filter_c_only_symbolic_inner(
            t,
            occupied_orbitals.as_deref(),
        )),
        AnySymbolicTermsGc::C64W4(t) => AnySymbolicTermsGc::C64W4(filter_c_only_symbolic_inner(
            t,
            occupied_orbitals.as_deref(),
        )),
        AnySymbolicTermsGc::F64W1(t) => AnySymbolicTermsGc::F64W1(filter_c_only_symbolic_inner(
            t,
            occupied_orbitals.as_deref(),
        )),
        AnySymbolicTermsGc::F64W2(t) => AnySymbolicTermsGc::F64W2(filter_c_only_symbolic_inner(
            t,
            occupied_orbitals.as_deref(),
        )),
        AnySymbolicTermsGc::F64W3(t) => AnySymbolicTermsGc::F64W3(filter_c_only_symbolic_inner(
            t,
            occupied_orbitals.as_deref(),
        )),
        AnySymbolicTermsGc::F64W4(t) => AnySymbolicTermsGc::F64W4(filter_c_only_symbolic_inner(
            t,
            occupied_orbitals.as_deref(),
        )),
        AnySymbolicTermsGc::F32W1(t) => AnySymbolicTermsGc::F32W1(filter_c_only_symbolic_inner(
            t,
            occupied_orbitals.as_deref(),
        )),
        AnySymbolicTermsGc::F32W2(t) => AnySymbolicTermsGc::F32W2(filter_c_only_symbolic_inner(
            t,
            occupied_orbitals.as_deref(),
        )),
        AnySymbolicTermsGc::F32W3(t) => AnySymbolicTermsGc::F32W3(filter_c_only_symbolic_inner(
            t,
            occupied_orbitals.as_deref(),
        )),
        AnySymbolicTermsGc::F32W4(t) => AnySymbolicTermsGc::F32W4(filter_c_only_symbolic_inner(
            t,
            occupied_orbitals.as_deref(),
        )),
    })
}

/// Propagate symbolic GC terms in place using the supplied parameter index.
///
/// Args:
///     terms (SymbolicTermsGc): Terms in the basis required by this operation.
///     exc (Operator): Nonempty G operator with creation indices in lower and annihilation indices in upper.
///         Both index lists must have the same length, contain unique indices, and be disjoint.
///         Indices must lie within the terms' number of spin orbitals. The relative sign may be +1 or -1.
///     param_idx (int): Zero-based angle parameter index, at most 16383.
///     coeff_truncation (CoefficientTruncationMode): Truncate each new expression contribution
///         using its numeric prefactor and the output operator weights, without evaluating angles.
///     basis (Basis): GC representation, Ternary or Quinary.
///     doom_mode (DoomMode): Rule for removing terms that cannot contribute on the reference state.
///     future_generators (list[Operator] or None): Remaining G operators with sign=-1 in propagation order.
///         If None, omit future-generator data. Required when dooming is enabled. Defaults to None.
///     occupied_orbitals (list[int] or None): Zero-based occupied spin-orbital indices of the
///         reference determinant.
///         If None, omit reference occupations. Required when dooming is enabled. Defaults to None.
///     ci_space (object or None): CI determinant space for exact reachability checks, matching this
///         basis.
///         If None, omit CI data. Required for CI dooming modes. Defaults to None.
///     truncation (TruncationModeGc or None): Weight truncation on new propagation branches.
///         If None, use NoTruncation. Defaults to None.
///
///     imaginary_time (bool): Apply imaginary-time propagation. Defaults to False.
///
/// Raises:
///     ValueError: The truncation settings, reference data, or generator sequence are inconsistent.
#[pyfunction]
#[pyo3(signature=(terms, exc, param_idx, coeff_truncation, basis, doom_mode, future_generators=None, occupied_orbitals=None, ci_space=None, truncation=None, *, imaginary_time=false))]
pub(crate) fn propagate_symbolic_gc(
    mut terms: PyRefMut<'_, PySymbolicTermsGc>,
    exc: &PyOperator,
    param_idx: u16,
    coeff_truncation: CoefficientTruncationMode,
    basis: Basis,
    doom_mode: DoomMode,
    future_generators: Option<Vec<PyOperator>>,
    occupied_orbitals: Option<Vec<u16>>,
    ci_space: Option<Bound<'_, PyCiSpace>>,
    truncation: Option<PyTruncationModeGc>,
    imaginary_time: bool,
) -> PyResult<()> {
    let evolution_mode = crate::python::modes::evolution_mode(imaginary_time, doom_mode, None)?;
    use crate::trig::MAX_PARAMETER_INDEX;
    if !matches!(basis, Basis::Ternary | Basis::Quinary) || doom_mode == DoomMode::CIDoomingCoeff {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "unsupported symbolic basis or dooming mode",
        ));
    }
    let coeff_truncation = crate::python::modes::validate_coeff_truncation(coeff_truncation)?;
    if param_idx > MAX_PARAMETER_INDEX {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "parameter index must be between zero and 16383",
        ));
    }
    let context = ci_space.as_ref().map(|space| space.borrow());
    /// Propagate the terms with the supplied excitation, parameter index, and truncation settings.
    fn run<C: Coeff, const W: usize>(
        t: &mut crate::basis::gc_term_tables::SymbolicTermsGc<C, W>,
        exc: &PyOperator,
        idx: u16,
        coeff_truncation: CoefficientTruncationMode,
        basis: Basis,
        doom: DoomMode,
        future: Option<&[PyOperator]>,
        occupied: Option<&[u16]>,
        context: Option<&crate::python::types::AnyCiSpace>,
        truncation: crate::basis::gc_truncation::TruncationModeGc,
        evolution_mode: crate::trig::EvolutionMode,
    ) -> PyResult<()> {
        // Encode the excitation and future generators at the selected word count.
        let exc = crate::python::ci::encode_excitation::<W>(exc, 64 * W)?;
        let future = future
            .map(|generators| crate::python::ci::encode_generators::<W>(generators, 64 * W))
            .transpose()?;
        if doom != DoomMode::Off && (future.is_none() || occupied.is_none()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "dooming requires future_generators and occupied_orbitals",
            ));
        }
        let occupied: Option<Vec<i64>> =
            occupied.map(|indices| indices.iter().map(|&index| index as i64).collect());
        crate::python::ci::validate_word_count(context, W, doom)?;
        let ci = crate::python::ci::validate_context::<W>(
            context.and_then(|space| space.get::<W>()),
            &exc,
            None,
            doom,
            future.as_deref(),
            occupied.as_deref(),
        )?;
        let future = future.as_deref();

        // Select the basis before propagating its concrete symbolic terms.
        assert_eq!(t.basis(), basis);
        match t {
            SymbolicTermsGc::Ternary(typed) => {
                crate::basis::ternary::symbolic::propagate_terms_through_exc(
                    typed,
                    exc,
                    idx,
                    coeff_truncation,
                    future,
                    occupied.as_deref(),
                    ci,
                    doom,
                    truncation,
                    evolution_mode,
                )
            }
            SymbolicTermsGc::Quinary(typed) => {
                crate::basis::quinary::symbolic::propagate_terms_through_exc(
                    typed,
                    exc,
                    idx,
                    coeff_truncation,
                    future,
                    occupied.as_deref(),
                    ci,
                    doom,
                    truncation,
                    evolution_mode,
                )
            }
        }
        .expect("validated symbolic GC propagation");
        Ok(())
    }
    match &mut terms.0 {
        AnySymbolicTermsGc::C64W1(t) => run(
            t,
            exc,
            param_idx,
            coeff_truncation,
            basis,
            doom_mode,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            truncation.map_or(
                crate::basis::gc_truncation::TruncationModeGc::NoTruncation,
                PyTruncationModeGc::to_inner,
            ),
            evolution_mode,
        ),
        AnySymbolicTermsGc::C64W2(t) => run(
            t,
            exc,
            param_idx,
            coeff_truncation,
            basis,
            doom_mode,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            truncation.map_or(
                crate::basis::gc_truncation::TruncationModeGc::NoTruncation,
                PyTruncationModeGc::to_inner,
            ),
            evolution_mode,
        ),
        AnySymbolicTermsGc::C64W3(t) => run(
            t,
            exc,
            param_idx,
            coeff_truncation,
            basis,
            doom_mode,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            truncation.map_or(
                crate::basis::gc_truncation::TruncationModeGc::NoTruncation,
                PyTruncationModeGc::to_inner,
            ),
            evolution_mode,
        ),
        AnySymbolicTermsGc::C64W4(t) => run(
            t,
            exc,
            param_idx,
            coeff_truncation,
            basis,
            doom_mode,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            truncation.map_or(
                crate::basis::gc_truncation::TruncationModeGc::NoTruncation,
                PyTruncationModeGc::to_inner,
            ),
            evolution_mode,
        ),
        AnySymbolicTermsGc::F64W1(t) => run(
            t,
            exc,
            param_idx,
            coeff_truncation,
            basis,
            doom_mode,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            truncation.map_or(
                crate::basis::gc_truncation::TruncationModeGc::NoTruncation,
                PyTruncationModeGc::to_inner,
            ),
            evolution_mode,
        ),
        AnySymbolicTermsGc::F64W2(t) => run(
            t,
            exc,
            param_idx,
            coeff_truncation,
            basis,
            doom_mode,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            truncation.map_or(
                crate::basis::gc_truncation::TruncationModeGc::NoTruncation,
                PyTruncationModeGc::to_inner,
            ),
            evolution_mode,
        ),
        AnySymbolicTermsGc::F64W3(t) => run(
            t,
            exc,
            param_idx,
            coeff_truncation,
            basis,
            doom_mode,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            truncation.map_or(
                crate::basis::gc_truncation::TruncationModeGc::NoTruncation,
                PyTruncationModeGc::to_inner,
            ),
            evolution_mode,
        ),
        AnySymbolicTermsGc::F64W4(t) => run(
            t,
            exc,
            param_idx,
            coeff_truncation,
            basis,
            doom_mode,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            truncation.map_or(
                crate::basis::gc_truncation::TruncationModeGc::NoTruncation,
                PyTruncationModeGc::to_inner,
            ),
            evolution_mode,
        ),
        AnySymbolicTermsGc::F32W1(t) => run(
            t,
            exc,
            param_idx,
            coeff_truncation,
            basis,
            doom_mode,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            truncation.map_or(
                crate::basis::gc_truncation::TruncationModeGc::NoTruncation,
                PyTruncationModeGc::to_inner,
            ),
            evolution_mode,
        ),
        AnySymbolicTermsGc::F32W2(t) => run(
            t,
            exc,
            param_idx,
            coeff_truncation,
            basis,
            doom_mode,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            truncation.map_or(
                crate::basis::gc_truncation::TruncationModeGc::NoTruncation,
                PyTruncationModeGc::to_inner,
            ),
            evolution_mode,
        ),
        AnySymbolicTermsGc::F32W3(t) => run(
            t,
            exc,
            param_idx,
            coeff_truncation,
            basis,
            doom_mode,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            truncation.map_or(
                crate::basis::gc_truncation::TruncationModeGc::NoTruncation,
                PyTruncationModeGc::to_inner,
            ),
            evolution_mode,
        ),
        AnySymbolicTermsGc::F32W4(t) => run(
            t,
            exc,
            param_idx,
            coeff_truncation,
            basis,
            doom_mode,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            truncation.map_or(
                crate::basis::gc_truncation::TruncationModeGc::NoTruncation,
                PyTruncationModeGc::to_inner,
            ),
            evolution_mode,
        ),
    }?;
    Ok(())
}

/// Reduce symbolic GC operator strings into the Quinary basis without changing trig_functions.
///
/// Args:
///     terms (SymbolicTermsGc): Terms in the basis required by this operation.
///
/// Returns:
///     SymbolicTermsGc: Independent terms containing the result.
#[pyfunction]
pub(crate) fn reduce_symbolic_gc(terms: &PySymbolicTermsGc) -> PySymbolicTermsGc {
    PySymbolicTermsGc(match &terms.0 {
        AnySymbolicTermsGc::C64W1(t) => {
            AnySymbolicTermsGc::C64W1(crate::basis::quinary::algebra::reduce_prop_terms(t, 0.0))
        }
        AnySymbolicTermsGc::C64W2(t) => {
            AnySymbolicTermsGc::C64W2(crate::basis::quinary::algebra::reduce_prop_terms(t, 0.0))
        }
        AnySymbolicTermsGc::C64W3(t) => {
            AnySymbolicTermsGc::C64W3(crate::basis::quinary::algebra::reduce_prop_terms(t, 0.0))
        }
        AnySymbolicTermsGc::C64W4(t) => {
            AnySymbolicTermsGc::C64W4(crate::basis::quinary::algebra::reduce_prop_terms(t, 0.0))
        }
        AnySymbolicTermsGc::F64W1(t) => {
            AnySymbolicTermsGc::F64W1(crate::basis::quinary::algebra::reduce_prop_terms(t, 0.0))
        }
        AnySymbolicTermsGc::F64W2(t) => {
            AnySymbolicTermsGc::F64W2(crate::basis::quinary::algebra::reduce_prop_terms(t, 0.0))
        }
        AnySymbolicTermsGc::F64W3(t) => {
            AnySymbolicTermsGc::F64W3(crate::basis::quinary::algebra::reduce_prop_terms(t, 0.0))
        }
        AnySymbolicTermsGc::F64W4(t) => {
            AnySymbolicTermsGc::F64W4(crate::basis::quinary::algebra::reduce_prop_terms(t, 0.0))
        }
        AnySymbolicTermsGc::F32W1(t) => {
            AnySymbolicTermsGc::F32W1(crate::basis::quinary::algebra::reduce_prop_terms(t, 0.0))
        }
        AnySymbolicTermsGc::F32W2(t) => {
            AnySymbolicTermsGc::F32W2(crate::basis::quinary::algebra::reduce_prop_terms(t, 0.0))
        }
        AnySymbolicTermsGc::F32W3(t) => {
            AnySymbolicTermsGc::F32W3(crate::basis::quinary::algebra::reduce_prop_terms(t, 0.0))
        }
        AnySymbolicTermsGc::F32W4(t) => {
            AnySymbolicTermsGc::F32W4(crate::basis::quinary::algebra::reduce_prop_terms(t, 0.0))
        }
    })
}
