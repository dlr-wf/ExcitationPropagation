//! Python bindings for numeric propagation with concrete Rust term types.

use crate::basis::gc_term_tables::NumericTermsGc;
use crate::coefficient::Coeff;
use crate::python::ci::validate_context;
use crate::python::modes::validate_coeff_truncation;
use crate::python::types::{PyCiSpace, PyOperator};
use crate::python::types_gc::{
    AnyNumericTermsGc, PyNumericTermsGc, PyTruncationModeGc, c_operator_matches_occupation,
};
use crate::python::types_gn_gz::{
    AnyNumericTermsGn, AnyNumericTermsGz, PyNumericTermsGn, PyNumericTermsGz, PyTruncationModeGn,
    PyTruncationModeGz,
};
use crate::truncation::CoefficientTruncationMode;
use crate::truncation::DoomMode;
use pyo3::prelude::*;

/// Keep numeric terms containing only C operators consistent with the optional occupied spin orbitals.
fn filter_c_only_numeric_inner<C: crate::coefficient::Coeff, const W: usize>(
    src: &NumericTermsGc<C, W>,
    occupied_orbitals: Option<&[u16]>,
) -> NumericTermsGc<C, W> {
    let mut out = NumericTermsGc::with_basis(src.basis());
    for term in src.all_terms() {
        let all_c = term.ops.iter().all(|op| !op.is_g());
        let keep = if let Some(occ) = occupied_orbitals {
            all_c
                && term.ops.iter().all(|op| {
                    c_operator_matches_occupation(
                        op.lower().iter_bits(),
                        op.upper().iter_bits(),
                        occ,
                    )
                })
        } else {
            all_c
        };
        if keep {
            out.insert_or_add(term.ops.clone(), term.coeff);
        }
    }
    out
}

/// Copy numeric terms containing only C operators, optionally truncating terms with zero reference expectation.
///
/// Args:
///     terms (NumericTermsGc): Terms in the basis required by this operation.
///     occupied_orbitals (list[int] or None): Zero-based occupied spin-orbital indices of the
///         reference determinant.
///         If None, skip the reference-expectation check. Defaults to None.
///
/// Returns:
///     NumericTermsGc: Independent terms containing the result.
#[pyfunction]
#[pyo3(signature = (terms, occupied_orbitals = None))]
pub fn filter_c_only_numeric_gc(
    terms: &PyNumericTermsGc,
    occupied_orbitals: Option<Vec<u16>>,
) -> PyNumericTermsGc {
    PyNumericTermsGc(match &terms.0 {
        AnyNumericTermsGc::C64W1(t) => {
            AnyNumericTermsGc::C64W1(filter_c_only_numeric_inner(t, occupied_orbitals.as_deref()))
        }
        AnyNumericTermsGc::C64W2(t) => {
            AnyNumericTermsGc::C64W2(filter_c_only_numeric_inner(t, occupied_orbitals.as_deref()))
        }
        AnyNumericTermsGc::C64W3(t) => {
            AnyNumericTermsGc::C64W3(filter_c_only_numeric_inner(t, occupied_orbitals.as_deref()))
        }
        AnyNumericTermsGc::C64W4(t) => {
            AnyNumericTermsGc::C64W4(filter_c_only_numeric_inner(t, occupied_orbitals.as_deref()))
        }
        AnyNumericTermsGc::F64W1(t) => {
            AnyNumericTermsGc::F64W1(filter_c_only_numeric_inner(t, occupied_orbitals.as_deref()))
        }
        AnyNumericTermsGc::F64W2(t) => {
            AnyNumericTermsGc::F64W2(filter_c_only_numeric_inner(t, occupied_orbitals.as_deref()))
        }
        AnyNumericTermsGc::F64W3(t) => {
            AnyNumericTermsGc::F64W3(filter_c_only_numeric_inner(t, occupied_orbitals.as_deref()))
        }
        AnyNumericTermsGc::F64W4(t) => {
            AnyNumericTermsGc::F64W4(filter_c_only_numeric_inner(t, occupied_orbitals.as_deref()))
        }
        AnyNumericTermsGc::F32W1(t) => {
            AnyNumericTermsGc::F32W1(filter_c_only_numeric_inner(t, occupied_orbitals.as_deref()))
        }
        AnyNumericTermsGc::F32W2(t) => {
            AnyNumericTermsGc::F32W2(filter_c_only_numeric_inner(t, occupied_orbitals.as_deref()))
        }
        AnyNumericTermsGc::F32W3(t) => {
            AnyNumericTermsGc::F32W3(filter_c_only_numeric_inner(t, occupied_orbitals.as_deref()))
        }
        AnyNumericTermsGc::F32W4(t) => {
            AnyNumericTermsGc::F32W4(filter_c_only_numeric_inner(t, occupied_orbitals.as_deref()))
        }
    })
}

/// Propagate numeric GC terms through one excitation at the supplied angle.
///
/// Args:
///     terms (NumericTermsGc): Terms updated in place.
///     exc (Operator): Nonempty G operator with creation indices in lower and annihilation indices in upper.
///         Both index lists must have the same length, contain unique indices, and be disjoint.
///         Indices must lie within the terms' number of spin orbitals. The relative sign may be +1 or -1.
///         Coefficient-based CI requires sign=-1.
///     param_value (float): Propagation angle in radians.
///     coeff_truncation (CoefficientTruncationMode): Coefficient threshold for new branches.
///     future_generators (list[Operator] or None): Remaining G operators with sign=-1 in Heisenberg propagation order.
///         If None, omit future-generator data. Required when dooming is enabled. Defaults to None.
///     occupied_orbitals (list[int] or None): Occupied reference spin orbitals.
///         If None, omit reference occupations. Required for dooming or reference-dependent weight truncation. Defaults to None.
///     ci_space (CiSpace or None): Completed exact or thresholded determinants matching doom.
///         If None, omit CI data. Required for CI dooming modes. Defaults to None.
///     doom (DoomMode): Rule for truncating terms that cannot contribute to the reference energy.
///     truncation (TruncationModeGc): Weight thresholds for this basis.
///
///     imaginary_time (bool): Apply imaginary-time propagation. Defaults to False.
///
/// Raises:
///     ValueError: Parameters, thresholds, or reference data are inconsistent.
#[pyfunction]
#[pyo3(signature=(terms, exc, param_value, coeff_truncation=CoefficientTruncationMode::Flat(0.0), future_generators=None, occupied_orbitals=None, ci_space=None, doom=DoomMode::Off, truncation=PyTruncationModeGc::NoTruncation(), *, imaginary_time=false))]
pub fn propagate_gc(
    py: Python<'_>,
    mut terms: PyRefMut<'_, PyNumericTermsGc>,
    exc: &PyOperator,
    param_value: f64,
    coeff_truncation: CoefficientTruncationMode,
    future_generators: Option<Vec<PyOperator>>,
    occupied_orbitals: Option<Vec<i64>>,
    ci_space: Option<Bound<'_, PyCiSpace>>,
    doom: DoomMode,
    truncation: PyTruncationModeGc,
    imaginary_time: bool,
) -> PyResult<()> {
    let evolution_mode =
        crate::python::modes::evolution_mode(imaginary_time, doom, Some(param_value))?;
    // Validate numeric truncation and angle settings before changing the terms.
    let coefficient = validate_coeff_truncation(coeff_truncation)?;
    if !param_value.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "propagation angle must be finite",
        ));
    }
    // Validate the excitation and borrow matching CI data when its mode is selected.
    let context = ci_space.as_ref().map(|space| space.borrow());
    let truncation = truncation.to_inner();
    /// Run propagation outside Python for the selected coefficient type and GC basis.
    fn run<C: Coeff, const W: usize>(
        py: Python<'_>,
        terms: &mut NumericTermsGc<C, W>,
        exc: &PyOperator,
        angle: f64,
        coefficient: CoefficientTruncationMode,
        future: Option<&[PyOperator]>,
        occupied: Option<&[i64]>,
        context: Option<&crate::python::types::AnyCiSpace>,
        doom: DoomMode,
        truncation: crate::basis::gc_truncation::TruncationModeGc,
        evolution_mode: crate::trig::EvolutionMode,
    ) -> PyResult<()> {
        // Encode all propagation inputs directly at the selected word count.
        let excitation = crate::python::ci::encode_excitation::<W>(exc, 64 * W)?;
        let future = future
            .map(|generators| crate::python::ci::encode_generators::<W>(generators, 64 * W))
            .transpose()?;
        crate::python::ci::validate_word_count(context, W, doom)?;
        let ci = validate_context::<W>(
            context.and_then(|space| space.get::<W>()),
            &excitation,
            Some(angle),
            doom,
            future.as_deref(),
            occupied,
        )?;
        let future = future.as_deref();

        let input = std::mem::take(terms);
        // The match selects the ternary or quinary implementation.
        *terms = py.detach(|| match input {
            NumericTermsGc::Ternary(typed) => NumericTermsGc::Ternary(
                crate::basis::ternary::numeric::propagate_terms_through_exc(
                    typed,
                    excitation,
                    angle,
                    coefficient,
                    future,
                    occupied,
                    ci,
                    doom,
                    truncation,
                    evolution_mode,
                ),
            ),
            NumericTermsGc::Quinary(typed) => NumericTermsGc::Quinary(
                crate::basis::quinary::numeric::propagate_terms_through_exc(
                    typed,
                    excitation,
                    angle,
                    coefficient,
                    future,
                    occupied,
                    ci,
                    doom,
                    truncation,
                    evolution_mode,
                ),
            ),
        });
        Ok(())
    }
    // Dispatch to propagation for the coefficient type selected in Python.
    // Rust requires separate arms because `terms` has a different concrete type in each arm.
    match &mut terms.0 {
        AnyNumericTermsGc::C64W1(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGc::C64W2(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGc::C64W3(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGc::C64W4(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGc::F64W1(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGc::F64W2(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGc::F64W3(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGc::F64W4(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGc::F32W1(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGc::F32W2(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGc::F32W3(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGc::F32W4(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
    }?;
    Ok(())
}

/// Propagate numeric GN terms through one excitation at the supplied angle.
///
/// Args:
///     terms (NumericTermsGn): Terms updated in place.
///     exc (Operator): Nonempty G operator with creation indices in lower and annihilation indices in upper.
///         Both index lists must have the same length, contain unique indices, and be disjoint.
///         Indices must lie within the terms' number of spin orbitals. The relative sign may be +1 or -1.
///         Coefficient-based CI requires sign=-1.
///     param_value (float): Propagation angle in radians.
///     coeff_truncation (CoefficientTruncationMode): Coefficient threshold for new branches.
///     future_generators (list[Operator] or None): Remaining G operators with sign=-1 in Heisenberg propagation order.
///         If None, omit future-generator data. Required when dooming is enabled. Defaults to None.
///     occupied_orbitals (list[int] or None): Occupied reference spin orbitals.
///         If None, omit reference occupations. Required for dooming or reference-dependent weight truncation. Defaults to None.
///     ci_space (CiSpace or None): Completed exact or thresholded determinants matching doom.
///         If None, omit CI data. Required for CI dooming modes. Defaults to None.
///     doom (DoomMode): Rule for truncating terms that cannot contribute to the reference energy.
///     truncation (TruncationModeGn): Weight thresholds for this basis.
///
///     imaginary_time (bool): Apply imaginary-time propagation. Defaults to False.
///
/// Raises:
///     ValueError: Parameters, thresholds, or reference data are inconsistent.
#[pyfunction]
#[pyo3(signature=(terms, exc, param_value, coeff_truncation=CoefficientTruncationMode::Flat(0.0), future_generators=None, occupied_orbitals=None, ci_space=None, doom=DoomMode::Off, truncation=PyTruncationModeGn::NoTruncation(), *, imaginary_time=false))]
pub fn propagate_gn(
    py: Python<'_>,
    mut terms: PyRefMut<'_, PyNumericTermsGn>,
    exc: &PyOperator,
    param_value: f64,
    coeff_truncation: CoefficientTruncationMode,
    future_generators: Option<Vec<PyOperator>>,
    occupied_orbitals: Option<Vec<i64>>,
    ci_space: Option<Bound<'_, PyCiSpace>>,
    doom: DoomMode,
    truncation: PyTruncationModeGn,
    imaginary_time: bool,
) -> PyResult<()> {
    let evolution_mode =
        crate::python::modes::evolution_mode(imaginary_time, doom, Some(param_value))?;
    // Validate numeric truncation and angle settings before changing the terms.
    let coefficient = validate_coeff_truncation(coeff_truncation)?;
    if !param_value.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "propagation angle must be finite",
        ));
    }
    if truncation.needs_occupied() && occupied_orbitals.is_none() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "N weight on unoccupied reference spin orbitals requires occupied_orbitals",
        ));
    }
    // Validate the excitation and borrow matching CI data when its mode is selected.
    let context = ci_space.as_ref().map(|space| space.borrow());
    let truncation = truncation.to_inner();
    /// Run propagation outside Python for the selected coefficient type and bit-string word count.
    fn run<C: Coeff, const W: usize>(
        py: Python<'_>,
        terms: &mut crate::basis::gn::numeric::NumericTermsGn<C, W>,
        exc: &PyOperator,
        angle: f64,
        coefficient: CoefficientTruncationMode,
        future: Option<&[PyOperator]>,
        occupied: Option<&[i64]>,
        context: Option<&crate::python::types::AnyCiSpace>,
        doom: DoomMode,
        truncation: crate::basis::gn::truncation::TruncationModeGn,
        evolution_mode: crate::trig::EvolutionMode,
    ) -> PyResult<()> {
        // Encode all propagation inputs directly at the selected word count.
        let excitation = crate::python::ci::encode_excitation::<W>(exc, terms.n_spin_orbitals)?;
        let future = future
            .map(|generators| {
                crate::python::ci::encode_generators::<W>(generators, terms.n_spin_orbitals)
            })
            .transpose()?;
        crate::python::ci::validate_word_count(context, W, doom)?;
        let ci = validate_context::<W>(
            context.and_then(|space| space.get::<W>()),
            &excitation,
            Some(angle),
            doom,
            future.as_deref(),
            occupied,
        )?;
        let future = future.as_deref();

        // Move the terms into propagation outside Python.
        let placeholder = crate::basis::gn::numeric::NumericTermsGn::empty(terms.n_spin_orbitals);
        let input = std::mem::replace(terms, placeholder);
        *terms = py.detach(|| {
            crate::basis::gn::numeric::propagate_terms_through_exc(
                input,
                excitation,
                angle,
                coefficient,
                future,
                occupied,
                ci,
                doom,
                truncation,
                evolution_mode,
            )
        });
        Ok(())
    }
    // The coefficient type and spin-orbital bit-string word count differ between arms, so Rust selects each separately.
    match &mut terms.0 {
        AnyNumericTermsGn::C64W1(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGn::C64W2(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGn::C64W3(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGn::C64W4(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGn::F64W1(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGn::F64W2(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGn::F64W3(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGn::F64W4(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
    }?;
    Ok(())
}

/// Propagate numeric GZ terms through one excitation at the supplied angle.
///
/// Args:
///     terms (NumericTermsGz): Terms updated in place.
///     exc (Operator): Nonempty G operator with creation indices in lower and annihilation indices in upper.
///         Both index lists must have the same length, contain unique indices, and be disjoint.
///         Indices must lie within the terms' number of spin orbitals. The relative sign may be +1 or -1.
///         Coefficient-based CI requires sign=-1.
///     param_value (float): Propagation angle in radians.
///     coeff_truncation (CoefficientTruncationMode): Coefficient threshold for new branches.
///     future_generators (list[Operator] or None): Remaining G operators with sign=-1 in Heisenberg propagation order.
///         If None, omit future-generator data. Required when dooming is enabled. Defaults to None.
///     occupied_orbitals (list[int] or None): Occupied reference spin orbitals.
///         If None, omit reference occupations. Required for dooming or reference-dependent weight truncation. Defaults to None.
///     ci_space (CiSpace or None): Completed exact or thresholded determinants matching doom.
///         If None, omit CI data. Required for CI dooming modes. Defaults to None.
///     doom (DoomMode): Rule for truncating terms that cannot contribute to the reference energy.
///     truncation (TruncationModeGz): Weight thresholds for this basis.
///
///     imaginary_time (bool): Apply imaginary-time propagation. Defaults to False.
///
/// Raises:
///     ValueError: Parameters, thresholds, or reference data are inconsistent.
#[pyfunction]
#[pyo3(signature=(terms, exc, param_value, coeff_truncation=CoefficientTruncationMode::Flat(0.0), future_generators=None, occupied_orbitals=None, ci_space=None, doom=DoomMode::Off, truncation=PyTruncationModeGz::NoTruncation(), *, imaginary_time=false))]
pub fn propagate_gz(
    py: Python<'_>,
    mut terms: PyRefMut<'_, PyNumericTermsGz>,
    exc: &PyOperator,
    param_value: f64,
    coeff_truncation: CoefficientTruncationMode,
    future_generators: Option<Vec<PyOperator>>,
    occupied_orbitals: Option<Vec<i64>>,
    ci_space: Option<Bound<'_, PyCiSpace>>,
    doom: DoomMode,
    truncation: PyTruncationModeGz,
    imaginary_time: bool,
) -> PyResult<()> {
    let evolution_mode =
        crate::python::modes::evolution_mode(imaginary_time, doom, Some(param_value))?;
    // Validate numeric truncation and angle settings before changing the terms.
    let coefficient = validate_coeff_truncation(coeff_truncation)?;
    if !param_value.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "propagation angle must be finite",
        ));
    }
    // Validate the excitation and borrow matching CI data when its mode is selected.
    let context = ci_space.as_ref().map(|space| space.borrow());
    let truncation = truncation.to_inner();
    /// Run propagation outside Python for the selected coefficient type and bit-string word count.
    fn run<C: Coeff, const W: usize>(
        py: Python<'_>,
        terms: &mut crate::basis::gz::numeric::NumericTermsGz<C, W>,
        exc: &PyOperator,
        angle: f64,
        coefficient: CoefficientTruncationMode,
        future: Option<&[PyOperator]>,
        occupied: Option<&[i64]>,
        context: Option<&crate::python::types::AnyCiSpace>,
        doom: DoomMode,
        truncation: crate::basis::gz::truncation::TruncationModeGz,
        evolution_mode: crate::trig::EvolutionMode,
    ) -> PyResult<()> {
        // Encode all propagation inputs directly at the selected word count.
        let excitation = crate::python::ci::encode_excitation::<W>(exc, terms.n_spin_orbitals)?;
        let future = future
            .map(|generators| {
                crate::python::ci::encode_generators::<W>(generators, terms.n_spin_orbitals)
            })
            .transpose()?;
        crate::python::ci::validate_word_count(context, W, doom)?;
        let ci = validate_context::<W>(
            context.and_then(|space| space.get::<W>()),
            &excitation,
            Some(angle),
            doom,
            future.as_deref(),
            occupied,
        )?;
        let future = future.as_deref();

        // Move the terms into propagation outside Python.
        let placeholder = crate::basis::gz::numeric::NumericTermsGz::empty(terms.n_spin_orbitals);
        let input = std::mem::replace(terms, placeholder);
        *terms = py.detach(|| {
            crate::basis::gz::numeric::propagate_terms_through_exc(
                input,
                excitation,
                angle,
                coefficient,
                future,
                occupied,
                ci,
                doom,
                truncation,
                evolution_mode,
            )
        });
        Ok(())
    }
    // The coefficient type and spin-orbital bit-string word count differ between arms, so Rust selects each separately.
    match &mut terms.0 {
        AnyNumericTermsGz::C64W1(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGz::C64W2(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGz::C64W3(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGz::C64W4(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGz::F64W1(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGz::F64W2(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGz::F64W3(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
        AnyNumericTermsGz::F64W4(terms) => run(
            py,
            terms,
            exc,
            param_value,
            coefficient,
            future_generators.as_deref(),
            occupied_orbitals.as_deref(),
            context.as_ref().map(|space| &space.0),
            doom,
            truncation,
            evolution_mode,
        ),
    }?;
    Ok(())
}
