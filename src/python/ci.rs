//! Validation shared by numeric and symbolic CI propagation bindings.

use crate::ci::space::{CiSpace, CiView};
use crate::operator::GOperator;
use crate::python::types::AnyCiSpace;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::truncation::DoomMode;
use pyo3::PyResult;
use pyo3::exceptions::PyValueError;

/// Validate and encode a particle-preserving G excitation without allocating index lists.
/// Input ordering must already be accounted for in the propagation angle or coefficient.
pub(crate) fn encode_excitation<const W: usize>(
    excitation: &crate::python::types::PyOperator,
    n_spin_orbitals: usize,
) -> PyResult<GOperator<SpinOrbitalBitString<W>>> {
    // Require a nonempty G excitation while preserving both relative signs.
    if excitation.op_kind != crate::python::types::PyOpKind::G
        || !matches!(excitation.sign, -1 | 1)
        || excitation.lower.is_empty()
        || excitation.lower.len() != excitation.upper.len()
    {
        return Err(PyValueError::new_err(
            "excitation must be a nonempty, particle-preserving G operator with sign=+1 or sign=-1",
        ));
    }

    // Check each side before encoding and reject shared or out-of-range indices.
    let lower =
        crate::operator::checked_indices::<W>(&excitation.lower).map_err(PyValueError::new_err)?;
    let upper =
        crate::operator::checked_indices::<W>(&excitation.upper).map_err(PyValueError::new_err)?;
    if lower.overlaps(upper) {
        return Err(PyValueError::new_err(
            "excitation lower and upper indices must be disjoint",
        ));
    }
    if lower
        .iter_bits()
        .chain(upper.iter_bits())
        .any(|index| index >= n_spin_orbitals)
    {
        return Err(PyValueError::new_err(
            "excitation exceeds the number of spin orbitals",
        ));
    }

    // Keep the supplied index-set orientation and sign used by the propagation formulas.
    // G(excitation.sign)_{lower}^{upper}
    Ok(GOperator {
        sign: excitation.sign,
        lower,
        upper,
    })
}

/// Validate G(-) inputs and encode their indices once for shared CI and dooming data.
pub(crate) fn encode_generators<const W: usize>(
    generators: &[crate::python::types::PyOperator],
    n_spin_orbitals: usize,
) -> PyResult<Vec<GOperator<SpinOrbitalBitString<W>>>> {
    // Encode each generator before entering CI or propagation calculations.
    generators
        .iter()
        .enumerate()
        .map(|(index, generator)| {
            // Require G operators with the fixed excitation sign.
            if generator.op_kind != crate::python::types::PyOpKind::G || generator.sign != -1 {
                return Err(PyValueError::new_err(format!(
                    "generator {index} must be a G operator with sign=-1"
                )));
            }

            // Validate each side separately because CI excitations can share spectator indices.
            let lower = crate::operator::checked_indices::<W>(&generator.lower)
                .map_err(PyValueError::new_err)?;
            let upper = crate::operator::checked_indices::<W>(&generator.upper)
                .map_err(PyValueError::new_err)?;
            if lower
                .iter_bits()
                .chain(upper.iter_bits())
                .any(|index| index >= n_spin_orbitals)
            {
                return Err(PyValueError::new_err(format!(
                    "generator {index} exceeds the number of spin orbitals"
                )));
            }

            // Build the compact G operator without copying any index lists.
            // G(-1)_{lower}^{upper}
            Ok(GOperator {
                sign: -1,
                lower,
                upper,
            })
        })
        .collect()
}

/// Validate CI construction metadata and borrow the determinant set required by this step.
pub(super) fn validate_context<'a, const W: usize>(
    space: Option<&'a CiSpace<W>>,
    excitation: &GOperator<SpinOrbitalBitString<W>>,
    angle: Option<f64>,
    doom: DoomMode,
    future: Option<&[GOperator<SpinOrbitalBitString<W>>]>,
    occupied: Option<&[i64]>,
) -> PyResult<Option<CiView<'a, W>>> {
    // Require future generators and reference occupations only when dooming is selected.
    if doom == DoomMode::Off {
        return Ok(None);
    }
    let future =
        future.ok_or_else(|| PyValueError::new_err("dooming requires future_generators"))?;
    let occupied =
        occupied.ok_or_else(|| PyValueError::new_err("dooming requires occupied_orbitals"))?;
    if doom == DoomMode::Dooming {
        return Ok(None);
    }
    // Match the immutable determinant data to the current reference and circuit prefix.
    let space = space.ok_or_else(|| PyValueError::new_err("CI dooming requires ci_space"))?;
    let thresholded = doom == DoomMode::CIDoomingCoeff;
    if space.is_thresholded() != thresholded {
        return Err(PyValueError::new_err(
            "CI construction must match the selected dooming mode",
        ));
    }
    let step = future.len();
    if step >= space.n_generators() {
        return Err(PyValueError::new_err(
            "CI space must include the current excitation",
        ));
    }
    let view = space.view(step);
    if occupied
        .iter()
        .any(|&index| !(0..64 * W as i64).contains(&index))
        || SpinOrbitalBitString::from_indices(occupied) != view.reference_determinant
    {
        return Err(PyValueError::new_err(
            "occupied_orbitals must match the CI reference",
        ));
    }
    for (index, generator) in future.iter().enumerate() {
        if space.generator(step - 1 - index) != (generator.lower, generator.upper) {
            return Err(PyValueError::new_err(
                "future_generators must reverse the CI generator prefix",
            ));
        }
    }
    if space.generator(step) != (excitation.lower, excitation.upper) {
        return Err(PyValueError::new_err(
            "excitation must match the current CI generator",
        ));
    }
    // Coefficient-based CI must use the same angle and generator sign as its construction.
    if thresholded && (angle != Some(space.theta(step)) || excitation.sign != -1) {
        return Err(PyValueError::new_err(
            "coefficient-based CI requires its configured angle and an antisymmetric excitation",
        ));
    }

    Ok(Some(view))
}

/// Require CI determinant word count to match the terms when a CI dooming mode is selected.
pub(crate) fn validate_word_count(
    space: Option<&AnyCiSpace>,
    word_count: usize,
    doom: DoomMode,
) -> PyResult<()> {
    if matches!(doom, DoomMode::CIDooming | DoomMode::CIDoomingCoeff) {
        if let Some(space) = space {
            if space.word_count() != word_count {
                return Err(PyValueError::new_err(format!(
                    "terms use {word_count} spin-orbital words but CiSpace uses {}",
                    space.word_count()
                )));
            }
        }
    }
    Ok(())
}
