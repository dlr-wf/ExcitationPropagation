use crate::operator::GOperator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use pyo3::prelude::*;

/// Spin-orbital indices reached by the remaining excitation generators, used for GN and GZ dooming.
pub(crate) struct DoomingIndexSets<const W: usize> {
    pub(crate) all_future_indices: SpinOrbitalBitString<W>,
}

impl<const W: usize> DoomingIndexSets<W> {
    /// Collect the lower and upper indices of all remaining generators.
    pub(crate) fn new(future_generators: &[GOperator<SpinOrbitalBitString<W>>]) -> Self {
        let mut all = SpinOrbitalBitString::<W>::empty();
        for g in future_generators {
            all = all.or(g.lower).or(g.upper);
        }
        DoomingIndexSets {
            all_future_indices: all,
        }
    }
}

/// Weights of an operator term that scale the coefficient truncation threshold.
pub(crate) trait CoefficientWeights {
    /// Check whether this term is the identity, which coefficient truncation always keeps.
    fn is_identity(&self) -> bool;

    /// Return the G weight and the diagonal weight of this term.
    /// The diagonal weight is the C weight in the GC bases, the N weight in the GN-basis and the Z weight in the GZ-basis.
    fn coefficient_weights(&self) -> (u32, u32);
}

/// Controls exact dooming or lossy CI coefficient truncation.
#[pyclass(eq, eq_int, from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoomMode {
    Off,
    Dooming,
    CIDooming,
    CIDoomingCoeff,
}
#[pymethods]
impl DoomMode {
    /// Return the selected mode name.
    ///
    /// Returns:
    ///     str: Selected basis or mode name.
    #[getter]
    fn name(&self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Dooming => "Dooming",
            Self::CIDooming => "CIDooming",
            Self::CIDoomingCoeff => "CIDoomingCoeff",
        }
    }
}

/// Coefficient truncation of propagation branches, shared by all bases.
///
/// A propagation branch is truncated when its coefficient magnitude is at most the threshold.
/// The identity and non-finite coefficients are always kept.
#[pyclass(eq, from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CoefficientTruncationMode {
    /// Truncate based on coefficient magnitude with the same threshold for every term.
    ///
    /// Args:
    ///     _0 (float): Nonnegative coefficient threshold `tol`.
    Flat(f64),
    /// Truncate based on coefficient magnitude with the threshold `tol * 2^(g_weight - 1)`.
    /// Terms without a G operator use `tol`.
    ///
    /// Args:
    ///     _0 (float): Nonnegative coefficient threshold `tol`.
    GWeightScaled(f64),
    /// Truncate based on coefficient magnitude with the threshold `tol * 2^(g_weight - 1 + diagonal_weight)`.
    /// The diagonal weight is the C weight in the GC bases, the N weight in the GN-basis and the Z weight in the GZ-basis.
    /// Terms without a G operator use the same formula with `g_weight = 0`.
    ///
    /// Args:
    ///     _0 (float): Nonnegative coefficient threshold `tol`.
    TotalWeightScaled(f64),
}

#[pymethods]
impl CoefficientTruncationMode {
    /// Return the selected mode name.
    ///
    /// Returns:
    ///     str: Selected mode name.
    #[getter]
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::Flat(_) => "Flat",
            Self::GWeightScaled(_) => "GWeightScaled",
            Self::TotalWeightScaled(_) => "TotalWeightScaled",
        }
    }

    /// Return the coefficient threshold `tol` before weight scaling.
    ///
    /// Returns:
    ///     float: Coefficient threshold `tol`.
    #[getter]
    pub(crate) fn tolerance(&self) -> f64 {
        match *self {
            Self::Flat(tol) | Self::GWeightScaled(tol) | Self::TotalWeightScaled(tol) => tol,
        }
    }
}

impl Default for CoefficientTruncationMode {
    /// Use a zero threshold for propagation-branch coefficient truncation.
    fn default() -> Self {
        Self::Flat(0.0)
    }
}

impl CoefficientTruncationMode {
    /// Return the coefficient threshold for a term with G weight `g_weight` and diagonal weight `diagonal_weight`.
    /// `Flat` returns `tol`.
    /// `GWeightScaled` returns `tol * 2^(g_weight - 1)`, or `tol` when `g_weight` is zero.
    /// `TotalWeightScaled` returns `tol * 2^(g_weight - 1 + diagonal_weight)`, also when `g_weight` is zero.
    #[inline]
    pub(crate) fn threshold(self, g_weight: u32, diagonal_weight: u32) -> f64 {
        match self {
            Self::Flat(tol) => tol,
            Self::GWeightScaled(tol) if g_weight > 0 => tol * 2.0f64.powi(g_weight as i32 - 1),
            Self::GWeightScaled(tol) => tol,
            Self::TotalWeightScaled(tol) => {
                tol * 2.0f64.powi(g_weight as i32 - 1 + diagonal_weight as i32)
            }
        }
    }

    /// Check whether a propagation branch with operator `op` and squared coefficient magnitude `n2` is truncated.
    /// The branch is truncated when `n2 <= threshold^2`, with the threshold from [`Self::threshold`].
    /// The identity and non-finite coefficients are never truncated.
    #[inline]
    pub(crate) fn is_branch_truncated<T: CoefficientWeights + ?Sized>(
        self,
        op: &T,
        n2: f64,
    ) -> bool {
        if !n2.is_finite() || op.is_identity() {
            return false;
        }
        let threshold = match self {
            Self::Flat(tol) => tol,
            _ => {
                let (g_weight, diagonal_weight) = op.coefficient_weights();
                self.threshold(g_weight, diagonal_weight)
            }
        };
        n2 <= threshold * threshold
    }
}
