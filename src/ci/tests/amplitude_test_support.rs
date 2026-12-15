//! Private amplitude inspection during CI construction tests.

use super::{AmplitudeBuilder, FxHashMap, SpinOrbitalBitString};

impl<const W: usize> AmplitudeBuilder<W> {
    /// Report counts recorded during construction for internal validation.
    pub(super) fn sizes(&self) -> Vec<usize> {
        self.determinant_counts_by_propagation_step.clone()
    }

    /// Inspect current construction amplitudes in internal validation only.
    pub(super) fn view(&self, step: usize) -> AmplitudeView<'_, W> {
        assert_eq!(step, self.propagation_step);
        AmplitudeView {
            determinant_amplitudes: &self.determinant_amplitudes,
        }
    }
}

pub(super) struct AmplitudeView<'a, const W: usize> {
    pub(super) determinant_amplitudes: &'a FxHashMap<SpinOrbitalBitString<W>, f64>,
}

impl<const W: usize> AmplitudeView<'_, W> {
    /// Check membership in the current reference-state determinant amplitudes.
    pub(super) fn contains(&self, determinant: SpinOrbitalBitString<W>) -> bool {
        self.determinant_amplitudes.contains_key(&determinant)
    }
}
