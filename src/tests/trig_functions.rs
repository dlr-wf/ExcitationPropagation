use crate::trig::{EvolutionMode, TrigFunction, TrigFunctionValues, TrigKind};

impl TrigFunction {
    /// Build a cos(theta)-1 trig_function for parameter i.
    #[allow(non_snake_case)]
    #[inline]
    pub(crate) const fn C1(i: u16) -> Self {
        Self::new(TrigKind::C1, i)
    }
    /// Build a sin(theta) trig_function for parameter i.
    #[allow(non_snake_case)]
    #[inline]
    pub(crate) const fn S1(i: u16) -> Self {
        Self::new(TrigKind::S1, i)
    }
}

/// Check the hyperbolic values at small parameters where cosh can round to 1.
#[test]
fn small_imaginary_time_values() {
    // Evaluate both harmonic orders and compare them with their leading powers.
    let theta = 1e-9;
    let values = TrigFunctionValues::for_mode(theta, EvolutionMode::ImaginaryTime);
    assert!((values.get(TrigKind::C1) / (0.5 * theta * theta) - 1.0).abs() < 1e-15);
    assert!((values.get(TrigKind::C2) / (2.0 * theta * theta) - 1.0).abs() < 1e-15);
    assert!((values.get(TrigKind::S1) / theta - 1.0).abs() < 1e-15);
    assert!((values.get(TrigKind::S2) / (2.0 * theta) - 1.0).abs() < 1e-15);
}
