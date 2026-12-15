use crate::operator::{Operator, OperatorStringWithCoeff};

/// The four trig results from one prop_operator_string call.
#[derive(Clone, Debug)]
pub(crate) struct PropagationResultGc {
    pub c1: OperatorStringWithCoeff, // cos(θ) - 1
    pub c2: OperatorStringWithCoeff, // cos(2θ) - 1
    pub s1: OperatorStringWithCoeff, // sin(θ)
    pub s2: OperatorStringWithCoeff, // sin(2θ)
}

impl PropagationResultGc {
    /// Create four zero propagation contributions with no operators.
    pub(crate) fn zero() -> Self {
        PropagationResultGc {
            c1: OperatorStringWithCoeff::zero(),
            c2: OperatorStringWithCoeff::zero(),
            s1: OperatorStringWithCoeff::zero(),
            s2: OperatorStringWithCoeff::zero(),
        }
    }

    /// Check whether all four coefficient squared magnitudes are below 1e-10.
    pub(crate) fn all_zero(&self) -> bool {
        self.c1.is_zero() && self.c2.is_zero() && self.s1.is_zero() && self.s2.is_zero()
    }
}

/// Return the four angle-dependent conjugation contributions for the observable and excitation.
pub(crate) fn prop_operator_string(obs: &[Operator], exc: &Operator) -> PropagationResultGc {
    use crate::basis::gc_operators::GcOperator;
    use crate::basis::gc_operators::decode_ops;
    use crate::basis::ternary::propagation_core::propagate_operator_string_ternary;
    use crate::basis::ternary::string::TernaryString;
    use crate::trig::TrigKind;
    let mut result = PropagationResultGc::zero();
    let ops: TernaryString = obs.iter().map(GcOperator::from_op).collect();
    propagate_operator_string_ternary(
        &ops,
        &exc.to_g_operator(),
        crate::trig::EvolutionMode::Unitary,
        &mut |kind, coeff, ops| {
            let slot = match kind {
                TrigKind::C1 => &mut result.c1,
                TrigKind::C2 => &mut result.c2,
                TrigKind::S1 => &mut result.s1,
                TrigKind::S2 => &mut result.s2,
            };
            *slot = OperatorStringWithCoeff {
                coeff,
                ops: decode_ops(&ops),
            };
        },
    );
    result
}
