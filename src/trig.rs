//! Trig_function kinds and values, packed trig_functions, and shared trig-expression nodes.

use smallvec::SmallVec;

/// Select unitary or imaginary-time propagation for one excitation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum EvolutionMode {
    #[default]
    Unitary,
    ImaginaryTime,
}

/// The sign of the right exponential in the real-angle propagation formulas.
#[derive(Clone, Copy)]
#[repr(i32)]
pub(crate) enum RightExponentialSign {
    Minus = -1,
    Plus = 1,
}

impl EvolutionMode {
    /// Choose the right exponential's sign for a particle-number-preserving excitation.
    pub(crate) fn right_exponential_sign(self) -> RightExponentialSign {
        match self {
            Self::Unitary => RightExponentialSign::Minus,
            Self::ImaginaryTime => RightExponentialSign::Plus,
        }
    }

    /// Apply the sine continuation to a branch prefactor when propagating in imaginary time.
    pub(crate) fn branch_prefactor(
        self,
        kind: TrigKind,
        prefactor: num_complex::Complex<f64>,
    ) -> num_complex::Complex<f64> {
        // Multiply by i in imaginary time because sin(i x) = i sinh(x).
        match (self, kind) {
            (Self::ImaginaryTime, TrigKind::S1 | TrigKind::S2) => {
                num_complex::Complex::new(-prefactor.im, prefactor.re)
            }
            _ => prefactor,
        }
    }
}

/// The kind of trig function applied during propagation.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum TrigKind {
    C1 = 0, // cos(θ) - 1
    C2 = 1, // cos(2θ) - 1
    S1 = 2, // sin(θ)
    S2 = 3, // sin(2θ)
}

/// Values of trig_functions evaluated once for one propagation step.
#[derive(Clone, Copy)]
pub(crate) struct TrigFunctionValues([f64; 4]);

impl TrigFunctionValues {
    /// Evaluate the four trig_functions using the step angle in radians.
    pub(crate) fn new(theta: f64) -> Self {
        Self::for_mode(theta, EvolutionMode::Unitary)
    }

    /// Evaluate the branch functions at `theta` for the selected evolution mode.
    pub(crate) fn for_mode(theta: f64, evolution_mode: EvolutionMode) -> Self {
        // Evaluate the single-angle and double-angle functions in TrigKind order.
        let double_theta = 2.0 * theta;
        match evolution_mode {
            EvolutionMode::Unitary => Self([
                theta.cos() - 1.0,
                double_theta.cos() - 1.0,
                theta.sin(),
                double_theta.sin(),
            ]),
            EvolutionMode::ImaginaryTime => {
                // Use cosh(x) - 1 = 2 sinh²(x / 2) because cosh(x) can round to 1 near zero.
                let sinh_theta = theta.sinh();
                Self([
                    (0.5 * theta).sinh().powi(2) * 2.0,
                    sinh_theta.powi(2) * 2.0,
                    sinh_theta,
                    double_theta.sinh(),
                ])
            }
        }
    }

    /// Return whether all four evaluated values are finite.
    pub(crate) fn is_finite(self) -> bool {
        self.0.into_iter().all(f64::is_finite)
    }
    /// Return the trig_function value for a propagation branch.
    pub(crate) fn get(self, kind: TrigKind) -> f64 {
        self.0[kind as usize]
    }
}

const TRIG_KIND_SHIFT: u16 = 14;

/// Largest parameter index that fits in the 14 parameter bits.
pub(crate) const MAX_PARAMETER_INDEX: u16 = (1 << TRIG_KIND_SHIFT) - 1; // 16383

/// A trig_function packed into two bytes, with its kind in bits 15 to 14 and parameter in bits 13 to 0.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct TrigFunction(u16);

impl TrigFunction {
    /// Pack the trig_function kind and parameter index. The index must fit in 14 bits.
    #[inline]
    pub(crate) const fn new(kind: TrigKind, idx: u16) -> Self {
        // The parameter index must fit below the 2 bits that encode the trig_function kind.
        debug_assert!(idx <= MAX_PARAMETER_INDEX);
        TrigFunction(((kind as u16) << TRIG_KIND_SHIFT) | (idx & MAX_PARAMETER_INDEX))
    }
    /// The param index (low 14 bits).
    #[inline]
    pub(crate) const fn param(self) -> u16 {
        self.0 & MAX_PARAMETER_INDEX
    }
    /// The trig kind (high 2 bits).
    #[inline]
    pub(crate) const fn kind(self) -> TrigKind {
        match self.0 >> TRIG_KIND_SHIFT {
            0 => TrigKind::C1,
            1 => TrigKind::C2,
            2 => TrigKind::S1,
            _ => TrigKind::S2,
        }
    }
    /// Raw packed bits, used as the canonical key for hashing.
    #[inline]
    pub(crate) const fn bits(self) -> u16 {
        self.0
    }
    /// Reconstruct from raw packed bits (inverse of [`TrigFunction::bits`]).
    #[inline]
    pub(crate) const fn from_bits(b: u16) -> Self {
        TrigFunction(b)
    }
}

impl std::fmt::Debug for TrigFunction {
    /// Write this value to the supplied formatter.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}({})", self.kind(), self.param())
    }
}

const _: () = assert!(std::mem::size_of::<TrigFunction>() == 2);

/// Sentinel leaf index for the empty trig string (the trie root has no node).
pub(crate) const TRIG_ROOT: u32 = u32::MAX;

#[derive(Clone, Debug, Default)]
pub(crate) struct TrigTree {
    trig_functions: Vec<TrigFunction>,
    parent_node_ids: Vec<u32>,
    parameter_modes: std::collections::BTreeMap<u16, EvolutionMode>,
}

impl TrigTree {
    /// Create an empty trig-expression tree.
    pub(crate) fn new() -> Self {
        TrigTree::default()
    }

    /// Save the mode used for `param_idx` or reject a different mode for the same parameter.
    pub(crate) fn set_parameter_mode(
        &mut self,
        param_idx: u16,
        evolution_mode: EvolutionMode,
    ) -> Result<(), &'static str> {
        // Keep the mode used by any expressions that already reference this parameter.
        let mode = self
            .parameter_modes
            .entry(param_idx)
            .or_insert(evolution_mode);
        if *mode != evolution_mode {
            return Err("a parameter index cannot use two evolution modes");
        }
        Ok(())
    }

    /// Return the mode for `param_idx`, using unitary propagation for parameters without a saved mode.
    pub(crate) fn parameter_mode(&self, param_idx: u16) -> EvolutionMode {
        self.parameter_modes
            .get(&param_idx)
            .copied()
            .unwrap_or_default()
    }

    /// Evaluate each parameter using the mode saved for its index.
    pub(crate) fn parameter_values(&self, parameters: &[f64]) -> Vec<TrigFunctionValues> {
        parameters
            .iter()
            .enumerate()
            .map(|(index, &theta)| {
                u16::try_from(index).ok().map_or_else(
                    || TrigFunctionValues::new(theta),
                    |index| TrigFunctionValues::for_mode(theta, self.parameter_mode(index)),
                )
            })
            .collect()
    }

    /// Append `trig_functions` with their matching `parent_node_ids` and return the previous node count.
    /// For nonempty input, the returned count is the first new node ID.
    /// Both slices must have the same length.
    /// Each parent must be an existing node ID or `TRIG_ROOT` for a constant expression.
    pub(crate) fn push_nodes(
        &mut self,
        trig_functions: &[TrigFunction],
        parent_node_ids: &[u32],
    ) -> u32 {
        // Each appended trig_function must have exactly 1 parent expression.
        debug_assert_eq!(trig_functions.len(), parent_node_ids.len());
        let base = self.trig_functions.len() as u32;
        self.trig_functions.extend_from_slice(trig_functions);
        self.parent_node_ids.extend_from_slice(parent_node_ids);
        base
    }

    /// Evaluate the expression ending at `leaf` using `values` indexed by parameter number.
    /// Multiply its trig_function values and return 1.0 for the constant expression `TRIG_ROOT`.
    /// Requires a valid leaf ID and a value table for every parameter used by the expression.
    #[inline]
    pub(crate) fn evaluate_expression_with_trig_values(
        &self,
        mut leaf: u32,
        values: &[TrigFunctionValues],
    ) -> f64 {
        let mut acc = 1.0;
        while leaf != TRIG_ROOT {
            let f = self.trig_functions[leaf as usize];
            acc *= values[f.param() as usize].get(f.kind());
            leaf = self.parent_node_ids[leaf as usize];
        }
        acc
    }

    /// Collect the leaf's trig_functions in root-to-leaf order, without sorting parameter indices.
    pub(crate) fn materialize(&self, mut leaf: u32) -> SmallVec<[TrigFunction; 16]> {
        let mut v: SmallVec<[TrigFunction; 16]> = SmallVec::new();
        while leaf != TRIG_ROOT {
            v.push(self.trig_functions[leaf as usize]);
            leaf = self.parent_node_ids[leaf as usize];
        }
        v.reverse(); // Reverse the parent walk to recover the expression's insertion order.
        v
    }
}

#[cfg(test)]
#[path = "tests/trig_functions.rs"]
mod test_helpers;
