//! Shared Python operator and result types.

use crate::operator::{COperator, GOperator, NString, Operator, ZString};
use pyo3::prelude::*;
use std::collections::HashMap;

/// Store string lengths, weights, and trig_function counts in a statistics object.
///
/// Args:
///     n_pairs_list (list[int]): Coefficient and trig-expression pair counts per operator
///         string.
///     op_lengths_list (list[int]): String lengths.
///     op_weights_list (list[int]): Total index counts per operator string.
///     op_lens_minus_weights_list (list[int]): String length minus index count per operator
///         string.
///     trig_function_counts_by_string_length (dict[int, dict[str, int]]): trig_function kind counts grouped by operator
///         length.
///     trig_function_counts_by_total_weight (dict[int, dict[str, int]]): trig_function kind counts grouped by operator
///         weight.
///     trig_function_counts_by_length_minus_weight (dict[int, dict[str, int]]): trig_function kind counts grouped by length
///         minus weight.
#[pyclass(name = "Stats", from_py_object)]
#[derive(Clone)]
pub struct PyStats {
    /// list[int]: Coefficient and trig-expression pair counts per operator string.
    #[pyo3(get)]
    pub n_pairs_list: Vec<usize>,
    /// list[int]: String length of each operator string.
    #[pyo3(get)]
    pub op_lengths_list: Vec<usize>,
    /// list[int]: Total spin-orbital index count of each operator string.
    #[pyo3(get)]
    pub op_weights_list: Vec<usize>,
    /// list[int]: String length minus total index count for each operator string.
    #[pyo3(get)]
    pub op_lens_minus_weights_list: Vec<i64>,
    /// dict[int, dict[str, int]]: Trig_function kind counts grouped by string length.
    #[pyo3(get)]
    pub trig_function_counts_by_string_length: HashMap<usize, HashMap<String, usize>>,
    /// dict[int, dict[str, int]]: Trig_function kind counts grouped by total index count.
    #[pyo3(get)]
    pub trig_function_counts_by_total_weight: HashMap<usize, HashMap<String, usize>>,
    /// dict[int, dict[str, int]]: Trig_function counts by string length minus index count.
    #[pyo3(get)]
    pub trig_function_counts_by_length_minus_weight: HashMap<i64, HashMap<String, usize>>,
}

#[pymethods]
impl PyStats {
    /// Store string lengths, weights, and trig_function counts in a statistics object.
    ///
    /// Args:
    ///     n_pairs_list (list[int]): Coefficient and trig-expression pair counts per operator
    ///         string.
    ///     op_lengths_list (list[int]): String lengths.
    ///     op_weights_list (list[int]): Total index counts per operator string.
    ///     op_lens_minus_weights_list (list[int]): String length minus index count per operator
    ///         string.
    ///     trig_function_counts_by_string_length (dict[int, dict[str, int]]): trig_function kind counts grouped by operator
    ///         length.
    ///     trig_function_counts_by_total_weight (dict[int, dict[str, int]]): trig_function kind counts grouped by operator
    ///         weight.
    ///     trig_function_counts_by_length_minus_weight (dict[int, dict[str, int]]): trig_function kind counts grouped by length
    ///         minus weight.
    #[new]
    pub fn new(
        n_pairs_list: Vec<usize>,
        op_lengths_list: Vec<usize>,
        op_weights_list: Vec<usize>,
        op_lens_minus_weights_list: Vec<i64>,
        trig_function_counts_by_string_length: HashMap<usize, HashMap<String, usize>>,
        trig_function_counts_by_total_weight: HashMap<usize, HashMap<String, usize>>,
        trig_function_counts_by_length_minus_weight: HashMap<i64, HashMap<String, usize>>,
    ) -> Self {
        PyStats {
            n_pairs_list,
            op_lengths_list,
            op_weights_list,
            op_lens_minus_weights_list,
            trig_function_counts_by_string_length,
            trig_function_counts_by_total_weight,
            trig_function_counts_by_length_minus_weight,
        }
    }

    /// Return a readable description of this object.
    ///
    /// Returns:
    ///     str: Readable object description.
    fn __repr__(&self) -> String {
        format!(
            "Stats(n_pairs={}, op_lengths={}, op_weights={}, op_lens_minus_weights={})",
            self.n_pairs_list.len(),
            self.op_lengths_list.len(),
            self.op_weights_list.len(),
            self.op_lens_minus_weights_list.len()
        )
    }
}

/// Energy broken down by string length (L), weight (W), and L−W.
#[pyclass(name = "EnergyStats")]
pub struct PyEnergyStats {
    /// float: Total energy in hartree, including the supplied core constant.
    #[pyo3(get)]
    pub energy: f64,
    /// dict[int, float]: Electronic energy in hartree grouped by string length.
    #[pyo3(get)]
    pub energy_by_string_length: HashMap<usize, f64>,
    /// dict[int, float]: Electronic energy in hartree grouped by total index count.
    #[pyo3(get)]
    pub energy_by_total_weight: HashMap<usize, f64>,
    /// dict[int, float]: Electronic energy in hartree grouped by string length minus total index count.
    #[pyo3(get)]
    pub energy_by_length_minus_weight: HashMap<i64, f64>,
    /// dict[int, float]: Constant-expression electronic energy grouped by string length.
    #[pyo3(get)]
    pub constant_energy_by_string_length: HashMap<usize, f64>,
    /// dict[int, float]: Constant-expression electronic energy grouped by total index count.
    #[pyo3(get)]
    pub constant_energy_by_total_weight: HashMap<usize, f64>,
    /// dict[int, float]: Constant-expression energy grouped by string length minus total index count.
    #[pyo3(get)]
    pub constant_energy_by_length_minus_weight: HashMap<i64, f64>,
    /// dict[int, float]: Parameter-dependent electronic energy grouped by string length.
    #[pyo3(get)]
    pub parameter_dependent_energy_by_string_length: HashMap<usize, f64>,
    /// dict[int, float]: Parameter-dependent electronic energy grouped by total index count.
    #[pyo3(get)]
    pub parameter_dependent_energy_by_total_weight: HashMap<usize, f64>,
    /// dict[int, float]: Parameter-dependent energy grouped by string length minus total index count.
    #[pyo3(get)]
    pub parameter_dependent_energy_by_length_minus_weight: HashMap<i64, f64>,
}

#[pymethods]
impl PyEnergyStats {
    /// Return a readable description of this object.
    ///
    /// Returns:
    ///     str: Readable object description.
    fn __repr__(&self) -> String {
        format!(
            "EnergyStats(energy={:.6}, {} L-buckets, {} W-buckets, {} (L-W)-buckets)",
            self.energy,
            self.energy_by_string_length.len(),
            self.energy_by_total_weight.len(),
            self.energy_by_length_minus_weight.len(),
        )
    }
}

/// Kind of operator, G, C, N, or Z.
#[pyclass(name = "OpKind", eq, from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyOpKind {
    /// G operator formed from creation and annihilation operator strings.
    G,
    /// C operator defined by complementary occupation conditions on its lower and upper indices.
    C,
    /// Number operator on one spin orbital.
    N,
    /// Z operator on one spin orbital.
    Z,
}

#[pymethods]
impl PyOpKind {
    /// Return the operator kind name.
    ///
    /// Returns:
    ///     str: "G", "C", "N", or "Z".
    #[getter]
    fn name(&self) -> &'static str {
        match self {
            Self::G => "G",
            Self::C => "C",
            Self::N => "N",
            Self::Z => "Z",
        }
    }
}

/// Create a G, C, N, or Z operator.
///
/// Args:
///     op_kind (OpKind): Operator kind.
///     sign (int | None): Relative sign for G or C, +1 or -1.
///         Required for G or C. Must be None for N or Z. Defaults to None.
///     lower (Sequence[int] | None): Lower spin-orbital indices for G or C.
///         Required for G or C. Must be None for N or Z. Defaults to None.
///     upper (Sequence[int] | None): Upper spin-orbital indices for G or C.
///         Required for G or C. Must be None for N or Z. Defaults to None.
///     index (int | None): Zero-based spin-orbital index for N or Z.
///         Required for N or Z. Must be None for G or C. Defaults to None.
///
/// Raises:
///     TypeError: op_kind is not an OpKind enum value.
#[pyclass(name = "Operator", from_py_object)]
#[derive(Clone)]
pub struct PyOperator {
    /// OpKind: Kind of operator, G, C, N, or Z.
    #[pyo3(get, set)]
    pub op_kind: PyOpKind,
    /// int: Relative sign of the operator, +1 or -1.
    #[pyo3(get, set)]
    pub sign: i8,
    /// list[int]: Lower spin-orbital indices, used as creation indices for an excitation.
    #[pyo3(get, set)]
    pub lower: Vec<i64>,
    /// list[int]: Upper spin-orbital indices, used as annihilation indices for an excitation.
    #[pyo3(get, set)]
    pub upper: Vec<i64>,
}

#[pymethods]
impl PyOperator {
    /// Create a G, C, N, or Z operator.
    ///
    /// Args:
    ///     op_kind (OpKind): Operator kind.
    ///     sign (int | None): Relative sign for G or C, +1 or -1.
    ///         Required for G or C. Must be None for N or Z. Defaults to None.
    ///     lower (Sequence[int] | None): Lower spin-orbital indices for G or C.
    ///         Required for G or C. Must be None for N or Z. Defaults to None.
    ///     upper (Sequence[int] | None): Upper spin-orbital indices for G or C.
    ///         Required for G or C. Must be None for N or Z. Defaults to None.
    ///     index (int | None): Zero-based spin-orbital index for N or Z.
    ///         Required for N or Z. Must be None for G or C. Defaults to None.
    ///
    /// Raises:
    ///     TypeError: op_kind is not an OpKind enum value.
    ///     ValueError: The fields do not match the operator kind.
    #[new]
    #[pyo3(signature = (op_kind, sign=None, lower=None, upper=None, *, index=None))]
    pub fn new(
        op_kind: PyOpKind,
        sign: Option<i8>,
        lower: Option<Vec<i64>>,
        upper: Option<Vec<i64>>,
        index: Option<i64>,
    ) -> PyResult<Self> {
        if matches!(op_kind, PyOpKind::N | PyOpKind::Z) {
            if sign.is_some() || lower.is_some() || upper.is_some() || index.is_none() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "N and Z require only index",
                ));
            }
            Ok(Self {
                op_kind,
                sign: 1,
                lower: vec![],
                upper: vec![index.unwrap()],
            })
        } else {
            if index.is_some() || sign.is_none() || lower.is_none() || upper.is_none() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "G and C require sign, lower, and upper",
                ));
            }
            Ok(Self {
                op_kind,
                sign: sign.unwrap(),
                lower: lower.unwrap(),
                upper: upper.unwrap(),
            })
        }
    }

    /// Create a G operator with the given sign and indices.
    ///
    /// Args:
    ///     sign (int): Relative sign, +1 or -1.
    ///     lower (list[int]): Lower spin-orbital indices.
    ///     upper (list[int]): Upper spin-orbital indices.
    ///
    /// Returns:
    ///     Operator: The G operator.
    #[staticmethod]
    fn g(sign: i8, lower: Vec<i64>, upper: Vec<i64>) -> Self {
        Self {
            op_kind: PyOpKind::G,
            sign,
            lower,
            upper,
        }
    }

    /// Create a C operator with the given sign and indices.
    ///
    /// Args:
    ///     sign (int): Relative sign, +1 or -1.
    ///     lower (list[int]): Lower spin-orbital indices.
    ///     upper (list[int]): Upper spin-orbital indices.
    ///
    /// Returns:
    ///     Operator: The C operator.
    #[staticmethod]
    fn c(sign: i8, lower: Vec<i64>, upper: Vec<i64>) -> Self {
        Self {
            op_kind: PyOpKind::C,
            sign,
            lower,
            upper,
        }
    }

    /// Create an N operator on the given spin orbital.
    ///
    /// Args:
    ///     index (int): Zero-based spin-orbital index.
    ///
    /// Returns:
    ///     Operator: The N operator.
    #[staticmethod]
    fn n(index: i64) -> Self {
        Self {
            op_kind: PyOpKind::N,
            sign: 1,
            lower: vec![],
            upper: vec![index],
        }
    }

    /// Create a Z operator on the given spin orbital.
    ///
    /// Args:
    ///     index (int): Zero-based spin-orbital index.
    ///
    /// Returns:
    ///     Operator: The Z operator.
    #[staticmethod]
    fn z(index: i64) -> Self {
        Self {
            op_kind: PyOpKind::Z,
            sign: 1,
            lower: vec![],
            upper: vec![index],
        }
    }

    /// Return the spin-orbital index for an N or Z operator.
    ///
    /// Returns:
    ///     int | None: The index for N or Z, otherwise None.
    #[getter]
    fn index(&self) -> Option<i64> {
        if matches!(self.op_kind, PyOpKind::N | PyOpKind::Z) && self.upper.len() == 1 {
            Some(self.upper[0])
        } else {
            None
        }
    }

    /// Return a readable description of this object.
    ///
    /// Returns:
    ///     str: Readable object description.
    fn __repr__(&self) -> String {
        let kind = self.op_kind.name();
        if matches!(self.op_kind, PyOpKind::N | PyOpKind::Z) && self.upper.len() == 1 {
            return format!("{}({})", kind, self.upper[0]);
        }
        let s = if self.sign == 1 { "+" } else { "-" };
        format!("{}({})_{:?}^{:?}", kind, s, self.lower, self.upper)
    }
}

impl PyOperator {
    /// Convert this Python value into its Rust representation.
    pub(crate) fn to_inner(&self) -> PyResult<Operator> {
        // Reject repeated and out-of-range input before converting any indices to bits.
        let indices: Vec<i64> = self.lower.iter().chain(&self.upper).copied().collect();
        // N^{indices}
        NString::<4>::from_indices(&indices).map_err(pyo3::exceptions::PyValueError::new_err)?;
        if self.sign != 1 && self.sign != -1 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "operator sign must be +1 or -1",
            ));
        }

        // Preserve ordered G/C input until construction computes its fermionic sign.
        match self.op_kind {
            // G(self.sign)_{self.lower}^{self.upper}
            PyOpKind::G => Ok(Operator::G(GOperator {
                sign: self.sign,
                lower: self.lower.clone(),
                upper: self.upper.clone(),
            })),
            // C(self.sign)_{self.lower}^{self.upper}
            PyOpKind::C => Ok(Operator::C(COperator {
                sign: self.sign,
                lower: self.lower.clone(),
                upper: self.upper.clone(),
            })),
            PyOpKind::N | PyOpKind::Z => {
                if !self.lower.is_empty() || self.upper.len() != 1 || self.sign != 1 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "N and Z require one index",
                    ));
                }
                if self.op_kind == PyOpKind::N {
                    Ok(Operator::N(
                        // N^{self.upper}
                        NString::from_indices(&self.upper)
                            .map_err(pyo3::exceptions::PyValueError::new_err)?,
                    ))
                } else {
                    Ok(Operator::Z(
                        // Z_{self.upper}
                        ZString::from_indices(&self.upper)
                            .map_err(pyo3::exceptions::PyValueError::new_err)?,
                    ))
                }
            }
        }
    }

    /// Decode a core operator for Python inspection.
    pub(crate) fn from_inner(op: &Operator) -> Self {
        match op {
            Operator::G(g) => Self {
                op_kind: PyOpKind::G,
                sign: g.sign,
                lower: g.lower.clone(),
                upper: g.upper.clone(),
            },
            Operator::C(c) => Self {
                op_kind: PyOpKind::C,
                sign: c.sign,
                lower: c.lower.clone(),
                upper: c.upper.clone(),
            },
            Operator::N(n) => Self {
                op_kind: PyOpKind::N,
                sign: 1,
                lower: vec![],
                upper: n.0.to_indices(),
            },
            Operator::Z(z) => Self {
                op_kind: PyOpKind::Z,
                sign: 1,
                lower: vec![],
                upper: z.0.to_indices(),
            },
        }
    }
}

/// Format a trig_function with its parameter index and evolution mode.
fn format_trig_function(
    f: &crate::trig::TrigFunction,
    evolution_mode: crate::trig::EvolutionMode,
) -> String {
    use crate::trig::{EvolutionMode, TrigKind};

    // Choose the function names for the parameter's evolution mode.
    let (cosine, sine) = match evolution_mode {
        EvolutionMode::Unitary => ("cos", "sin"),
        EvolutionMode::ImaginaryTime => ("cosh", "sinh"),
    };
    let parameter = f.param();
    match f.kind() {
        TrigKind::C1 => format!("({cosine}(θ_{parameter}) - 1)"),
        TrigKind::C2 => format!("({cosine}(2θ_{parameter}) - 1)"),
        TrigKind::S1 => format!("{sine}(θ_{parameter})"),
        TrigKind::S2 => format!("{sine}(2θ_{parameter})"),
    }
}

/// Format a sum of prefactors multiplied by their trig expressions.
pub(super) fn format_symbolic_coefficient(
    trig: &crate::trig::TrigTree,
    contributions: impl IntoIterator<Item = (u32, num_complex::Complex<f64>)>,
) -> String {
    // Format each coefficient contribution, using 1 for an empty trig expression.
    contributions
        .into_iter()
        .map(|(leaf, prefactor)| {
            let functions: Vec<String> = trig
                .materialize(leaf)
                .iter()
                .map(|f| format_trig_function(f, trig.parameter_mode(f.param())))
                .collect();
            let expression = if functions.is_empty() {
                "1".to_string()
            } else {
                functions.join(" * ")
            };
            format!("{prefactor} * {expression}")
        })
        .collect::<Vec<_>>()
        .join(" + ")
}

/// A single-angle or double-angle trig_function of parameter `idx`.
/// Use `imaginary_time` to distinguish circular and hyperbolic functions.
#[pyclass(name = "TrigFunction", skip_from_py_object)]
#[derive(Clone)]
pub struct PyTrigFunction {
    /// str: Trig_function kind, C1, C2, S1, or S2.
    #[pyo3(get)]
    pub kind: String,
    /// int: Zero-based circuit parameter index from 0 through 16383.
    #[pyo3(get)]
    pub idx: u16,
    /// bool: Whether the parameter uses hyperbolic functions.
    #[pyo3(get)]
    pub imaginary_time: bool,
}

#[pymethods]
impl PyTrigFunction {
    /// Return a readable description of this object.
    ///
    /// Returns:
    ///     str: Readable object description.
    fn __repr__(&self) -> String {
        if self.imaginary_time {
            return format!("{}({}, imaginary_time=True)", self.kind, self.idx);
        }
        format!("{}({})", self.kind, self.idx)
    }
}

/// CI spaces selected by their number of spin-orbital words at the Python boundary.
pub(crate) enum AnyCiSpace {
    W1(crate::ci::space::CiSpace<1>),
    W2(crate::ci::space::CiSpace<2>),
    W3(crate::ci::space::CiSpace<3>),
    W4(crate::ci::space::CiSpace<4>),
}

impl AnyCiSpace {
    /// Return the number of words used by the CI space.
    pub(crate) fn word_count(&self) -> usize {
        match self {
            Self::W1(space) => space.word_count(),
            Self::W2(space) => space.word_count(),
            Self::W3(space) => space.word_count(),
            Self::W4(space) => space.word_count(),
        }
    }

    /// Borrow the CI space when its word count is `W`.
    pub(crate) fn get<const W: usize>(&self) -> Option<&crate::ci::space::CiSpace<W>> {
        let space: &dyn std::any::Any = match self {
            Self::W1(space) => space,
            Self::W2(space) => space,
            Self::W3(space) => space,
            Self::W4(space) => space,
        };
        space.downcast_ref()
    }

    /// Return the determinant counts for all steps.
    fn determinant_counts_by_propagation_step(&self) -> Vec<usize> {
        match self {
            Self::W1(space) => space.determinant_counts_by_propagation_step(),
            Self::W2(space) => space.determinant_counts_by_propagation_step(),
            Self::W3(space) => space.determinant_counts_by_propagation_step(),
            Self::W4(space) => space.determinant_counts_by_propagation_step(),
        }
    }

    /// Validate `step` against the generator count.
    fn check_propagation_step(&self, step: usize) -> Result<(), String> {
        match self {
            Self::W1(space) => space.check_propagation_step(step),
            Self::W2(space) => space.check_propagation_step(step),
            Self::W3(space) => space.check_propagation_step(step),
            Self::W4(space) => space.check_propagation_step(step),
        }
    }
}

/// Build completed CI determinant sets shared by every basis.
///
/// Args:
///     generators (list[Operator]): G operators with sign=-1 in Schrödinger propagation order.
///     occupied_orbitals (list[int]): Occupied reference spin-orbital indices.
///     max_strings (int or None): Maximum determinant count at any step.
///         If None, do not limit the count. Defaults to None.
///     max_branches (int or None): Maximum GC branches examined per operator string during dooming.
///         If None, examine all branches. Keep uncertain terms when this limit is reached.
///         Defaults to None.
///     parameters (list[float] or None): Matching fixed angles in radians for amplitude truncation.
///         If None, construct exact reachable determinants without amplitudes. Defaults to None.
///     ci_coeff_tol (float): Nonnegative amplitude threshold, used only with parameters.
///
/// Raises:
///     ValueError: Operator kinds, signs, indices, parameters, threshold, or resource limits are invalid.
#[pyclass(name = "CiSpace", frozen)]
pub(crate) struct PyCiSpace(pub(crate) AnyCiSpace);

#[pymethods]
impl PyCiSpace {
    /// Return the number of 64-bit words used for determinants and generators.
    ///
    /// Returns:
    ///     int: Smallest word count covering the CI input indices, from 1 through 4.
    #[getter]
    fn word_count(&self) -> usize {
        self.0.word_count()
    }

    /// Build determinant sets for the complete excitation sequence.
    ///
    /// Args:
    ///     generators (list[Operator]): G operators with sign=-1 in Schrödinger propagation order.
    ///     occupied_orbitals (list[int]): Occupied reference spin orbitals.
    ///     max_strings (int or None): Maximum determinants at any step.
    ///         If None, do not limit the count. Defaults to None.
    ///     max_branches (int or None): Maximum GC branches examined per string.
    ///         If None, examine all branches. Keep uncertain terms when this dooming limit is reached. Defaults to None.
    ///     parameters (list[float] or None): Fixed angles for coefficient-based construction.
    ///         If None, construct exact reachable determinants without amplitudes. Defaults to None.
    ///     ci_coeff_tol (float): Amplitude threshold used only with parameters.
    ///
    /// Raises:
    ///     ValueError: Operator kinds, signs, indices, parameters, threshold, or resource limits are invalid.
    #[new]
    #[pyo3(signature=(generators, occupied_orbitals, max_strings=None, max_branches=None, parameters=None, ci_coeff_tol=0.0))]
    fn new(
        generators: Vec<PyOperator>,
        occupied_orbitals: Vec<i64>,
        max_strings: Option<usize>,
        max_branches: Option<usize>,
        parameters: Option<Vec<f64>>,
        ci_coeff_tol: f64,
    ) -> PyResult<Self> {
        // Select one word count from all generator and reference indices before CI construction.
        let largest = generators
            .iter()
            .flat_map(|g| g.lower.iter().chain(&g.upper))
            .chain(&occupied_orbitals)
            .copied()
            .max()
            .unwrap_or(-1);
        if generators
            .iter()
            .flat_map(|g| g.lower.iter().chain(&g.upper))
            .chain(&occupied_orbitals)
            .any(|&i| !(0..256).contains(&i))
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "CI spin-orbital indices must be between 0 and 255",
            ));
        }
        let word_count = if largest < 0 {
            1
        } else {
            largest as usize / 64 + 1
        };
        let build = |word_count| -> PyResult<AnyCiSpace> {
            match word_count {
                1 => build_ci_space::<1>(
                    &generators,
                    &occupied_orbitals,
                    parameters.as_deref(),
                    ci_coeff_tol,
                    max_strings,
                    max_branches,
                )
                .map(AnyCiSpace::W1),
                2 => build_ci_space::<2>(
                    &generators,
                    &occupied_orbitals,
                    parameters.as_deref(),
                    ci_coeff_tol,
                    max_strings,
                    max_branches,
                )
                .map(AnyCiSpace::W2),
                3 => build_ci_space::<3>(
                    &generators,
                    &occupied_orbitals,
                    parameters.as_deref(),
                    ci_coeff_tol,
                    max_strings,
                    max_branches,
                )
                .map(AnyCiSpace::W3),
                4 => build_ci_space::<4>(
                    &generators,
                    &occupied_orbitals,
                    parameters.as_deref(),
                    ci_coeff_tol,
                    max_strings,
                    max_branches,
                )
                .map(AnyCiSpace::W4),
                _ => unreachable!(),
            }
        };
        let data = build(word_count)?;
        Ok(Self(data))
    }

    /// Return determinant counts after each Schrödinger propagation step.
    ///
    /// Returns:
    ///     list[int]: Counts starting with the reference determinant at zero steps.
    fn sizes(&self) -> Vec<usize> {
        self.0.determinant_counts_by_propagation_step()
    }

    /// Validate a requested count against the completed CI data.
    ///
    /// Args:
    ///     step (int): Number of completed Schrödinger propagation steps.
    ///
    /// Raises:
    ///     ValueError: The count exceeds the generator count.
    fn ensure(&self, step: usize) -> PyResult<()> {
        self.0
            .check_propagation_step(step)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }
}

/// Encode CI generators at the selected word count and construct exact or thresholded determinant sets.
fn build_ci_space<const W: usize>(
    generators: &[PyOperator],
    occupied: &[i64],
    parameters: Option<&[f64]>,
    tolerance: f64,
    max_strings: Option<usize>,
    max_branches: Option<usize>,
) -> PyResult<crate::ci::space::CiSpace<W>> {
    let generators = crate::python::ci::encode_generators::<W>(generators, 64 * W)?;
    match parameters {
        Some(parameters) => crate::ci::space::CiSpace::from_excitations_with_parameters(
            &generators,
            parameters,
            occupied,
            tolerance,
            max_strings,
        ),
        None => crate::ci::space::CiSpace::from_excitations(
            &generators,
            occupied,
            max_strings,
            max_branches,
        ),
    }
    .map_err(pyo3::exceptions::PyValueError::new_err)
}
