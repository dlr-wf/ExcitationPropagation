//! Python types for GN and GZ terms, CI data, and truncation.

use crate::coefficient::Coeff;
use crate::python::types::{PyCiSpace, PyOperator, format_symbolic_coefficient};

use crate::basis::Basis;
use crate::basis::conversion::GnGzString;
use crate::basis::gn::numeric::NumericTermsGn;
use crate::basis::gn::truncation::TruncationModeGn;
use crate::basis::gz::numeric::NumericTermsGz;
use crate::basis::gz::truncation::TruncationModeGz;
use crate::python::conversion::SymbolicInputGnGz;
use crate::python::conversion::SymbolicSource;
use crate::python::conversion::source_gn_gz;
use crate::python::conversion::symbolic_source_gn_gz;
use crate::python::conversion::target_gn_gz;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::truncation::CoefficientTruncationMode;
use crate::truncation::DoomMode;
use num_complex::Complex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Format a GN or GZ operator string with explicit spin-orbital indices.
trait DisplayOperatorString {
    /// Format the G operator and N or Z indices in this string for display.
    fn display_operator_string(&self) -> String;
    /// Copy this string into the public Python operator representation.
    fn operators(&self) -> Vec<PyOperator>;
}

impl<const W: usize> DisplayOperatorString for crate::basis::gn::string::GnString<W> {
    /// Copy the optional G operator and each N operator into public Python operators.
    fn operators(&self) -> Vec<PyOperator> {
        operators_gn_gz(
            self.g_sign,
            self.g_lower,
            self.g_upper,
            crate::python::types::PyOpKind::N,
            self.n.0,
        )
    }

    /// Format the optional G operator followed by the N indices.
    fn display_operator_string(&self) -> String {
        format_operator_string(
            self.g_sign,
            self.g_lower.iter_bits().collect(),
            self.g_upper.iter_bits().collect(),
            "N",
            self.n.0.iter_bits().collect(),
        )
    }
}

impl<const W: usize> DisplayOperatorString for crate::basis::gz::string::GzString<W> {
    /// Copy the optional G operator and each Z operator into public Python operators.
    fn operators(&self) -> Vec<PyOperator> {
        operators_gn_gz(
            self.g_sign,
            self.g_lower,
            self.g_upper,
            crate::python::types::PyOpKind::Z,
            self.z.0,
        )
    }

    /// Format the optional G operator followed by the Z indices.
    fn display_operator_string(&self) -> String {
        format_operator_string(
            self.g_sign,
            self.g_lower.iter_bits().collect(),
            self.g_upper.iter_bits().collect(),
            "Z",
            self.z.0.iter_bits().collect(),
        )
    }
}

/// Copy an optional G operator and its N or Z operators, depending on `kind`, into public Python operators.
fn operators_gn_gz<const W: usize>(
    g_sign: i8,
    g_lower: SpinOrbitalBitString<W>,
    g_upper: SpinOrbitalBitString<W>,
    kind: crate::python::types::PyOpKind,
    indices: SpinOrbitalBitString<W>,
) -> Vec<PyOperator> {
    let mut ops = Vec::new();
    if !g_lower.is_empty() || !g_upper.is_empty() {
        ops.push(PyOperator {
            op_kind: crate::python::types::PyOpKind::G,
            sign: g_sign,
            lower: g_lower.to_indices(),
            upper: g_upper.to_indices(),
        });
    }
    ops.extend(indices.iter_bits().map(|i| PyOperator {
        op_kind: kind,
        sign: 1,
        lower: vec![],
        upper: vec![i as i64],
    }));
    ops
}

/// Format a G operator and its N or Z operators.
fn format_operator_string(
    sign: i8,
    lower: Vec<usize>,
    upper: Vec<usize>,
    kind: &str,
    indices: Vec<usize>,
) -> String {
    let mut operators = Vec::new();
    if !lower.is_empty() || !upper.is_empty() {
        operators.push(format!(
            "G({})_{:?}^{:?}",
            if sign == 1 { "+" } else { "-" },
            lower,
            upper
        ));
    }
    operators.extend(indices.iter().map(|index| format!("{kind}({index})")));
    if operators.is_empty() {
        "I".to_string()
    } else {
        operators.join(" ")
    }
}

/// Format numeric operator strings and their coefficients in the stored basis.
fn numeric_lines<Op: DisplayOperatorString, C: Coeff>(
    terms: &crate::hash_partition::HashPartitionedTerms<Op, C>,
) -> Vec<String> {
    terms
        .hash_partitions
        .iter()
        .flat_map(|partition| partition.iter())
        .map(|(op, coeff)| {
            format!(
                "{} | coeff = {}",
                op.display_operator_string(),
                coeff.to_complex()
            )
        })
        .collect()
}

/// Format symbolic operator strings and their trig expressions.
fn symbolic_lines<Op: Copy + Eq + std::hash::Hash + DisplayOperatorString, C: Coeff>(
    terms: &crate::symbolic_expressions::SymbolicTerms<Op, C>,
) -> Vec<String> {
    terms
        .terms
        .iter()
        .map(|(op, pairs)| {
            let coefficient = format_symbolic_coefficient(
                &terms.trig,
                pairs
                    .iter()
                    .map(|(&leaf, coeff)| (leaf, coeff.to_complex())),
            );
            format!("{} | coeff = {}", op.display_operator_string(), coefficient)
        })
        .collect()
}

/// Truncation settings for propagation in the G/N basis.
#[pyclass(name = "TruncationModeGn", eq, from_py_object)]
#[derive(Clone, Copy, PartialEq)]
pub enum PyTruncationModeGn {
    /// Truncate terms when the summed index count of all G operators in the string exceeds the selected threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    GWeight(u32),
    /// Truncate terms when the occupation-index count exceeds the selected threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    NWeight(u32),
    /// Truncate terms when the total G and N index count exceeds the selected threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    TotalWeight(u32),
    /// Truncate terms when occupation indices outside the reference exceed the selected threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    NWeightVirtual(u32),
    /// Truncate terms when G weight or the N index count outside the reference exceeds its threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative primary weight threshold.
    ///     _1 (int): Nonnegative N weight or reference-distance threshold.
    GWeightNWeightVirtual(u32, u32),
    /// Truncate terms when G weight plus twice the N weight exceeds the selected threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    MajoranaWeight(u32),
    /// Truncate terms with a G operator when G weight plus twice the N weight exceeds the threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    MajoranaWeightPaired(u32),
    /// Keep terms without structural weight truncation.
    NoTruncation(),
}

#[pymethods]
impl PyTruncationModeGn {
    /// Return the selected mode name.
    ///
    /// Returns:
    ///     str: Selected basis or mode name.
    #[getter]
    fn name(&self) -> &str {
        match self {
            PyTruncationModeGn::GWeight(_) => "GWeight",
            PyTruncationModeGn::NWeight(_) => "NWeight",
            PyTruncationModeGn::TotalWeight(_) => "TotalWeight",
            PyTruncationModeGn::NWeightVirtual(_) => "NWeightVirtual",
            PyTruncationModeGn::GWeightNWeightVirtual(_, _) => "GWeightNWeightVirtual",
            PyTruncationModeGn::MajoranaWeight(_) => "MajoranaWeight",
            PyTruncationModeGn::MajoranaWeightPaired(_) => "MajoranaWeightPaired",
            PyTruncationModeGn::NoTruncation() => "NoTruncation",
        }
    }

    /// Return the primary weight threshold for this mode.
    ///
    /// Returns:
    ///     int: Primary weight threshold, or 0 when no threshold is set.
    #[getter]
    fn value(&self) -> u32 {
        match self {
            PyTruncationModeGn::GWeight(x) => *x,
            PyTruncationModeGn::NWeight(x) => *x,
            PyTruncationModeGn::TotalWeight(x) => *x,
            PyTruncationModeGn::NWeightVirtual(x) => *x,
            PyTruncationModeGn::GWeightNWeightVirtual(g, _) => *g,
            PyTruncationModeGn::MajoranaWeight(x) => *x,
            PyTruncationModeGn::MajoranaWeightPaired(x) => *x,
            PyTruncationModeGn::NoTruncation() => 0,
        }
    }

    /// Return both weight thresholds, repeating the primary threshold for single-threshold modes.
    ///
    /// Returns:
    ///     tuple[int, int]: Both weight thresholds. Single-threshold modes repeat their threshold.
    #[getter]
    fn values(&self) -> (u32, u32) {
        match self {
            PyTruncationModeGn::GWeightNWeightVirtual(g, n) => (*g, *n),
            other => {
                let v = other.value();
                (v, v)
            }
        }
    }
}

impl PyTruncationModeGn {
    /// Convert this Python value into its Rust representation.
    pub(crate) fn to_inner(self) -> TruncationModeGn {
        match self {
            PyTruncationModeGn::GWeight(x) => TruncationModeGn::GWeight(x),
            PyTruncationModeGn::NWeight(x) => TruncationModeGn::NWeight(x),
            PyTruncationModeGn::TotalWeight(x) => TruncationModeGn::TotalWeight(x),
            PyTruncationModeGn::NWeightVirtual(x) => TruncationModeGn::NWeightVirtual(x),
            PyTruncationModeGn::GWeightNWeightVirtual(g, n) => {
                TruncationModeGn::GWeightNWeightVirtual(g, n)
            }
            PyTruncationModeGn::MajoranaWeight(x) => TruncationModeGn::MajoranaWeight(x),
            PyTruncationModeGn::MajoranaWeightPaired(x) => {
                TruncationModeGn::MajoranaWeightPaired(x)
            }
            PyTruncationModeGn::NoTruncation() => TruncationModeGn::NoTruncation,
        }
    }

    /// Whether this mode scores `|s ∩ V|` and therefore needs `occupied_orbitals`.
    pub(crate) fn needs_occupied(self) -> bool {
        matches!(
            self,
            PyTruncationModeGn::NWeightVirtual(_) | PyTruncationModeGn::GWeightNWeightVirtual(_, _)
        )
    }
}

/// Truncation settings for propagation in the G/Z basis.
#[pyclass(name = "TruncationModeGz", eq, from_py_object)]
#[derive(Clone, Copy, PartialEq)]
pub enum PyTruncationModeGz {
    /// Truncate terms when the summed index count of all G operators in the string exceeds the selected threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    GWeight(u32),
    /// Truncate terms when the parity-index count exceeds the selected threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    ZWeight(u32),
    /// Truncate terms when G weight or parity-index count exceeds its selected threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative primary weight threshold.
    ///     _1 (int): Nonnegative Z weight or reference-distance threshold.
    GWeightZWeight(u32, u32),
    /// Truncate terms when G weight plus twice the Z weight exceeds the selected threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    MajoranaWeight(u32),
    /// Truncate terms with a G operator when G weight plus twice the Z weight exceeds the threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    MajoranaWeightPaired(u32),
    /// Truncate terms with a G operator by Majorana weight and terms without a G operator by parity weight.
    ///
    /// Args:
    ///     _0 (int): Nonnegative primary weight threshold.
    ///     _1 (int): Nonnegative Z weight or reference-distance threshold.
    MajoranaWeightPairedZThreshold(u32, u32),
    /// Truncate terms when the total G and Z index count exceeds the selected threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    TotalWeight(u32),
    /// Keep terms without structural weight truncation.
    NoTruncation(),
}

#[pymethods]
impl PyTruncationModeGz {
    /// Return the selected mode name.
    ///
    /// Returns:
    ///     str: Selected basis or mode name.
    #[getter]
    fn name(&self) -> &str {
        match self {
            PyTruncationModeGz::GWeight(_) => "GWeight",
            PyTruncationModeGz::ZWeight(_) => "ZWeight",
            PyTruncationModeGz::GWeightZWeight(_, _) => "GWeightZWeight",
            PyTruncationModeGz::MajoranaWeight(_) => "MajoranaWeight",
            PyTruncationModeGz::MajoranaWeightPaired(_) => "MajoranaWeightPaired",
            PyTruncationModeGz::MajoranaWeightPairedZThreshold(_, _) => {
                "MajoranaWeightPairedZThreshold"
            }
            PyTruncationModeGz::TotalWeight(_) => "TotalWeight",
            PyTruncationModeGz::NoTruncation() => "NoTruncation",
        }
    }

    /// Return the primary weight threshold for this mode.
    ///
    /// Returns:
    ///     int: Primary weight threshold, or 0 when no threshold is set.
    #[getter]
    fn value(&self) -> u32 {
        match self {
            PyTruncationModeGz::GWeight(x) => *x,
            PyTruncationModeGz::ZWeight(x) => *x,
            PyTruncationModeGz::GWeightZWeight(g, _) => *g,
            PyTruncationModeGz::MajoranaWeight(x) => *x,
            PyTruncationModeGz::MajoranaWeightPaired(x) => *x,
            PyTruncationModeGz::MajoranaWeightPairedZThreshold(m, _) => *m,
            PyTruncationModeGz::TotalWeight(x) => *x,
            PyTruncationModeGz::NoTruncation() => 0,
        }
    }

    /// Return both weight thresholds, repeating the primary threshold for single-threshold modes.
    ///
    /// Returns:
    ///     tuple[int, int]: Both weight thresholds. Single-threshold modes repeat their threshold.
    #[getter]
    fn values(&self) -> (u32, u32) {
        match self {
            PyTruncationModeGz::GWeightZWeight(g, k) => (*g, *k),
            PyTruncationModeGz::MajoranaWeightPairedZThreshold(m, z) => (*m, *z),
            other => {
                let v = other.value();
                (v, v)
            }
        }
    }
}

impl PyTruncationModeGz {
    /// Convert this Python value into its Rust representation.
    pub(crate) fn to_inner(self) -> TruncationModeGz {
        match self {
            PyTruncationModeGz::GWeight(x) => TruncationModeGz::GWeight(x),
            PyTruncationModeGz::ZWeight(x) => TruncationModeGz::ZWeight(x),
            PyTruncationModeGz::GWeightZWeight(g, k) => TruncationModeGz::GWeightZWeight(g, k),
            PyTruncationModeGz::MajoranaWeight(x) => TruncationModeGz::MajoranaWeight(x),
            PyTruncationModeGz::MajoranaWeightPaired(x) => {
                TruncationModeGz::MajoranaWeightPaired(x)
            }
            PyTruncationModeGz::MajoranaWeightPairedZThreshold(m, z) => {
                TruncationModeGz::MajoranaWeightPairedZThreshold(m, z)
            }
            PyTruncationModeGz::TotalWeight(x) => TruncationModeGz::TotalWeight(x),
            PyTruncationModeGz::NoTruncation() => TruncationModeGz::NoTruncation,
        }
    }
}

/// Numeric number-basis terms grouped by coefficient type and spin-orbital bit-string word count.
pub(crate) enum AnyNumericTermsGn {
    C64W1(NumericTermsGn<Complex<f64>, 1>),
    C64W2(NumericTermsGn<Complex<f64>, 2>),
    C64W3(NumericTermsGn<Complex<f64>, 3>),
    C64W4(NumericTermsGn<Complex<f64>, 4>),
    F64W1(NumericTermsGn<f64, 1>),
    F64W2(NumericTermsGn<f64, 2>),
    F64W3(NumericTermsGn<f64, 3>),
    F64W4(NumericTermsGn<f64, 4>),
}

impl AnyNumericTermsGn {
    /// Return the number of 64-bit words used for spin-orbital indices.
    pub(crate) fn word_count(&self) -> usize {
        match self {
            AnyNumericTermsGn::C64W1(_t) => 1,
            AnyNumericTermsGn::C64W2(_t) => 2,
            AnyNumericTermsGn::C64W3(_t) => 3,
            AnyNumericTermsGn::C64W4(_t) => 4,
            AnyNumericTermsGn::F64W1(_t) => 1,
            AnyNumericTermsGn::F64W2(_t) => 2,
            AnyNumericTermsGn::F64W3(_t) => 3,
            AnyNumericTermsGn::F64W4(_t) => 4,
        }
    }
    /// Return the stored coefficient type name.
    pub(crate) fn coeff_dtype(&self) -> &'static str {
        match self {
            AnyNumericTermsGn::C64W1(_t) => "c64",
            AnyNumericTermsGn::C64W2(_t) => "c64",
            AnyNumericTermsGn::C64W3(_t) => "c64",
            AnyNumericTermsGn::C64W4(_t) => "c64",
            AnyNumericTermsGn::F64W1(_t) => "f64",
            AnyNumericTermsGn::F64W2(_t) => "f64",
            AnyNumericTermsGn::F64W3(_t) => "f64",
            AnyNumericTermsGn::F64W4(_t) => "f64",
        }
    }
    /// Return the number of spin orbitals in the terms.
    pub(crate) fn n_spin_orbitals(&self) -> usize {
        match self {
            AnyNumericTermsGn::C64W1(t) => t.n_spin_orbitals,
            AnyNumericTermsGn::C64W2(t) => t.n_spin_orbitals,
            AnyNumericTermsGn::C64W3(t) => t.n_spin_orbitals,
            AnyNumericTermsGn::C64W4(t) => t.n_spin_orbitals,
            AnyNumericTermsGn::F64W1(t) => t.n_spin_orbitals,
            AnyNumericTermsGn::F64W2(t) => t.n_spin_orbitals,
            AnyNumericTermsGn::F64W3(t) => t.n_spin_orbitals,
            AnyNumericTermsGn::F64W4(t) => t.n_spin_orbitals,
        }
    }
    /// Count the distinct operator strings.
    pub(crate) fn n_ops(&self) -> usize {
        match self {
            AnyNumericTermsGn::C64W1(t) => t.n_ops(),
            AnyNumericTermsGn::C64W2(t) => t.n_ops(),
            AnyNumericTermsGn::C64W3(t) => t.n_ops(),
            AnyNumericTermsGn::C64W4(t) => t.n_ops(),
            AnyNumericTermsGn::F64W1(t) => t.n_ops(),
            AnyNumericTermsGn::F64W2(t) => t.n_ops(),
            AnyNumericTermsGn::F64W3(t) => t.n_ops(),
            AnyNumericTermsGn::F64W4(t) => t.n_ops(),
        }
    }
    /// Copy all stored operators and coefficients into independent terms.
    pub(crate) fn deep_copy(&self) -> Self {
        match self {
            AnyNumericTermsGn::C64W1(t) => AnyNumericTermsGn::C64W1(t.clone()),
            AnyNumericTermsGn::C64W2(t) => AnyNumericTermsGn::C64W2(t.clone()),
            AnyNumericTermsGn::C64W3(t) => AnyNumericTermsGn::C64W3(t.clone()),
            AnyNumericTermsGn::C64W4(t) => AnyNumericTermsGn::C64W4(t.clone()),
            AnyNumericTermsGn::F64W1(t) => AnyNumericTermsGn::F64W1(t.clone()),
            AnyNumericTermsGn::F64W2(t) => AnyNumericTermsGn::F64W2(t.clone()),
            AnyNumericTermsGn::F64W3(t) => AnyNumericTermsGn::F64W3(t.clone()),
            AnyNumericTermsGn::F64W4(t) => AnyNumericTermsGn::F64W4(t.clone()),
        }
    }
}

/// Opaque handle to G/N-basis terms.
#[pyclass(name = "NumericTermsGn")]
pub struct PyNumericTermsGn(pub(crate) AnyNumericTermsGn);

#[pymethods]
impl PyNumericTermsGn {
    /// Copy numeric operator strings and their coefficients.
    ///
    /// Returns:
    ///     list[tuple[list[Operator], complex]]: Independent term data.
    fn term_data(&self) -> Vec<(Vec<PyOperator>, Complex<f64>)> {
        match &self.0 {
            AnyNumericTermsGn::C64W1(t) => numeric_data(t),
            AnyNumericTermsGn::C64W2(t) => numeric_data(t),
            AnyNumericTermsGn::C64W3(t) => numeric_data(t),
            AnyNumericTermsGn::C64W4(t) => numeric_data(t),
            AnyNumericTermsGn::F64W1(t) => numeric_data(t),
            AnyNumericTermsGn::F64W2(t) => numeric_data(t),
            AnyNumericTermsGn::F64W3(t) => numeric_data(t),
            AnyNumericTermsGn::F64W4(t) => numeric_data(t),
        }
    }

    /// Return formatted operator strings and coefficients.
    ///
    /// Returns:
    ///     list[str]: Terms in the stored basis.
    fn formatted_terms(&self) -> Vec<String> {
        match &self.0 {
            AnyNumericTermsGn::C64W1(t) => numeric_lines(t),
            AnyNumericTermsGn::C64W2(t) => numeric_lines(t),
            AnyNumericTermsGn::C64W3(t) => numeric_lines(t),
            AnyNumericTermsGn::C64W4(t) => numeric_lines(t),
            AnyNumericTermsGn::F64W1(t) => numeric_lines(t),
            AnyNumericTermsGn::F64W2(t) => numeric_lines(t),
            AnyNumericTermsGn::F64W3(t) => numeric_lines(t),
            AnyNumericTermsGn::F64W4(t) => numeric_lines(t),
        }
    }

    /// Count the distinct operator strings.
    ///
    /// Returns:
    ///     int: Number of distinct operator strings.
    fn n_ops(&self) -> usize {
        self.0.n_ops()
    }

    /// Copy all stored operators and coefficients into independent terms.
    ///
    /// Returns:
    ///     NumericTermsGn: Independent terms containing the result.
    fn copy(&self) -> Self {
        PyNumericTermsGn(self.0.deep_copy())
    }

    /// Return the number of spin orbitals in the terms.
    ///
    /// Returns:
    ///     int: Number of spin orbitals.
    #[getter]
    fn n_spin_orbitals(&self) -> usize {
        self.0.n_spin_orbitals()
    }

    /// Return the number of 64-bit words used for spin-orbital indices.
    ///
    /// Returns:
    ///     int: Number of 64-bit words per spin-orbital bit string.
    #[getter]
    fn word_count(&self) -> usize {
        self.0.word_count()
    }

    /// Return the stored coefficient type name.
    ///
    /// Returns:
    ///     str: Stored coefficient type name.
    #[getter]
    fn coeff_dtype(&self) -> &'static str {
        self.0.coeff_dtype()
    }

    /// Return a readable description of this object.
    ///
    /// Returns:
    ///     str: Readable object description.
    fn __repr__(&self) -> String {
        format!(
            "NumericTermsGn({} ops, n_spin_orbitals={}, word_count={}, coeff_dtype={:?})",
            self.n_ops(),
            self.n_spin_orbitals(),
            self.word_count(),
            self.coeff_dtype(),
        )
    }
}

/// Numeric parity-basis terms grouped by coefficient type and spin-orbital bit-string word count.
pub(crate) enum AnyNumericTermsGz {
    C64W1(NumericTermsGz<Complex<f64>, 1>),
    C64W2(NumericTermsGz<Complex<f64>, 2>),
    C64W3(NumericTermsGz<Complex<f64>, 3>),
    C64W4(NumericTermsGz<Complex<f64>, 4>),
    F64W1(NumericTermsGz<f64, 1>),
    F64W2(NumericTermsGz<f64, 2>),
    F64W3(NumericTermsGz<f64, 3>),
    F64W4(NumericTermsGz<f64, 4>),
}

impl AnyNumericTermsGz {
    /// Return the number of 64-bit words used for spin-orbital indices.
    pub(crate) fn word_count(&self) -> usize {
        match self {
            AnyNumericTermsGz::C64W1(_t) => 1,
            AnyNumericTermsGz::C64W2(_t) => 2,
            AnyNumericTermsGz::C64W3(_t) => 3,
            AnyNumericTermsGz::C64W4(_t) => 4,
            AnyNumericTermsGz::F64W1(_t) => 1,
            AnyNumericTermsGz::F64W2(_t) => 2,
            AnyNumericTermsGz::F64W3(_t) => 3,
            AnyNumericTermsGz::F64W4(_t) => 4,
        }
    }
    /// Return the stored coefficient type name.
    pub(crate) fn coeff_dtype(&self) -> &'static str {
        match self {
            AnyNumericTermsGz::C64W1(_t) => "c64",
            AnyNumericTermsGz::C64W2(_t) => "c64",
            AnyNumericTermsGz::C64W3(_t) => "c64",
            AnyNumericTermsGz::C64W4(_t) => "c64",
            AnyNumericTermsGz::F64W1(_t) => "f64",
            AnyNumericTermsGz::F64W2(_t) => "f64",
            AnyNumericTermsGz::F64W3(_t) => "f64",
            AnyNumericTermsGz::F64W4(_t) => "f64",
        }
    }
    /// Return the number of spin orbitals in the terms.
    pub(crate) fn n_spin_orbitals(&self) -> usize {
        match self {
            AnyNumericTermsGz::C64W1(t) => t.n_spin_orbitals,
            AnyNumericTermsGz::C64W2(t) => t.n_spin_orbitals,
            AnyNumericTermsGz::C64W3(t) => t.n_spin_orbitals,
            AnyNumericTermsGz::C64W4(t) => t.n_spin_orbitals,
            AnyNumericTermsGz::F64W1(t) => t.n_spin_orbitals,
            AnyNumericTermsGz::F64W2(t) => t.n_spin_orbitals,
            AnyNumericTermsGz::F64W3(t) => t.n_spin_orbitals,
            AnyNumericTermsGz::F64W4(t) => t.n_spin_orbitals,
        }
    }
    /// Count the distinct operator strings.
    pub(crate) fn n_ops(&self) -> usize {
        match self {
            AnyNumericTermsGz::C64W1(t) => t.n_ops(),
            AnyNumericTermsGz::C64W2(t) => t.n_ops(),
            AnyNumericTermsGz::C64W3(t) => t.n_ops(),
            AnyNumericTermsGz::C64W4(t) => t.n_ops(),
            AnyNumericTermsGz::F64W1(t) => t.n_ops(),
            AnyNumericTermsGz::F64W2(t) => t.n_ops(),
            AnyNumericTermsGz::F64W3(t) => t.n_ops(),
            AnyNumericTermsGz::F64W4(t) => t.n_ops(),
        }
    }
    /// Copy all stored operators and coefficients into independent terms.
    pub(crate) fn deep_copy(&self) -> Self {
        match self {
            AnyNumericTermsGz::C64W1(t) => AnyNumericTermsGz::C64W1(t.clone()),
            AnyNumericTermsGz::C64W2(t) => AnyNumericTermsGz::C64W2(t.clone()),
            AnyNumericTermsGz::C64W3(t) => AnyNumericTermsGz::C64W3(t.clone()),
            AnyNumericTermsGz::C64W4(t) => AnyNumericTermsGz::C64W4(t.clone()),
            AnyNumericTermsGz::F64W1(t) => AnyNumericTermsGz::F64W1(t.clone()),
            AnyNumericTermsGz::F64W2(t) => AnyNumericTermsGz::F64W2(t.clone()),
            AnyNumericTermsGz::F64W3(t) => AnyNumericTermsGz::F64W3(t.clone()),
            AnyNumericTermsGz::F64W4(t) => AnyNumericTermsGz::F64W4(t.clone()),
        }
    }
}

/// Opaque handle to G/Z-basis terms.
#[pyclass(name = "NumericTermsGz")]
pub struct PyNumericTermsGz(pub(crate) AnyNumericTermsGz);

#[pymethods]
impl PyNumericTermsGz {
    /// Copy numeric operator strings and their coefficients.
    ///
    /// Returns:
    ///     list[tuple[list[Operator], complex]]: Independent term data.
    fn term_data(&self) -> Vec<(Vec<PyOperator>, Complex<f64>)> {
        match &self.0 {
            AnyNumericTermsGz::C64W1(t) => numeric_data(t),
            AnyNumericTermsGz::C64W2(t) => numeric_data(t),
            AnyNumericTermsGz::C64W3(t) => numeric_data(t),
            AnyNumericTermsGz::C64W4(t) => numeric_data(t),
            AnyNumericTermsGz::F64W1(t) => numeric_data(t),
            AnyNumericTermsGz::F64W2(t) => numeric_data(t),
            AnyNumericTermsGz::F64W3(t) => numeric_data(t),
            AnyNumericTermsGz::F64W4(t) => numeric_data(t),
        }
    }

    /// Return formatted operator strings and coefficients.
    ///
    /// Returns:
    ///     list[str]: Terms in the stored basis.
    fn formatted_terms(&self) -> Vec<String> {
        match &self.0 {
            AnyNumericTermsGz::C64W1(t) => numeric_lines(t),
            AnyNumericTermsGz::C64W2(t) => numeric_lines(t),
            AnyNumericTermsGz::C64W3(t) => numeric_lines(t),
            AnyNumericTermsGz::C64W4(t) => numeric_lines(t),
            AnyNumericTermsGz::F64W1(t) => numeric_lines(t),
            AnyNumericTermsGz::F64W2(t) => numeric_lines(t),
            AnyNumericTermsGz::F64W3(t) => numeric_lines(t),
            AnyNumericTermsGz::F64W4(t) => numeric_lines(t),
        }
    }

    /// Count the distinct operator strings.
    ///
    /// Returns:
    ///     int: Number of distinct operator strings.
    fn n_ops(&self) -> usize {
        self.0.n_ops()
    }

    /// Copy all stored operators and coefficients into independent terms.
    ///
    /// Returns:
    ///     NumericTermsGz: Independent terms containing the result.
    fn copy(&self) -> Self {
        PyNumericTermsGz(self.0.deep_copy())
    }

    /// Return the number of spin orbitals in the terms.
    ///
    /// Returns:
    ///     int: Number of spin orbitals.
    #[getter]
    fn n_spin_orbitals(&self) -> usize {
        self.0.n_spin_orbitals()
    }

    /// Return the number of 64-bit words used for spin-orbital indices.
    ///
    /// Returns:
    ///     int: Number of 64-bit words per spin-orbital bit string.
    #[getter]
    fn word_count(&self) -> usize {
        self.0.word_count()
    }

    /// Return the stored coefficient type name.
    ///
    /// Returns:
    ///     str: Stored coefficient type name.
    #[getter]
    fn coeff_dtype(&self) -> &'static str {
        self.0.coeff_dtype()
    }

    /// Return a readable description of this object.
    ///
    /// Returns:
    ///     str: Readable object description.
    fn __repr__(&self) -> String {
        format!(
            "NumericTermsGz({} ops, n_spin_orbitals={}, word_count={}, coeff_dtype={:?})",
            self.n_ops(),
            self.n_spin_orbitals(),
            self.word_count(),
            self.coeff_dtype(),
        )
    }
}

/// Symbolic number or parity coefficients with the selected numeric type.
#[derive(Clone)]
pub(super) enum AnySymbolicTermsGnGz {
    GnC64W1(crate::basis::gn::symbolic::SymbolicTermsGn<Complex<f64>, 1>),
    GnC64W2(crate::basis::gn::symbolic::SymbolicTermsGn<Complex<f64>, 2>),
    GnC64W3(crate::basis::gn::symbolic::SymbolicTermsGn<Complex<f64>, 3>),
    GnC64W4(crate::basis::gn::symbolic::SymbolicTermsGn<Complex<f64>, 4>),
    GnF64W1(crate::basis::gn::symbolic::SymbolicTermsGn<f64, 1>),
    GnF64W2(crate::basis::gn::symbolic::SymbolicTermsGn<f64, 2>),
    GnF64W3(crate::basis::gn::symbolic::SymbolicTermsGn<f64, 3>),
    GnF64W4(crate::basis::gn::symbolic::SymbolicTermsGn<f64, 4>),
    GzC64W1(crate::basis::gz::symbolic::SymbolicTermsGz<Complex<f64>, 1>),
    GzC64W2(crate::basis::gz::symbolic::SymbolicTermsGz<Complex<f64>, 2>),
    GzC64W3(crate::basis::gz::symbolic::SymbolicTermsGz<Complex<f64>, 3>),
    GzC64W4(crate::basis::gz::symbolic::SymbolicTermsGz<Complex<f64>, 4>),
    GzF64W1(crate::basis::gz::symbolic::SymbolicTermsGz<f64, 1>),
    GzF64W2(crate::basis::gz::symbolic::SymbolicTermsGz<f64, 2>),
    GzF64W3(crate::basis::gz::symbolic::SymbolicTermsGz<f64, 3>),
    GzF64W4(crate::basis::gz::symbolic::SymbolicTermsGz<f64, 4>),
}

impl AnySymbolicTermsGnGz {
    /// Return the selected number of 64-bit words per spin-orbital index set.
    pub(super) fn word_count(&self) -> usize {
        match self {
            Self::GnC64W1(_) => 1,
            Self::GnC64W2(_) => 2,
            Self::GnC64W3(_) => 3,
            Self::GnC64W4(_) => 4,
            Self::GnF64W1(_) => 1,
            Self::GnF64W2(_) => 2,
            Self::GnF64W3(_) => 3,
            Self::GnF64W4(_) => 4,
            Self::GzC64W1(_) => 1,
            Self::GzC64W2(_) => 2,
            Self::GzC64W3(_) => 3,
            Self::GzC64W4(_) => 4,
            Self::GzF64W1(_) => 1,
            Self::GzF64W2(_) => 2,
            Self::GzF64W3(_) => 3,
            Self::GzF64W4(_) => 4,
        }
    }

    /// Select one concrete symbolic basis and coefficient type at the Python boundary.
    pub(super) fn from_complex(
        data: SymbolicInputGnGz,
        dtype: &str,
        parity: bool,
        n: usize,
    ) -> Self {
        match (
            parity,
            dtype == "c64",
            crate::basis::bit_string_word_count(n).expect("validated spin-orbital count"),
        ) {
            (false, true, 1) => {
                let mut terms = crate::basis::gn::symbolic::SymbolicTermsGn {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gn(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient);
                    }
                }
                terms.remove_zeros();
                Self::GnC64W1(terms)
            }
            (false, true, 2) => {
                let mut terms = crate::basis::gn::symbolic::SymbolicTermsGn {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gn(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient);
                    }
                }
                terms.remove_zeros();
                Self::GnC64W2(terms)
            }
            (false, true, 3) => {
                let mut terms = crate::basis::gn::symbolic::SymbolicTermsGn {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gn(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient);
                    }
                }
                terms.remove_zeros();
                Self::GnC64W3(terms)
            }
            (false, true, 4) => {
                let mut terms = crate::basis::gn::symbolic::SymbolicTermsGn {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gn(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient);
                    }
                }
                terms.remove_zeros();
                Self::GnC64W4(terms)
            }
            (false, false, 1) => {
                let mut terms = crate::basis::gn::symbolic::SymbolicTermsGn {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gn(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient.re);
                    }
                }
                terms.remove_zeros();
                Self::GnF64W1(terms)
            }
            (false, false, 2) => {
                let mut terms = crate::basis::gn::symbolic::SymbolicTermsGn {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gn(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient.re);
                    }
                }
                terms.remove_zeros();
                Self::GnF64W2(terms)
            }
            (false, false, 3) => {
                let mut terms = crate::basis::gn::symbolic::SymbolicTermsGn {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gn(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient.re);
                    }
                }
                terms.remove_zeros();
                Self::GnF64W3(terms)
            }
            (false, false, 4) => {
                let mut terms = crate::basis::gn::symbolic::SymbolicTermsGn {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gn(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient.re);
                    }
                }
                terms.remove_zeros();
                Self::GnF64W4(terms)
            }
            (true, true, 1) => {
                let mut terms = crate::basis::gz::symbolic::SymbolicTermsGz {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gz(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient);
                    }
                }
                terms.remove_zeros();
                Self::GzC64W1(terms)
            }
            (true, true, 2) => {
                let mut terms = crate::basis::gz::symbolic::SymbolicTermsGz {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gz(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient);
                    }
                }
                terms.remove_zeros();
                Self::GzC64W2(terms)
            }
            (true, true, 3) => {
                let mut terms = crate::basis::gz::symbolic::SymbolicTermsGz {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gz(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient);
                    }
                }
                terms.remove_zeros();
                Self::GzC64W3(terms)
            }
            (true, true, 4) => {
                let mut terms = crate::basis::gz::symbolic::SymbolicTermsGz {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gz(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient);
                    }
                }
                terms.remove_zeros();
                Self::GzC64W4(terms)
            }
            (true, false, 1) => {
                let mut terms = crate::basis::gz::symbolic::SymbolicTermsGz {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gz(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient.re);
                    }
                }
                terms.remove_zeros();
                Self::GzF64W1(terms)
            }
            (true, false, 2) => {
                let mut terms = crate::basis::gz::symbolic::SymbolicTermsGz {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gz(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient.re);
                    }
                }
                terms.remove_zeros();
                Self::GzF64W2(terms)
            }
            (true, false, 3) => {
                let mut terms = crate::basis::gz::symbolic::SymbolicTermsGz {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gz(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient.re);
                    }
                }
                terms.remove_zeros();
                Self::GzF64W3(terms)
            }
            (true, false, 4) => {
                let mut terms = crate::basis::gz::symbolic::SymbolicTermsGz {
                    terms: Default::default(),
                    trig: data.trig,
                };
                for (op, pairs) in data.terms {
                    let GnGzString::Gz(op) = op else {
                        unreachable!("validated symbolic basis")
                    };
                    for (leaf, coefficient) in pairs {
                        terms.add(op.resized(), leaf, coefficient.re);
                    }
                }
                terms.remove_zeros();
                Self::GzF64W4(terms)
            }
            _ => unreachable!("validated symbolic word count"),
        }
    }

    /// Count distinct operator strings.
    pub(super) fn n_ops(&self) -> usize {
        match self {
            Self::GnC64W1(terms) => terms.terms.len(),
            Self::GnC64W2(terms) => terms.terms.len(),
            Self::GnC64W3(terms) => terms.terms.len(),
            Self::GnC64W4(terms) => terms.terms.len(),
            Self::GnF64W1(terms) => terms.terms.len(),
            Self::GnF64W2(terms) => terms.terms.len(),
            Self::GnF64W3(terms) => terms.terms.len(),
            Self::GnF64W4(terms) => terms.terms.len(),
            Self::GzC64W1(terms) => terms.terms.len(),
            Self::GzC64W2(terms) => terms.terms.len(),
            Self::GzC64W3(terms) => terms.terms.len(),
            Self::GzC64W4(terms) => terms.terms.len(),
            Self::GzF64W1(terms) => terms.terms.len(),
            Self::GzF64W2(terms) => terms.terms.len(),
            Self::GzF64W3(terms) => terms.terms.len(),
            Self::GzF64W4(terms) => terms.terms.len(),
        }
    }

    /// Count expression coefficients.
    pub(super) fn n_pairs(&self) -> usize {
        match self {
            Self::GnC64W1(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
            Self::GnC64W2(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
            Self::GnC64W3(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
            Self::GnC64W4(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
            Self::GnF64W1(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
            Self::GnF64W2(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
            Self::GnF64W3(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
            Self::GnF64W4(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
            Self::GzC64W1(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
            Self::GzC64W2(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
            Self::GzC64W3(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
            Self::GzC64W4(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
            Self::GzF64W1(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
            Self::GzF64W2(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
            Self::GzF64W3(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
            Self::GzF64W4(terms) => terms.terms.values().map(|pairs| pairs.len()).sum(),
        }
    }

    /// Evaluate expressions and convert keys for Python basis conversion.
    pub(super) fn evaluate(
        &self,
        parameters: &[f64],
    ) -> Result<Vec<(GnGzString, Complex<f64>)>, &'static str> {
        match self {
            Self::GnC64W1(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gn(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
            Self::GnC64W2(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gn(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
            Self::GnC64W3(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gn(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
            Self::GnC64W4(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gn(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
            Self::GnF64W1(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gn(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
            Self::GnF64W2(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gn(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
            Self::GnF64W3(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gn(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
            Self::GnF64W4(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gn(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
            Self::GzC64W1(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gz(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
            Self::GzC64W2(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gz(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
            Self::GzC64W3(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gz(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
            Self::GzC64W4(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gz(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
            Self::GzF64W1(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gz(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
            Self::GzF64W2(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gz(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
            Self::GzF64W3(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gz(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
            Self::GzF64W4(terms) => terms.evaluate(parameters).map(|terms| {
                terms
                    .into_iter()
                    .map(|(op, coefficient)| {
                        (GnGzString::Gz(op.resized()), coefficient.to_complex())
                    })
                    .collect()
            }),
        }
    }

    /// Copy expressions into coefficient-independent conversion data.
    pub(super) fn source(&self, parity: bool) -> SymbolicSource {
        match self {
            Self::GnC64W1(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gn(op.resized()))
            }
            Self::GnC64W2(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gn(op.resized()))
            }
            Self::GnC64W3(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gn(op.resized()))
            }
            Self::GnC64W4(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gn(op.resized()))
            }
            Self::GnF64W1(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gn(op.resized()))
            }
            Self::GnF64W2(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gn(op.resized()))
            }
            Self::GnF64W3(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gn(op.resized()))
            }
            Self::GnF64W4(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gn(op.resized()))
            }
            Self::GzC64W1(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gz(op.resized()))
            }
            Self::GzC64W2(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gz(op.resized()))
            }
            Self::GzC64W3(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gz(op.resized()))
            }
            Self::GzC64W4(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gz(op.resized()))
            }
            Self::GzF64W1(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gz(op.resized()))
            }
            Self::GzF64W2(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gz(op.resized()))
            }
            Self::GzF64W3(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gz(op.resized()))
            }
            Self::GzF64W4(terms) => {
                symbolic_source_gn_gz(terms, parity, |op| GnGzString::Gz(op.resized()))
            }
        }
    }
}

/// Native symbolic terms with one G operator and number or parity indices.
#[pyclass(name = "SymbolicTermsGnGz", skip_from_py_object)]
#[derive(Clone)]
pub(crate) struct PySymbolicTermsGnGz {
    pub(super) data: AnySymbolicTermsGnGz,
    pub(super) parity: bool,
    pub(super) n: usize,
    pub(super) dtype: String,
}

#[pymethods]
impl PySymbolicTermsGnGz {
    /// Return the number of 64-bit words in each spin-orbital index set.
    ///
    /// Returns:
    ///     int: Selected word count from 1 through 4.
    #[getter]
    fn word_count(&self) -> usize {
        self.data.word_count()
    }

    /// Copy symbolic operator strings and their expression data.
    ///
    /// Returns:
    ///     list: Independent operator strings and coefficient and trig-function pairs.
    fn term_data(&self) -> Vec<SymbolicTermData> {
        match &self.data {
            AnySymbolicTermsGnGz::GnC64W1(t) => symbolic_data(t),
            AnySymbolicTermsGnGz::GnC64W2(t) => symbolic_data(t),
            AnySymbolicTermsGnGz::GnC64W3(t) => symbolic_data(t),
            AnySymbolicTermsGnGz::GnC64W4(t) => symbolic_data(t),
            AnySymbolicTermsGnGz::GnF64W1(t) => symbolic_data(t),
            AnySymbolicTermsGnGz::GnF64W2(t) => symbolic_data(t),
            AnySymbolicTermsGnGz::GnF64W3(t) => symbolic_data(t),
            AnySymbolicTermsGnGz::GnF64W4(t) => symbolic_data(t),
            AnySymbolicTermsGnGz::GzC64W1(t) => symbolic_data(t),
            AnySymbolicTermsGnGz::GzC64W2(t) => symbolic_data(t),
            AnySymbolicTermsGnGz::GzC64W3(t) => symbolic_data(t),
            AnySymbolicTermsGnGz::GzC64W4(t) => symbolic_data(t),
            AnySymbolicTermsGnGz::GzF64W1(t) => symbolic_data(t),
            AnySymbolicTermsGnGz::GzF64W2(t) => symbolic_data(t),
            AnySymbolicTermsGnGz::GzF64W3(t) => symbolic_data(t),
            AnySymbolicTermsGnGz::GzF64W4(t) => symbolic_data(t),
        }
    }

    /// Return formatted operator strings and trig expressions.
    ///
    /// Returns:
    ///     list[str]: Terms in the stored basis.
    fn formatted_terms(&self) -> Vec<String> {
        match &self.data {
            AnySymbolicTermsGnGz::GnC64W1(t) => symbolic_lines(t),
            AnySymbolicTermsGnGz::GnC64W2(t) => symbolic_lines(t),
            AnySymbolicTermsGnGz::GnC64W3(t) => symbolic_lines(t),
            AnySymbolicTermsGnGz::GnC64W4(t) => symbolic_lines(t),
            AnySymbolicTermsGnGz::GnF64W1(t) => symbolic_lines(t),
            AnySymbolicTermsGnGz::GnF64W2(t) => symbolic_lines(t),
            AnySymbolicTermsGnGz::GnF64W3(t) => symbolic_lines(t),
            AnySymbolicTermsGnGz::GnF64W4(t) => symbolic_lines(t),
            AnySymbolicTermsGnGz::GzC64W1(t) => symbolic_lines(t),
            AnySymbolicTermsGnGz::GzC64W2(t) => symbolic_lines(t),
            AnySymbolicTermsGnGz::GzC64W3(t) => symbolic_lines(t),
            AnySymbolicTermsGnGz::GzC64W4(t) => symbolic_lines(t),
            AnySymbolicTermsGnGz::GzF64W1(t) => symbolic_lines(t),
            AnySymbolicTermsGnGz::GzF64W2(t) => symbolic_lines(t),
            AnySymbolicTermsGnGz::GzF64W3(t) => symbolic_lines(t),
            AnySymbolicTermsGnGz::GzF64W4(t) => symbolic_lines(t),
        }
    }

    /// Count distinct operator strings.
    ///
    /// Returns:
    ///     int: Number of operators with nonzero expression coefficients.
    fn n_ops(&self) -> usize {
        self.data.n_ops()
    }

    /// Count coefficient and expression pairs.
    ///
    /// Returns:
    ///     int: Number of stored expression coefficients.
    fn n_pairs(&self) -> usize {
        self.data.n_pairs()
    }

    /// Copy the operators, coefficients, and shared trig expressions.
    ///
    /// Returns:
    ///     SymbolicTermsGnGz: Independent terms.
    fn copy(&self) -> Self {
        self.clone()
    }

    /// Evaluate all trig expressions in the stored basis.
    ///
    /// Args:
    ///     parameters (list[float]): Finite angles in radians indexed by parameter number.
    ///
    /// Returns:
    ///     object: Numeric number or parity terms with the same coefficient type.
    ///
    /// Raises:
    ///     ValueError: A required angle is missing or nonfinite.
    fn evaluate(&self, py: Python<'_>, parameters: Vec<f64>) -> PyResult<Py<PyAny>> {
        let terms = self
            .data
            .evaluate(&parameters)
            .map_err(PyValueError::new_err)?;
        let raw = terms
            .into_iter()
            .map(|(op, coeff)| source_gn_gz(op, coeff))
            .collect::<Vec<_>>();
        target_gn_gz(
            py,
            &raw,
            self.parity,
            if self.parity { Basis::GZ } else { Basis::GN },
            self.n,
            &self.dtype,
        )
    }

    /// Propagate with the native number or parity kernel and save trig expressions.
    ///
    /// Args:
    ///     exc (Operator): Nonempty G operator with creation indices in lower and annihilation indices in upper.
    ///         Both index lists must have the same length, contain unique indices, and be disjoint.
    ///         Indices must lie within the terms' number of spin orbitals. The relative sign may be +1 or -1.
    ///     param_idx (int): Angle parameter index from 0 through 16383.
    ///     coeff_truncation (CoefficientTruncationMode): Truncate each new expression contribution
    ///         using its numeric prefactor and output operator weights, without evaluating angles.
    ///     doom_mode (DoomMode): Off, Dooming, or CIDooming.
    ///     future_generators (list[Operator] or None): Remaining G operators with sign=-1 in Heisenberg propagation order.
    ///         If None, omit future-generator data. Required when dooming is enabled.
    ///     occupied_orbitals (list[int] or None): Occupied reference spin orbitals.
    ///         If None, omit reference occupations. Required for dooming or reference-dependent weight truncation.
    ///     ci_space (CiSpace or None): Reachability context for CIDooming.
    ///         If None, omit CI data. Required for CI dooming modes.
    ///     gn_truncation (TruncationModeGn): Number-basis weight truncation.
    ///     gz_truncation (TruncationModeGz): Parity-basis weight truncation.
    ///
    ///     imaginary_time (bool): Apply imaginary-time propagation. Defaults to False.
    ///
    /// Raises:
    ///     ValueError: Parameters or reachability data are inconsistent, or real coefficients
    ///         cannot represent a resulting imaginary propagation branch.
    #[pyo3(signature=(exc, param_idx, coeff_truncation, doom_mode, future_generators, occupied_orbitals, ci_space, gn_truncation, gz_truncation, *, imaginary_time=false))]
    fn propagate(
        &mut self,
        exc: &PyOperator,
        param_idx: u16,
        coeff_truncation: CoefficientTruncationMode,
        doom_mode: DoomMode,
        future_generators: Option<Vec<PyOperator>>,
        occupied_orbitals: Option<Vec<i64>>,
        ci_space: Option<Bound<'_, PyCiSpace>>,
        gn_truncation: PyTruncationModeGn,
        gz_truncation: PyTruncationModeGz,
        imaginary_time: bool,
    ) -> PyResult<()> {
        let evolution_mode = crate::python::modes::evolution_mode(imaginary_time, doom_mode, None)?;
        let coeff_truncation = crate::python::modes::validate_coeff_truncation(coeff_truncation)?;
        if !self.parity && gn_truncation.needs_occupied() && occupied_orbitals.is_none() {
            return Err(PyValueError::new_err(
                "number weight on unoccupied reference spin orbitals requires occupied_orbitals",
            ));
        }
        if param_idx > 16383 {
            return Err(PyValueError::new_err(
                "parameter index must be between zero and 16383",
            ));
        }
        if doom_mode == DoomMode::CIDoomingCoeff {
            return Err(PyValueError::new_err(
                "symbolic propagation does not accept CIDoomingCoeff",
            ));
        }
        if doom_mode != DoomMode::Off
            && (future_generators.is_none() || occupied_orbitals.is_none())
        {
            return Err(PyValueError::new_err(
                "dooming requires future_generators and occupied_orbitals",
            ));
        }
        let context = ci_space.as_ref().map(|space| space.borrow());
        crate::python::ci::validate_word_count(
            context.as_ref().map(|space| &space.0),
            crate::basis::bit_string_word_count(self.n).expect("validated spin-orbital count"),
            doom_mode,
        )?;
        let occupied = occupied_orbitals.unwrap_or_default();
        /// Encode `exc` and `future` within `n_spin_orbitals` at the selected word count.
        /// Validate `occupied` and `context` for `doom`, then call `propagate` with the typed inputs.
        fn run<'a, const W: usize>(
            exc: &PyOperator,
            n_spin_orbitals: usize,
            future: &[PyOperator],
            occupied: &[i64],
            context: Option<&'a crate::python::types::AnyCiSpace>,
            doom: DoomMode,
            propagate: impl FnOnce(
                crate::operator::GOperator<SpinOrbitalBitString<W>>,
                &[crate::operator::GOperator<SpinOrbitalBitString<W>>],
                Option<crate::ci::space::CiView<'a, W>>,
            ) -> Result<(), &'static str>,
        ) -> PyResult<()> {
            // Encode excitation and future generators directly at the selected word count.
            let excitation = crate::python::ci::encode_excitation::<W>(exc, n_spin_orbitals)?;
            let future = crate::python::ci::encode_generators::<W>(future, n_spin_orbitals)?;
            let ci = crate::python::ci::validate_context::<W>(
                context.and_then(|space| space.get::<W>()),
                &excitation,
                None,
                doom,
                Some(&future),
                Some(occupied),
            )?;

            // Pass validated inputs to the selected basis procedure.
            propagate(excitation, &future, ci).map_err(PyValueError::new_err)
        }
        match &mut self.data {
            AnySymbolicTermsGnGz::GnC64W1(data) => run::<1>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gn::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gn_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
            AnySymbolicTermsGnGz::GnC64W2(data) => run::<2>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gn::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gn_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
            AnySymbolicTermsGnGz::GnC64W3(data) => run::<3>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gn::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gn_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
            AnySymbolicTermsGnGz::GnC64W4(data) => run::<4>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gn::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gn_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
            AnySymbolicTermsGnGz::GnF64W1(data) => run::<1>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gn::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gn_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
            AnySymbolicTermsGnGz::GnF64W2(data) => run::<2>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gn::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gn_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
            AnySymbolicTermsGnGz::GnF64W3(data) => run::<3>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gn::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gn_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
            AnySymbolicTermsGnGz::GnF64W4(data) => run::<4>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gn::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gn_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
            AnySymbolicTermsGnGz::GzC64W1(data) => run::<1>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gz::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gz_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
            AnySymbolicTermsGnGz::GzC64W2(data) => run::<2>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gz::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gz_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
            AnySymbolicTermsGnGz::GzC64W3(data) => run::<3>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gz::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gz_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
            AnySymbolicTermsGnGz::GzC64W4(data) => run::<4>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gz::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gz_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
            AnySymbolicTermsGnGz::GzF64W1(data) => run::<1>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gz::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gz_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
            AnySymbolicTermsGnGz::GzF64W2(data) => run::<2>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gz::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gz_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
            AnySymbolicTermsGnGz::GzF64W3(data) => run::<3>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gz::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gz_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
            AnySymbolicTermsGnGz::GzF64W4(data) => run::<4>(
                exc,
                self.n,
                future_generators.as_deref().unwrap_or_default(),
                &occupied,
                context.as_ref().map(|space| &space.0),
                doom_mode,
                |excitation, future, ci| {
                    crate::basis::gz::symbolic::propagate_terms_through_exc(
                        data,
                        excitation,
                        param_idx,
                        coeff_truncation,
                        Some(future),
                        Some(&occupied),
                        ci,
                        doom_mode,
                        gz_truncation.to_inner(),
                        evolution_mode,
                    )
                },
            ),
        }
    }
}

#[cfg(test)]
#[path = "tests/types_gn_gz.rs"]
mod tests;

/// Python-ready symbolic operator string and expression data.
type SymbolicTermData = (
    Vec<PyOperator>,
    Vec<(Complex<f64>, Vec<crate::python::types::PyTrigFunction>)>,
);

/// Copy numeric operator strings and coefficients.
fn numeric_data<Op: DisplayOperatorString, C: Coeff>(
    terms: &crate::hash_partition::HashPartitionedTerms<Op, C>,
) -> Vec<(Vec<PyOperator>, Complex<f64>)> {
    terms
        .hash_partitions
        .iter()
        .flat_map(|p| p.iter())
        .map(|(op, c)| (op.operators(), c.to_complex()))
        .collect()
}

/// Copy symbolic operator strings and trig expressions.
fn symbolic_data<Op: Copy + Eq + std::hash::Hash + DisplayOperatorString, C: Coeff>(
    terms: &crate::symbolic_expressions::SymbolicTerms<Op, C>,
) -> Vec<SymbolicTermData> {
    terms
        .terms
        .iter()
        .map(|(op, pairs)| {
            let expressions = pairs
                .iter()
                .map(|(leaf, c)| {
                    let trig = terms
                        .trig
                        .materialize(*leaf)
                        .iter()
                        .map(|f| crate::python::types::PyTrigFunction {
                            kind: format!("{:?}", f.kind()),
                            idx: f.param(),
                            imaginary_time: terms.trig.parameter_mode(f.param())
                                == crate::trig::EvolutionMode::ImaginaryTime,
                        })
                        .collect();
                    (c.to_complex(), trig)
                })
                .collect();
            (op.operators(), expressions)
        })
        .collect()
}
