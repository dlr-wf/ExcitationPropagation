//! Python types for GC numeric and symbolic terms, CI data, and truncation.

use crate::basis::gc_term_tables::NumericTermGc;
use crate::basis::gc_term_tables::NumericTermsGc;
use crate::basis::gc_term_tables::SymbolicTermsGc;
use crate::basis::gc_truncation::TruncationModeGc;
use crate::coefficient::Coeff;
use crate::python::types::PyOperator;
use crate::python::types::PyStats;
use crate::python::types::PyTrigFunction;
use crate::python::types::format_symbolic_coefficient;
use crate::trig::TrigFunction;
use crate::trig::TrigKind;
use num_complex::Complex;
use pyo3::prelude::*;
use std::collections::HashMap;

/// Truncation settings for propagation in the Ternary and Quinary GC bases.
#[pyclass(name = "TruncationModeGc", eq, from_py_object)]
#[derive(Clone, Copy, PartialEq)]
pub enum PyTruncationModeGc {
    /// Truncate terms when the summed index count of all G operators in the string exceeds the selected threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    GWeight(usize),
    /// Truncate terms when the summed index count of all C operators in the string exceeds the selected threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    CWeight(usize),
    /// Truncate terms when the total G and C index count exceeds the selected threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    TotalWeight(usize),
    /// Truncate terms with a G operator when G weight plus twice the C weight exceeds the threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    MajoranaWeightPaired(usize),
    /// Keep terms without structural weight truncation.
    NoTruncation(),
    /// Truncate terms with a G operator when total G and C weight exceeds the selected threshold.
    ///
    /// Args:
    ///     _0 (int): Nonnegative weight threshold.
    TotalWeightPaired(usize),
}

/// Check that a C operator matches the reference occupations in one of its 2 occupation patterns.
/// One index set must be fully occupied in `occupied_orbitals` while the other is fully unoccupied.
pub(crate) fn c_operator_matches_occupation(
    lower: impl Iterator<Item = usize> + Clone,
    upper: impl Iterator<Item = usize> + Clone,
    occupied_orbitals: &[u16],
) -> bool {
    let occupied = |i: usize| occupied_orbitals.contains(&(i as u16));
    let compat_o_v = lower.clone().all(occupied) && upper.clone().all(|i| !occupied(i));
    let compat_v_o = upper.clone().all(occupied) && lower.clone().all(|i| !occupied(i));
    compat_o_v || compat_v_o
}

#[pymethods]
impl PyTruncationModeGc {
    /// Return the selected mode name.
    ///
    /// Returns:
    ///     str: Selected basis or mode name.
    #[getter]
    pub(crate) fn name(&self) -> &str {
        match self {
            PyTruncationModeGc::GWeight(_) => "GWeight",
            PyTruncationModeGc::CWeight(_) => "CWeight",
            PyTruncationModeGc::TotalWeight(_) => "TotalWeight",
            PyTruncationModeGc::MajoranaWeightPaired(_) => "MajoranaWeightPaired",
            PyTruncationModeGc::NoTruncation() => "NoTruncation",
            PyTruncationModeGc::TotalWeightPaired(_) => "TotalWeightPaired",
        }
    }

    /// Return the primary weight threshold for this mode.
    ///
    /// Returns:
    ///     int: Primary weight threshold, or 0 when no threshold is set.
    #[getter]
    fn value(&self) -> usize {
        match self {
            PyTruncationModeGc::GWeight(x) => *x,
            PyTruncationModeGc::CWeight(x) => *x,
            PyTruncationModeGc::TotalWeight(x) => *x,
            PyTruncationModeGc::MajoranaWeightPaired(x) => *x,
            PyTruncationModeGc::NoTruncation() => 0,
            PyTruncationModeGc::TotalWeightPaired(x) => *x,
        }
    }
}

impl PyTruncationModeGc {
    /// Convert this Python value into its Rust representation.
    pub(crate) fn to_inner(self) -> crate::basis::gc_truncation::TruncationModeGc {
        match self {
            PyTruncationModeGc::GWeight(x) => TruncationModeGc::GWeight(x as u32),
            PyTruncationModeGc::CWeight(x) => TruncationModeGc::CWeight(x as u32),
            PyTruncationModeGc::TotalWeight(x) => TruncationModeGc::TotalWeight(x as u32),
            PyTruncationModeGc::MajoranaWeightPaired(x) => {
                TruncationModeGc::MajoranaWeightPaired(x as u32)
            }
            PyTruncationModeGc::NoTruncation() => TruncationModeGc::NoTruncation,
            PyTruncationModeGc::TotalWeightPaired(x) => {
                TruncationModeGc::TotalWeightPaired(x as u32)
            }
        }
    }
}

pub(crate) enum AnyNumericTermsGc {
    C64W1(NumericTermsGc<Complex<f64>, 1>),
    C64W2(NumericTermsGc<Complex<f64>, 2>),
    C64W3(NumericTermsGc<Complex<f64>, 3>),
    C64W4(NumericTermsGc<Complex<f64>, 4>),
    F64W1(NumericTermsGc<f64, 1>),
    F64W2(NumericTermsGc<f64, 2>),
    F64W3(NumericTermsGc<f64, 3>),
    F64W4(NumericTermsGc<f64, 4>),
    F32W1(NumericTermsGc<f32, 1>),
    F32W2(NumericTermsGc<f32, 2>),
    F32W3(NumericTermsGc<f32, 3>),
    F32W4(NumericTermsGc<f32, 4>),
}

impl AnyNumericTermsGc {
    /// Return the number of 64-bit words in each spin-orbital index set.
    pub(crate) fn word_count(&self) -> usize {
        match self {
            Self::C64W1(_) => 1,
            Self::C64W2(_) => 2,
            Self::C64W3(_) => 3,
            Self::C64W4(_) => 4,
            Self::F64W1(_) => 1,
            Self::F64W2(_) => 2,
            Self::F64W3(_) => 3,
            Self::F64W4(_) => 4,
            Self::F32W1(_) => 1,
            Self::F32W2(_) => 2,
            Self::F32W3(_) => 3,
            Self::F32W4(_) => 4,
        }
    }
}

/// Opaque handle to numeric GC propagation terms.
#[pyclass(name = "NumericTermsGc")]
pub struct PyNumericTermsGc(pub(crate) AnyNumericTermsGc);

#[pymethods]
impl PyNumericTermsGc {
    /// Return the number of 64-bit words in each spin-orbital index set.
    ///
    /// Returns:
    ///     int: Selected word count from 1 through 4.
    #[getter]
    fn word_count(&self) -> usize {
        self.0.word_count()
    }

    /// Copy numeric terms as operator strings and coefficients.
    ///
    /// Returns:
    ///     list[tuple[list[Operator], complex]]: Independent term data.
    fn term_data(&self) -> Vec<(Vec<PyOperator>, Complex<f64>)> {
        match &self.0 {
            AnyNumericTermsGc::C64W1(t) => numeric_term_data(t),
            AnyNumericTermsGc::C64W2(t) => numeric_term_data(t),
            AnyNumericTermsGc::C64W3(t) => numeric_term_data(t),
            AnyNumericTermsGc::C64W4(t) => numeric_term_data(t),
            AnyNumericTermsGc::F64W1(t) => numeric_term_data(t),
            AnyNumericTermsGc::F64W2(t) => numeric_term_data(t),
            AnyNumericTermsGc::F64W3(t) => numeric_term_data(t),
            AnyNumericTermsGc::F64W4(t) => numeric_term_data(t),
            AnyNumericTermsGc::F32W1(t) => numeric_term_data(t),
            AnyNumericTermsGc::F32W2(t) => numeric_term_data(t),
            AnyNumericTermsGc::F32W3(t) => numeric_term_data(t),
            AnyNumericTermsGc::F32W4(t) => numeric_term_data(t),
        }
    }

    /// Count the distinct operator strings.
    ///
    /// Returns:
    ///     int: Number of distinct operator strings.
    fn n_ops(&self) -> usize {
        match &self.0 {
            crate::python::types_gc::AnyNumericTermsGc::C64W1(t) => t.n_ops(),
            crate::python::types_gc::AnyNumericTermsGc::C64W2(t) => t.n_ops(),
            crate::python::types_gc::AnyNumericTermsGc::C64W3(t) => t.n_ops(),
            crate::python::types_gc::AnyNumericTermsGc::C64W4(t) => t.n_ops(),
            crate::python::types_gc::AnyNumericTermsGc::F64W1(t) => t.n_ops(),
            crate::python::types_gc::AnyNumericTermsGc::F64W2(t) => t.n_ops(),
            crate::python::types_gc::AnyNumericTermsGc::F64W3(t) => t.n_ops(),
            crate::python::types_gc::AnyNumericTermsGc::F64W4(t) => t.n_ops(),
            crate::python::types_gc::AnyNumericTermsGc::F32W1(t) => t.n_ops(),
            crate::python::types_gc::AnyNumericTermsGc::F32W2(t) => t.n_ops(),
            crate::python::types_gc::AnyNumericTermsGc::F32W3(t) => t.n_ops(),
            crate::python::types_gc::AnyNumericTermsGc::F32W4(t) => t.n_ops(),
        }
    }

    /// Return a readable description of this object.
    ///
    /// Returns:
    ///     str: Readable object description.
    fn __repr__(&self) -> String {
        format!("NumericTermsGc({} ops)", self.n_ops())
    }

    /// Copy all stored operators and coefficients into independent terms.
    ///
    /// Returns:
    ///     NumericTermsGc: Independent terms containing the result.
    fn copy(&self) -> PyNumericTermsGc {
        PyNumericTermsGc(match &self.0 {
            AnyNumericTermsGc::C64W1(t) => AnyNumericTermsGc::C64W1(t.clone()),
            AnyNumericTermsGc::C64W2(t) => AnyNumericTermsGc::C64W2(t.clone()),
            AnyNumericTermsGc::C64W3(t) => AnyNumericTermsGc::C64W3(t.clone()),
            AnyNumericTermsGc::C64W4(t) => AnyNumericTermsGc::C64W4(t.clone()),
            AnyNumericTermsGc::F64W1(t) => AnyNumericTermsGc::F64W1(t.clone()),
            AnyNumericTermsGc::F64W2(t) => AnyNumericTermsGc::F64W2(t.clone()),
            AnyNumericTermsGc::F64W3(t) => AnyNumericTermsGc::F64W3(t.clone()),
            AnyNumericTermsGc::F64W4(t) => AnyNumericTermsGc::F64W4(t.clone()),
            AnyNumericTermsGc::F32W1(t) => AnyNumericTermsGc::F32W1(t.clone()),
            AnyNumericTermsGc::F32W2(t) => AnyNumericTermsGc::F32W2(t.clone()),
            AnyNumericTermsGc::F32W3(t) => AnyNumericTermsGc::F32W3(t.clone()),
            AnyNumericTermsGc::F32W4(t) => AnyNumericTermsGc::F32W4(t.clone()),
        })
    }

    /// Print the stored term at idx.
    ///
    /// Args:
    ///     idx (int): Zero-based stored term index.
    fn print_term(&self, idx: usize) {
        // Check the requested term index before printing the single-term range.
        let n = self.n_ops();
        if idx >= n {
            println!("index {} out of range (n_ops = {})", idx, n);
            return;
        }
        self.print_terms(idx, idx + 1);
    }

    /// Print stored terms in the half-open range start..end.
    ///
    /// Args:
    ///     start (int): Inclusive zero-based term index.
    ///     end (int): Exclusive zero-based term index.
    fn print_terms(&self, start: usize, end: usize) {
        match &self.0 {
            crate::python::types_gc::AnyNumericTermsGc::C64W1(t) => {
                let end = end.min(t.n_ops());
                for term in t.all_terms().take(end).skip(start) {
                    print!("{}", format_term_numeric(&term));
                }
            }
            crate::python::types_gc::AnyNumericTermsGc::C64W2(t) => {
                let end = end.min(t.n_ops());
                for term in t.all_terms().take(end).skip(start) {
                    print!("{}", format_term_numeric(&term));
                }
            }
            crate::python::types_gc::AnyNumericTermsGc::C64W3(t) => {
                let end = end.min(t.n_ops());
                for term in t.all_terms().take(end).skip(start) {
                    print!("{}", format_term_numeric(&term));
                }
            }
            crate::python::types_gc::AnyNumericTermsGc::C64W4(t) => {
                let end = end.min(t.n_ops());
                for term in t.all_terms().take(end).skip(start) {
                    print!("{}", format_term_numeric(&term));
                }
            }
            crate::python::types_gc::AnyNumericTermsGc::F64W1(t) => {
                let end = end.min(t.n_ops());
                for term in t.all_terms().take(end).skip(start) {
                    print!("{}", format_term_numeric(&term));
                }
            }
            crate::python::types_gc::AnyNumericTermsGc::F64W2(t) => {
                let end = end.min(t.n_ops());
                for term in t.all_terms().take(end).skip(start) {
                    print!("{}", format_term_numeric(&term));
                }
            }
            crate::python::types_gc::AnyNumericTermsGc::F64W3(t) => {
                let end = end.min(t.n_ops());
                for term in t.all_terms().take(end).skip(start) {
                    print!("{}", format_term_numeric(&term));
                }
            }
            crate::python::types_gc::AnyNumericTermsGc::F64W4(t) => {
                let end = end.min(t.n_ops());
                for term in t.all_terms().take(end).skip(start) {
                    print!("{}", format_term_numeric(&term));
                }
            }
            crate::python::types_gc::AnyNumericTermsGc::F32W1(t) => {
                let end = end.min(t.n_ops());
                for term in t.all_terms().take(end).skip(start) {
                    print!("{}", format_term_numeric(&term));
                }
            }
            crate::python::types_gc::AnyNumericTermsGc::F32W2(t) => {
                let end = end.min(t.n_ops());
                for term in t.all_terms().take(end).skip(start) {
                    print!("{}", format_term_numeric(&term));
                }
            }
            crate::python::types_gc::AnyNumericTermsGc::F32W3(t) => {
                let end = end.min(t.n_ops());
                for term in t.all_terms().take(end).skip(start) {
                    print!("{}", format_term_numeric(&term));
                }
            }
            crate::python::types_gc::AnyNumericTermsGc::F32W4(t) => {
                let end = end.min(t.n_ops());
                for term in t.all_terms().take(end).skip(start) {
                    print!("{}", format_term_numeric(&term));
                }
            }
        }
    }

    /// Print all stored terms.
    fn print_all_terms(&self) {
        self.print_terms(0, self.n_ops());
    }
}

/// Runtime-tagged propagation terms: the stored coefficient type (`Complex<f64>`, `f64`, or `f32`)
/// is chosen at `from_integrals_gc` time and carried in this enum so the Python boundary can dispatch
/// each call to the right monomorphization.
pub(crate) enum AnySymbolicTermsGc {
    C64W1(SymbolicTermsGc<Complex<f64>, 1>),
    C64W2(SymbolicTermsGc<Complex<f64>, 2>),
    C64W3(SymbolicTermsGc<Complex<f64>, 3>),
    C64W4(SymbolicTermsGc<Complex<f64>, 4>),
    F64W1(SymbolicTermsGc<f64, 1>),
    F64W2(SymbolicTermsGc<f64, 2>),
    F64W3(SymbolicTermsGc<f64, 3>),
    F64W4(SymbolicTermsGc<f64, 4>),
    F32W1(SymbolicTermsGc<f32, 1>),
    F32W2(SymbolicTermsGc<f32, 2>),
    F32W3(SymbolicTermsGc<f32, 3>),
    F32W4(SymbolicTermsGc<f32, 4>),
}

/// One term in the merged propagation result, exposed to Python.
impl AnySymbolicTermsGc {
    /// Return the number of 64-bit words in each spin-orbital index set.
    pub(crate) fn word_count(&self) -> usize {
        match self {
            Self::C64W1(_) => 1,
            Self::C64W2(_) => 2,
            Self::C64W3(_) => 3,
            Self::C64W4(_) => 4,
            Self::F64W1(_) => 1,
            Self::F64W2(_) => 2,
            Self::F64W3(_) => 3,
            Self::F64W4(_) => 4,
            Self::F32W1(_) => 1,
            Self::F32W2(_) => 2,
            Self::F32W3(_) => 3,
            Self::F32W4(_) => 4,
        }
    }
}

#[pyclass(name = "SymbolicTermGc", skip_from_py_object)]
#[derive(Clone)]
pub struct PySymbolicTermGc {
    /// list[Operator]: Operators forming this term's operator string.
    #[pyo3(get)]
    pub ops: Vec<PyOperator>,
    /// list[complex]: Prefactors for the matching entries in trig_strs.
    #[pyo3(get)]
    pub coeffs: Vec<Complex<f64>>,
    /// list[list[TrigFunction]]: Trig expressions multiplied by the matching prefactors.
    #[pyo3(get)]
    pub trig_strs: Vec<Vec<PyTrigFunction>>,
}

#[pymethods]
impl PySymbolicTermGc {
    /// Return a readable description of this object.
    ///
    /// Returns:
    ///     str: Readable object description.
    fn __repr__(&self) -> String {
        format!(
            "SymbolicTermGc({} ops, {} coeff-trig pairs)",
            self.ops.len(),
            self.coeffs.len()
        )
    }

    /// Count occurrences of each trig_function kind across all (coeff, trig_str) pairs.
    ///
    /// Returns:
    ///     dict[str, int]: Counts of trig_functions by kind.
    fn n_trig_functions(&self) -> HashMap<String, usize> {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for trig_str in &self.trig_strs {
            for f in trig_str {
                *counts.entry(f.kind.clone()).or_insert(0) += 1;
            }
        }
        counts
    }
}

/// Opaque handle to the merged propagation terms (Structure-of-Arrays).
#[pyclass(name = "SymbolicTermsGc")]
pub struct PySymbolicTermsGc(pub(crate) AnySymbolicTermsGc);

#[pymethods]
impl PySymbolicTermsGc {
    /// Return the number of 64-bit words in each spin-orbital index set.
    ///
    /// Returns:
    ///     int: Selected word count from 1 through 4.
    #[getter]
    fn word_count(&self) -> usize {
        self.0.word_count()
    }

    /// Count the distinct operator strings.
    ///
    /// Returns:
    ///     int: Number of distinct operator strings.
    fn n_ops(&self) -> usize {
        match &self.0 {
            crate::python::types_gc::AnySymbolicTermsGc::C64W1(t) => t.n_ops(),
            crate::python::types_gc::AnySymbolicTermsGc::C64W2(t) => t.n_ops(),
            crate::python::types_gc::AnySymbolicTermsGc::C64W3(t) => t.n_ops(),
            crate::python::types_gc::AnySymbolicTermsGc::C64W4(t) => t.n_ops(),
            crate::python::types_gc::AnySymbolicTermsGc::F64W1(t) => t.n_ops(),
            crate::python::types_gc::AnySymbolicTermsGc::F64W2(t) => t.n_ops(),
            crate::python::types_gc::AnySymbolicTermsGc::F64W3(t) => t.n_ops(),
            crate::python::types_gc::AnySymbolicTermsGc::F64W4(t) => t.n_ops(),
            crate::python::types_gc::AnySymbolicTermsGc::F32W1(t) => t.n_ops(),
            crate::python::types_gc::AnySymbolicTermsGc::F32W2(t) => t.n_ops(),
            crate::python::types_gc::AnySymbolicTermsGc::F32W3(t) => t.n_ops(),
            crate::python::types_gc::AnySymbolicTermsGc::F32W4(t) => t.n_ops(),
        }
    }

    /// Count stored coefficient and trig-expression pairs.
    ///
    /// Returns:
    ///     int: Number of coefficient and trig-expression pairs.
    fn n_pairs(&self) -> usize {
        match &self.0 {
            crate::python::types_gc::AnySymbolicTermsGc::C64W1(t) => t.n_pairs(),
            crate::python::types_gc::AnySymbolicTermsGc::C64W2(t) => t.n_pairs(),
            crate::python::types_gc::AnySymbolicTermsGc::C64W3(t) => t.n_pairs(),
            crate::python::types_gc::AnySymbolicTermsGc::C64W4(t) => t.n_pairs(),
            crate::python::types_gc::AnySymbolicTermsGc::F64W1(t) => t.n_pairs(),
            crate::python::types_gc::AnySymbolicTermsGc::F64W2(t) => t.n_pairs(),
            crate::python::types_gc::AnySymbolicTermsGc::F64W3(t) => t.n_pairs(),
            crate::python::types_gc::AnySymbolicTermsGc::F64W4(t) => t.n_pairs(),
            crate::python::types_gc::AnySymbolicTermsGc::F32W1(t) => t.n_pairs(),
            crate::python::types_gc::AnySymbolicTermsGc::F32W2(t) => t.n_pairs(),
            crate::python::types_gc::AnySymbolicTermsGc::F32W3(t) => t.n_pairs(),
            crate::python::types_gc::AnySymbolicTermsGc::F32W4(t) => t.n_pairs(),
        }
    }

    /// Return a readable description of this object.
    ///
    /// Returns:
    ///     str: Readable object description.
    fn __repr__(&self) -> String {
        format!(
            "SymbolicTermsGc({} ops, {} total coeff-trig-string pairs)",
            self.n_ops(),
            self.n_pairs()
        )
    }

    /// Copy all stored operators and coefficients into independent terms.
    ///
    /// Returns:
    ///     SymbolicTermsGc: Independent terms containing the result.
    fn copy(&self) -> PySymbolicTermsGc {
        PySymbolicTermsGc(match &self.0 {
            AnySymbolicTermsGc::C64W1(t) => AnySymbolicTermsGc::C64W1(t.clone()),
            AnySymbolicTermsGc::C64W2(t) => AnySymbolicTermsGc::C64W2(t.clone()),
            AnySymbolicTermsGc::C64W3(t) => AnySymbolicTermsGc::C64W3(t.clone()),
            AnySymbolicTermsGc::C64W4(t) => AnySymbolicTermsGc::C64W4(t.clone()),
            AnySymbolicTermsGc::F64W1(t) => AnySymbolicTermsGc::F64W1(t.clone()),
            AnySymbolicTermsGc::F64W2(t) => AnySymbolicTermsGc::F64W2(t.clone()),
            AnySymbolicTermsGc::F64W3(t) => AnySymbolicTermsGc::F64W3(t.clone()),
            AnySymbolicTermsGc::F64W4(t) => AnySymbolicTermsGc::F64W4(t.clone()),
            AnySymbolicTermsGc::F32W1(t) => AnySymbolicTermsGc::F32W1(t.clone()),
            AnySymbolicTermsGc::F32W2(t) => AnySymbolicTermsGc::F32W2(t.clone()),
            AnySymbolicTermsGc::F32W3(t) => AnySymbolicTermsGc::F32W3(t.clone()),
            AnySymbolicTermsGc::F32W4(t) => AnySymbolicTermsGc::F32W4(t.clone()),
        })
    }

    /// Print the stored term at idx.
    ///
    /// Args:
    ///     idx (int): Zero-based stored term index.
    fn print_term(&self, idx: usize) {
        // Check the requested term index before printing the single-term range.
        let n = self.n_ops();
        if idx >= n {
            println!("index {} out of range (n_ops = {})", idx, n);
            return;
        }
        self.print_terms(idx, idx + 1);
    }

    /// Print stored terms in the half-open range start..end.
    ///
    /// Args:
    ///     start (int): Inclusive zero-based term index.
    ///     end (int): Exclusive zero-based term index.
    fn print_terms(&self, start: usize, end: usize) {
        match &self.0 {
            crate::python::types_gc::AnySymbolicTermsGc::C64W1(t) => {
                let end = end.min(t.n_ops());
                for i in start..end {
                    print!(
                        "{}",
                        format_term(t, &t.iter().nth(i).expect("index checked"))
                    );
                }
            }
            crate::python::types_gc::AnySymbolicTermsGc::C64W2(t) => {
                let end = end.min(t.n_ops());
                for i in start..end {
                    print!(
                        "{}",
                        format_term(t, &t.iter().nth(i).expect("index checked"))
                    );
                }
            }
            crate::python::types_gc::AnySymbolicTermsGc::C64W3(t) => {
                let end = end.min(t.n_ops());
                for i in start..end {
                    print!(
                        "{}",
                        format_term(t, &t.iter().nth(i).expect("index checked"))
                    );
                }
            }
            crate::python::types_gc::AnySymbolicTermsGc::C64W4(t) => {
                let end = end.min(t.n_ops());
                for i in start..end {
                    print!(
                        "{}",
                        format_term(t, &t.iter().nth(i).expect("index checked"))
                    );
                }
            }
            crate::python::types_gc::AnySymbolicTermsGc::F64W1(t) => {
                let end = end.min(t.n_ops());
                for i in start..end {
                    print!(
                        "{}",
                        format_term(t, &t.iter().nth(i).expect("index checked"))
                    );
                }
            }
            crate::python::types_gc::AnySymbolicTermsGc::F64W2(t) => {
                let end = end.min(t.n_ops());
                for i in start..end {
                    print!(
                        "{}",
                        format_term(t, &t.iter().nth(i).expect("index checked"))
                    );
                }
            }
            crate::python::types_gc::AnySymbolicTermsGc::F64W3(t) => {
                let end = end.min(t.n_ops());
                for i in start..end {
                    print!(
                        "{}",
                        format_term(t, &t.iter().nth(i).expect("index checked"))
                    );
                }
            }
            crate::python::types_gc::AnySymbolicTermsGc::F64W4(t) => {
                let end = end.min(t.n_ops());
                for i in start..end {
                    print!(
                        "{}",
                        format_term(t, &t.iter().nth(i).expect("index checked"))
                    );
                }
            }
            crate::python::types_gc::AnySymbolicTermsGc::F32W1(t) => {
                let end = end.min(t.n_ops());
                for i in start..end {
                    print!(
                        "{}",
                        format_term(t, &t.iter().nth(i).expect("index checked"))
                    );
                }
            }
            crate::python::types_gc::AnySymbolicTermsGc::F32W2(t) => {
                let end = end.min(t.n_ops());
                for i in start..end {
                    print!(
                        "{}",
                        format_term(t, &t.iter().nth(i).expect("index checked"))
                    );
                }
            }
            crate::python::types_gc::AnySymbolicTermsGc::F32W3(t) => {
                let end = end.min(t.n_ops());
                for i in start..end {
                    print!(
                        "{}",
                        format_term(t, &t.iter().nth(i).expect("index checked"))
                    );
                }
            }
            crate::python::types_gc::AnySymbolicTermsGc::F32W4(t) => {
                let end = end.min(t.n_ops());
                for i in start..end {
                    print!(
                        "{}",
                        format_term(t, &t.iter().nth(i).expect("index checked"))
                    );
                }
            }
        }
    }

    /// Print all stored terms.
    fn print_all_terms(&self) {
        self.print_terms(0, self.n_ops());
    }

    /// Return the stored term at idx, or an error if the index is out of range.
    ///
    /// Args:
    ///     idx (int): Zero-based stored term index.
    ///
    /// Returns:
    ///     SymbolicTermGc: Copy of the requested symbolic term.
    ///
    /// Raises:
    ///     IndexError: The term index is out of range.
    fn get_term(&self, idx: usize) -> PyResult<PySymbolicTermGc> {
        match &self.0 {
            crate::python::types_gc::AnySymbolicTermsGc::C64W1(t) => {
                let n = t.n_ops();
                if idx >= n {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "index {} out of range (n_ops = {})",
                        idx, n
                    )));
                }
                Ok(prop_term_to_py(
                    t,
                    &t.iter().nth(idx).expect("index checked"),
                ))
            }
            crate::python::types_gc::AnySymbolicTermsGc::C64W2(t) => {
                let n = t.n_ops();
                if idx >= n {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "index {} out of range (n_ops = {})",
                        idx, n
                    )));
                }
                Ok(prop_term_to_py(
                    t,
                    &t.iter().nth(idx).expect("index checked"),
                ))
            }
            crate::python::types_gc::AnySymbolicTermsGc::C64W3(t) => {
                let n = t.n_ops();
                if idx >= n {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "index {} out of range (n_ops = {})",
                        idx, n
                    )));
                }
                Ok(prop_term_to_py(
                    t,
                    &t.iter().nth(idx).expect("index checked"),
                ))
            }
            crate::python::types_gc::AnySymbolicTermsGc::C64W4(t) => {
                let n = t.n_ops();
                if idx >= n {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "index {} out of range (n_ops = {})",
                        idx, n
                    )));
                }
                Ok(prop_term_to_py(
                    t,
                    &t.iter().nth(idx).expect("index checked"),
                ))
            }
            crate::python::types_gc::AnySymbolicTermsGc::F64W1(t) => {
                let n = t.n_ops();
                if idx >= n {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "index {} out of range (n_ops = {})",
                        idx, n
                    )));
                }
                Ok(prop_term_to_py(
                    t,
                    &t.iter().nth(idx).expect("index checked"),
                ))
            }
            crate::python::types_gc::AnySymbolicTermsGc::F64W2(t) => {
                let n = t.n_ops();
                if idx >= n {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "index {} out of range (n_ops = {})",
                        idx, n
                    )));
                }
                Ok(prop_term_to_py(
                    t,
                    &t.iter().nth(idx).expect("index checked"),
                ))
            }
            crate::python::types_gc::AnySymbolicTermsGc::F64W3(t) => {
                let n = t.n_ops();
                if idx >= n {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "index {} out of range (n_ops = {})",
                        idx, n
                    )));
                }
                Ok(prop_term_to_py(
                    t,
                    &t.iter().nth(idx).expect("index checked"),
                ))
            }
            crate::python::types_gc::AnySymbolicTermsGc::F64W4(t) => {
                let n = t.n_ops();
                if idx >= n {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "index {} out of range (n_ops = {})",
                        idx, n
                    )));
                }
                Ok(prop_term_to_py(
                    t,
                    &t.iter().nth(idx).expect("index checked"),
                ))
            }
            crate::python::types_gc::AnySymbolicTermsGc::F32W1(t) => {
                let n = t.n_ops();
                if idx >= n {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "index {} out of range (n_ops = {})",
                        idx, n
                    )));
                }
                Ok(prop_term_to_py(
                    t,
                    &t.iter().nth(idx).expect("index checked"),
                ))
            }
            crate::python::types_gc::AnySymbolicTermsGc::F32W2(t) => {
                let n = t.n_ops();
                if idx >= n {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "index {} out of range (n_ops = {})",
                        idx, n
                    )));
                }
                Ok(prop_term_to_py(
                    t,
                    &t.iter().nth(idx).expect("index checked"),
                ))
            }
            crate::python::types_gc::AnySymbolicTermsGc::F32W3(t) => {
                let n = t.n_ops();
                if idx >= n {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "index {} out of range (n_ops = {})",
                        idx, n
                    )));
                }
                Ok(prop_term_to_py(
                    t,
                    &t.iter().nth(idx).expect("index checked"),
                ))
            }
            crate::python::types_gc::AnySymbolicTermsGc::F32W4(t) => {
                let n = t.n_ops();
                if idx >= n {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "index {} out of range (n_ops = {})",
                        idx, n
                    )));
                }
                Ok(prop_term_to_py(
                    t,
                    &t.iter().nth(idx).expect("index checked"),
                ))
            }
        }
    }

    /// Copy all stored terms into Python term objects.
    ///
    /// Returns:
    ///     list[SymbolicTermGc]: Copies of all stored symbolic terms.
    fn get_terms(&self) -> Vec<PySymbolicTermGc> {
        match &self.0 {
            crate::python::types_gc::AnySymbolicTermsGc::C64W1(t) => {
                t.iter().map(|x| prop_term_to_py(t, &x)).collect()
            }
            crate::python::types_gc::AnySymbolicTermsGc::C64W2(t) => {
                t.iter().map(|x| prop_term_to_py(t, &x)).collect()
            }
            crate::python::types_gc::AnySymbolicTermsGc::C64W3(t) => {
                t.iter().map(|x| prop_term_to_py(t, &x)).collect()
            }
            crate::python::types_gc::AnySymbolicTermsGc::C64W4(t) => {
                t.iter().map(|x| prop_term_to_py(t, &x)).collect()
            }
            crate::python::types_gc::AnySymbolicTermsGc::F64W1(t) => {
                t.iter().map(|x| prop_term_to_py(t, &x)).collect()
            }
            crate::python::types_gc::AnySymbolicTermsGc::F64W2(t) => {
                t.iter().map(|x| prop_term_to_py(t, &x)).collect()
            }
            crate::python::types_gc::AnySymbolicTermsGc::F64W3(t) => {
                t.iter().map(|x| prop_term_to_py(t, &x)).collect()
            }
            crate::python::types_gc::AnySymbolicTermsGc::F64W4(t) => {
                t.iter().map(|x| prop_term_to_py(t, &x)).collect()
            }
            crate::python::types_gc::AnySymbolicTermsGc::F32W1(t) => {
                t.iter().map(|x| prop_term_to_py(t, &x)).collect()
            }
            crate::python::types_gc::AnySymbolicTermsGc::F32W2(t) => {
                t.iter().map(|x| prop_term_to_py(t, &x)).collect()
            }
            crate::python::types_gc::AnySymbolicTermsGc::F32W3(t) => {
                t.iter().map(|x| prop_term_to_py(t, &x)).collect()
            }
            crate::python::types_gc::AnySymbolicTermsGc::F32W4(t) => {
                t.iter().map(|x| prop_term_to_py(t, &x)).collect()
            }
        }
    }

    /// Collect string lengths, weights, and trig_function counts for these terms.
    ///
    /// Returns:
    ///     Stats: String lengths, weights, and trig_function counts.
    fn get_stats(&self) -> PyStats {
        // Dispatch coefficient types before calculating statistics on compact strings.
        let stats = match &self.0 {
            AnySymbolicTermsGc::C64W1(t) => crate::basis::gc_statistics::symbolic_terms_stats_gc(t),
            AnySymbolicTermsGc::C64W2(t) => crate::basis::gc_statistics::symbolic_terms_stats_gc(t),
            AnySymbolicTermsGc::C64W3(t) => crate::basis::gc_statistics::symbolic_terms_stats_gc(t),
            AnySymbolicTermsGc::C64W4(t) => crate::basis::gc_statistics::symbolic_terms_stats_gc(t),
            AnySymbolicTermsGc::F64W1(t) => crate::basis::gc_statistics::symbolic_terms_stats_gc(t),
            AnySymbolicTermsGc::F64W2(t) => crate::basis::gc_statistics::symbolic_terms_stats_gc(t),
            AnySymbolicTermsGc::F64W3(t) => crate::basis::gc_statistics::symbolic_terms_stats_gc(t),
            AnySymbolicTermsGc::F64W4(t) => crate::basis::gc_statistics::symbolic_terms_stats_gc(t),
            AnySymbolicTermsGc::F32W1(t) => crate::basis::gc_statistics::symbolic_terms_stats_gc(t),
            AnySymbolicTermsGc::F32W2(t) => crate::basis::gc_statistics::symbolic_terms_stats_gc(t),
            AnySymbolicTermsGc::F32W3(t) => crate::basis::gc_statistics::symbolic_terms_stats_gc(t),
            AnySymbolicTermsGc::F32W4(t) => crate::basis::gc_statistics::symbolic_terms_stats_gc(t),
        };

        // Expose the Rust results with the existing Python fields.
        PyStats {
            n_pairs_list: stats.n_pairs_list,
            op_lengths_list: stats.op_lengths_list,
            op_weights_list: stats.op_weights_list,
            op_lens_minus_weights_list: stats.op_lens_minus_weights_list,
            trig_function_counts_by_string_length: stats.trig_function_counts_by_string_length,
            trig_function_counts_by_total_weight: stats.trig_function_counts_by_total_weight,
            trig_function_counts_by_length_minus_weight: stats
                .trig_function_counts_by_length_minus_weight,
        }
    }
}

/// Format the operators and coefficient of this numeric term.
fn format_term_numeric<C: Coeff, const W: usize>(term: &NumericTermGc<C, W>) -> String {
    let ops_str: String = term
        .ops
        .iter()
        .map(|op| {
            let kind = match op.is_g() {
                true => "G",
                false => "C",
            };
            let sign = if op.sign() == 1 { "+" } else { "-" };
            format!("{}({})_{:?}^{:?}", kind, sign, op.lower(), op.upper())
        })
        .collect::<Vec<_>>()
        .join(" ");

    let ops_str = if ops_str.is_empty() { "I" } else { &ops_str };
    format!("{} | coeff = {}\n", ops_str, term.coeff.to_complex())
}

/// Copy the trig_function kind and parameter index into a Python object.
fn trig_function_to_py(f: &TrigFunction, trig: &crate::trig::TrigTree) -> PyTrigFunction {
    let kind = match f.kind() {
        TrigKind::C1 => "C1",
        TrigKind::C2 => "C2",
        TrigKind::S1 => "S1",
        TrigKind::S2 => "S2",
    };
    PyTrigFunction {
        kind: kind.to_string(),
        idx: f.param(),
        imaginary_time: trig.parameter_mode(f.param()) == crate::trig::EvolutionMode::ImaginaryTime,
    }
}

/// Copy a symbolic term and its stored operator and trig_functions into a Python object.
fn prop_term_to_py<C: Coeff, const W: usize>(
    terms: &SymbolicTermsGc<C, W>,
    term: &crate::basis::gc_term_tables::SymbolicTermViewGc<'_, C, W>,
) -> PySymbolicTermGc {
    let ops = term
        .operators
        .iter()
        .map(crate::basis::gc_operators::GcOperator::to_op)
        .collect::<Vec<_>>()
        .iter()
        .map(|op| PyOperator {
            op_kind: if op.is_g() {
                crate::python::types::PyOpKind::G
            } else {
                crate::python::types::PyOpKind::C
            },
            sign: op.sign(),
            lower: op.lower().to_vec(),
            upper: op.upper().to_vec(),
        })
        .collect();
    let coeffs: Vec<Complex<f64>> = term.coeffs.iter().map(|c| c.to_complex()).collect();
    let trig_strs = term
        .trig_leaves
        .iter()
        .map(|&leaf| {
            terms
                .trig()
                .materialize(leaf)
                .iter()
                .map(|f| trig_function_to_py(f, terms.trig()))
                .collect()
        })
        .collect();
    PySymbolicTermGc {
        ops,
        coeffs,
        trig_strs,
    }
}

/// Format the stored operators, coefficients, and trig_functions for this symbolic term.
fn format_term<C: Coeff, const W: usize>(
    terms: &SymbolicTermsGc<C, W>,
    term: &crate::basis::gc_term_tables::SymbolicTermViewGc<'_, C, W>,
) -> String {
    let ops_str: String = term
        .operators
        .iter()
        .map(crate::basis::gc_operators::GcOperator::to_op)
        .collect::<Vec<_>>()
        .iter()
        .map(|op| {
            let kind = match op.is_g() {
                true => "G",
                false => "C",
            };
            let sign = if op.sign() == 1 { "+" } else { "-" };
            format!("{}({})_{:?}^{:?}", kind, sign, op.lower(), op.upper())
        })
        .collect::<Vec<_>>()
        .join(" ");

    // Sum the symbolic coefficient contributions on the same line as the operator string.
    let coefficient = format_symbolic_coefficient(
        terms.trig(),
        term.trig_leaves
            .iter()
            .zip(term.coeffs)
            .map(|(&leaf, coeff)| (leaf, coeff.to_complex())),
    );
    let ops_str = if ops_str.is_empty() { "I" } else { &ops_str };
    format!("{} | coeff = {}\n", ops_str, coefficient)
}

/// Copy numeric GC operator strings and their coefficients.
fn numeric_term_data<C: Coeff, const W: usize>(
    terms: &NumericTermsGc<C, W>,
) -> Vec<(Vec<PyOperator>, Complex<f64>)> {
    terms
        .all_terms()
        .map(|term| {
            let ops = term
                .ops
                .iter()
                .map(|op| PyOperator {
                    op_kind: if op.is_g() {
                        crate::python::types::PyOpKind::G
                    } else {
                        crate::python::types::PyOpKind::C
                    },
                    sign: op.sign(),
                    lower: op.lower().to_indices(),
                    upper: op.upper().to_indices(),
                })
                .collect();
            (ops, term.coeff.to_complex())
        })
        .collect()
}
