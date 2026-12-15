pub(crate) mod conversion;
pub(crate) mod g;
pub(crate) mod gc_canonical;
pub(crate) mod gc_ci;
pub(crate) mod gc_conversion;
pub(crate) mod gc_energy;
pub(crate) mod gc_from_operator;
pub(crate) mod gc_hashing;
pub(crate) mod gc_operator_strings;
pub(crate) mod gc_operators;
pub(crate) mod gc_statistics;
pub(crate) mod gc_symbolic;
pub(crate) mod gc_term_tables;
pub(crate) mod gc_truncation;
pub(crate) mod gn;
pub(crate) mod gz;
pub(crate) mod nz_from_operator;
pub(crate) mod quinary;
pub(crate) mod signs;
pub(crate) mod statistics_hashing;
pub(crate) mod ternary;

use pyo3::prelude::*;

/// Operator representation selected when terms are constructed.
#[pyclass(eq, eq_int, from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Basis {
    Ternary,
    Quinary,
    GN,
    GZ,
}
#[pymethods]
impl Basis {
    /// Return the selected mode name.
    ///
    /// Returns:
    ///     str: Selected basis or mode name.
    #[getter]
    fn name(&self) -> &'static str {
        match self {
            Self::Ternary => "Ternary",
            Self::Quinary => "Quinary",
            Self::GN => "GN",
            Self::GZ => "GZ",
        }
    }
}

#[cfg(test)]
#[path = "tests/conversion.rs"]
mod conversion_tests;

#[cfg(test)]
#[path = "tests/gc_dispatch.rs"]
pub(crate) mod numeric_tests;
#[cfg(test)]
#[path = "tests/symbolic_bases.rs"]
mod symbolic_bases;
#[cfg(test)]
#[path = "tests/symbolic_coefficients.rs"]
mod symbolic_coefficient_tests;
#[cfg(test)]
#[path = "tests/symbolic_dispatch.rs"]
mod symbolic_dispatch;

/// Maximum number of spin orbitals in each basis, held by 4 words of 64 bits.
pub(crate) const MAX_SPIN_ORBITALS: usize = 256;

/// Return the smallest bit-string word count `W` in `1..=4` with `n_spin_orbitals <= 64*W`.
/// Return `None` when the bases cannot hold the spin orbitals.
pub(crate) fn bit_string_word_count(n_spin_orbitals: usize) -> Option<usize> {
    (1..=4).find(|&w| n_spin_orbitals <= 64 * w)
}
