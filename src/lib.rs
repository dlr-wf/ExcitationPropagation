#![allow(non_snake_case)]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod basis;
mod ci;
mod coefficient;
mod energy;
mod execution;
mod hamiltonian;
mod hash_partition;
mod operator;
mod operator_string_table;
mod python;
mod spin_orbital_bit_string;
mod symbolic_expressions;
mod trig;
mod truncation;

#[pyo3::prelude::pymodule]
mod excitationpropagation {
    #[pymodule_export]
    use super::basis::Basis;
    #[pymodule_export]
    use super::python::construction::expand_input_operators;
    #[pymodule_export]
    use super::python::construction::numeric_from_ops_gn;
    #[pymodule_export]
    use super::python::construction::numeric_from_ops_gz;
    #[pymodule_export]
    use super::python::conversion::convert_numeric;
    #[pymodule_export]
    use super::python::conversion::convert_symbolic_all;
    #[pymodule_export]
    use super::python::conversion::convert_symbolic_gc;
    #[pymodule_export]
    use super::python::conversion::numeric_from_symbolic_gc;
    #[pymodule_export]
    use super::python::conversion::symbolic_from_numeric_gn_gz;
    #[pymodule_export]
    use super::python::propagation_symbolic::propagate_symbolic_gc;
    #[pymodule_export]
    use super::python::propagation_symbolic::reduce_symbolic_gc;
    #[pymodule_export]
    use super::python::types::PyCiSpace;
    #[pymodule_export]
    use super::python::types::PyEnergyStats;
    #[pymodule_export]
    use super::python::types::PyOpKind;
    #[pymodule_export]
    use super::python::types::PyOperator;
    #[pymodule_export]
    use super::python::types::PyStats;
    #[pymodule_export]
    use super::python::types::PyTrigFunction;
    #[pymodule_export]
    use super::python::types_gc::PyNumericTermsGc;
    #[pymodule_export]
    use super::python::types_gc::PySymbolicTermGc;
    #[pymodule_export]
    use super::python::types_gc::PySymbolicTermsGc;
    #[pymodule_export]
    use super::python::types_gc::PyTruncationModeGc;
    #[pymodule_export]
    use super::python::types_gn_gz::PySymbolicTermsGnGz;
    #[pymodule_export]
    use super::truncation::CoefficientTruncationMode;
    #[pymodule_export]
    use super::truncation::DoomMode;

    #[pymodule_export]
    use super::python::construction::from_integrals_gz;
    #[pymodule_export]
    use super::python::construction::from_integrals_uhf_gz;
    #[pymodule_export]
    use super::python::conversion::export_ops_gz;
    #[pymodule_export]
    use super::python::diagnostics::terms_stats_gz;
    #[pymodule_export]
    use super::python::diagnostics::weight_joint_gz;
    #[pymodule_export]
    use super::python::energy::numeric_hf_energy_gz;
    #[pymodule_export]
    use super::python::energy::numeric_hf_energy_with_cancellation_gz;
    #[pymodule_export]
    use super::python::propagation_numeric::propagate_gz;
    #[pymodule_export]
    use super::python::types_gn_gz::PyNumericTermsGz;
    #[pymodule_export]
    use super::python::types_gn_gz::PyTruncationModeGz;

    #[pymodule_export]
    use super::python::diagnostics::numeric_terms_stats_gc;

    #[pymodule_export]
    use super::python::construction::from_integrals_gn;
    #[pymodule_export]
    use super::python::construction::from_integrals_uhf_gn;
    #[pymodule_export]
    use super::python::energy::numeric_hf_energy_gn;
    #[pymodule_export]
    use super::python::energy::numeric_hf_energy_with_cancellation_gn;
    #[pymodule_export]
    use super::python::propagation_numeric::propagate_gn;
    #[pymodule_export]
    use super::python::types_gn_gz::PyNumericTermsGn;
    #[pymodule_export]
    use super::python::types_gn_gz::PyTruncationModeGn;

    #[pymodule_export]
    use super::python::construction::from_integrals_gc;
    #[pymodule_export]
    use super::python::construction::from_integrals_uhf_gc;
    #[pymodule_export]
    use super::python::construction::numeric_from_ops_gc;
    #[pymodule_export]
    use super::python::construction::symbolic_from_ops_gc;
    #[pymodule_export]
    use super::python::conversion::symbolic_from_numeric_gc;
    #[pymodule_export]
    use super::python::diagnostics::debug_trig_pairs_gc;
    #[pymodule_export]
    use super::python::energy::numeric_hf_energy_gc;
    #[pymodule_export]
    use super::python::energy::numeric_hf_energy_with_cancellation_gc;
    #[pymodule_export]
    use super::python::energy::symbolic_energy_gc;
    #[pymodule_export]
    use super::python::energy::symbolic_energy_with_stats_gc;
    #[pymodule_export]
    use super::python::energy::symbolic_hf_energy_gc;
    #[pymodule_export]
    use super::python::propagation_numeric::filter_c_only_numeric_gc;
    #[pymodule_export]
    use super::python::propagation_numeric::propagate_gc;
    #[pymodule_export]
    use super::python::propagation_symbolic::filter_c_only_symbolic_gc;
}
