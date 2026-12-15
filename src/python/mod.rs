// Python docstring types use brackets that rustdoc interprets as links.
#![allow(rustdoc::broken_intra_doc_links)]

pub(crate) mod construction;
pub(crate) mod conversion;
pub(crate) mod diagnostics;
pub(crate) mod energy;
pub(crate) mod modes;
pub(crate) mod propagation_numeric;
pub(crate) mod propagation_symbolic;

mod ci;
pub(crate) mod types;
pub(crate) mod types_gc;
pub(crate) mod types_gn_gz;
