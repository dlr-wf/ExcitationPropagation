use crate::basis::Basis;
use crate::basis::gc_operators::GcOperator;
use crate::basis::gc_operators::decode_ops;
use crate::basis::gc_term_tables::NumericTermsGc;
use crate::basis::gn::numeric::NumericTermsGn;
use crate::basis::gn::string::GnString;
use crate::basis::gz::numeric::NumericTermsGz;
use crate::basis::gz::string::GzString;
use crate::coefficient::Coeff;
use crate::hash_partition::HashPartitionedTerms;
use crate::operator::Operator;
use crate::operator::OperatorStringWithCoeff;
use crate::operator::{COperator, GOperator, NString, ZString};
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use num_complex::Complex;
use std::hash::Hash;

/// A G operator and a disjoint number or parity operator string for basis conversion.
pub(crate) struct TermGnGz {
    pub lower: Vec<i64>,
    pub upper: Vec<i64>,
    pub sign: i8,
    pub n_or_z_indices: Vec<i64>,
    pub coeff: Complex<f64>,
}

/// Copy GC terms into operator strings without changing their coefficients.
pub(crate) fn sources_gc<C: Coeff, const W: usize>(
    terms: &NumericTermsGc<C, W>,
) -> Vec<OperatorStringWithCoeff> {
    terms
        .all_terms()
        .map(|t| OperatorStringWithCoeff {
            coeff: t.coeff.to_complex(),
            ops: decode_ops(&t.ops),
        })
        .collect()
}

/// Copy one number-basis operator and its coefficient into a representation-independent conversion term.
pub(crate) fn term_gn<const W: usize>(op: &GnString<W>, coeff: Complex<f64>) -> TermGnGz {
    TermGnGz {
        lower: op.g_lower.to_indices(),
        upper: op.g_upper.to_indices(),
        sign: op.g_sign,
        n_or_z_indices: op.n.0.to_indices(),
        coeff,
    }
}

/// Copy number-basis operators into representation-independent conversion terms.
pub(crate) fn sources_gn<C: Coeff, const W: usize>(terms: &NumericTermsGn<C, W>) -> Vec<TermGnGz> {
    terms
        .hash_partitions
        .iter()
        .flat_map(|s| s.iter())
        .map(|(op, c)| term_gn(op, c.to_complex()))
        .collect()
}

/// Copy one parity-basis operator and its coefficient into a representation-independent conversion term.
pub(crate) fn term_gz<const W: usize>(op: &GzString<W>, coeff: Complex<f64>) -> TermGnGz {
    TermGnGz {
        lower: op.g_lower.to_indices(),
        upper: op.g_upper.to_indices(),
        sign: op.g_sign,
        n_or_z_indices: op.z.0.to_indices(),
        coeff,
    }
}

/// Copy parity-basis operators into representation-independent conversion terms.
pub(crate) fn sources_gz<C: Coeff, const W: usize>(terms: &NumericTermsGz<C, W>) -> Vec<TermGnGz> {
    terms
        .hash_partitions
        .iter()
        .flat_map(|s| s.iter())
        .map(|(op, c)| term_gz(op, c.to_complex()))
        .collect()
}

/// Express number operator strings as pairs of C operators, or parity operator strings as single-spin-orbital C operator strings.
pub(crate) fn gn_gz_to_gc(terms: Vec<TermGnGz>, parity: bool) -> Vec<OperatorStringWithCoeff> {
    let mut result = Vec::new();
    for t in terms {
        let mut ops = Vec::new();
        if !t.lower.is_empty() || !t.upper.is_empty() {
            // G(t.sign)_{t.lower}^{t.upper}
            ops.push(Operator::G(GOperator {
                sign: t.sign,
                lower: t.lower,
                upper: t.upper,
            }));
        }
        // Use Z(i)=C(-)_[i]^[] or express the N string as the half-sum of 2 C operators.
        if t.n_or_z_indices.is_empty() {
            result.push(OperatorStringWithCoeff {
                ops,
                coeff: t.coeff,
            });
        } else if parity {
            ops.extend(t.n_or_z_indices.into_iter().map(|i| {
                // C(-1)_{{i}}^{∅}
                Operator::C(COperator {
                    sign: -1,
                    lower: vec![i],
                    upper: vec![],
                })
            }));
            result.push(OperatorStringWithCoeff {
                ops,
                coeff: t.coeff,
            });
        } else {
            for sign in [1, -1] {
                let mut operator_string = ops.clone();
                // C(sign)_{∅}^{t.n_or_z_indices}
                operator_string.push(Operator::C(COperator {
                    sign,
                    lower: vec![],
                    upper: t.n_or_z_indices.clone(),
                }));
                result.push(OperatorStringWithCoeff {
                    ops: operator_string,
                    coeff: t.coeff * 0.5,
                });
            }
        }
    }
    result
}

/// Canonicalize operator strings and reduce them only when the target requires short GC strings.
pub(crate) fn prepare_gc(
    raw: Vec<OperatorStringWithCoeff>,
    reduce: bool,
) -> Vec<OperatorStringWithCoeff> {
    let mut result = Vec::new();
    for t in raw {
        if let Some((sign, ops)) = crate::basis::gc_canonical::canonicalize_op_string(
            t.ops
                .into_iter()
                .map(GcOperator::try_from)
                .collect::<Result<Vec<_>, _>>()
                .expect("GC conversion requires G or C operators"),
        ) {
            if reduce {
                for (prefactor, ops) in crate::basis::quinary::algebra::reduce_op_string(&ops) {
                    result.push(OperatorStringWithCoeff {
                        ops: ops.into_iter().map(Into::into).collect(),
                        coeff: t.coeff * (sign * prefactor),
                    });
                }
            } else {
                result.push(OperatorStringWithCoeff {
                    ops: ops.into_iter().map(Into::into).collect(),
                    coeff: t.coeff * sign,
                });
            }
        }
    }
    result
}

/// Merge converted GC strings without applying a coefficient threshold.
pub(crate) fn build_gc<C: Coeff, const W: usize>(
    raw: Vec<OperatorStringWithCoeff>,
    basis: Basis,
) -> NumericTermsGc<C, W> {
    let mut result = NumericTermsGc::with_basis(basis);
    for t in raw {
        result.insert_or_add(
            t.ops.iter().map(GcOperator::from_op),
            C::from_complex(t.coeff),
        );
    }
    result.remove_zeros();
    result
}

/// Expand disjoint GN or GZ operator strings with N=(1-Z)/2 or Z=1-2N and merge their coefficients.
fn build_gn_gz<C: Coeff, Op: Eq + Hash, const W: usize>(
    terms: &[TermGnGz],
    n: usize,
    source_parity: bool,
    target_parity: bool,
    make_op: impl Fn(
        i8,
        SpinOrbitalBitString<W>,
        SpinOrbitalBitString<W>,
        SpinOrbitalBitString<W>,
    ) -> Op,
) -> HashPartitionedTerms<Op, C> {
    let mut result = HashPartitionedTerms::empty(n);
    for t in terms {
        let lower = SpinOrbitalBitString::from_indices(&t.lower);
        let upper = SpinOrbitalBitString::from_indices(&t.upper);
        let n_or_z_indices = SpinOrbitalBitString::from_indices(&t.n_or_z_indices);
        if source_parity == target_parity {
            result.insert_or_add(
                make_op(t.sign, lower, upper, n_or_z_indices),
                C::from_complex(t.coeff),
            );
            continue;
        }
        // Expand Z=1-2N or N=(1-Z)/2 only when the source and target bases differ.
        let scale = if source_parity {
            1.0
        } else {
            2.0f64.powi(-(n_or_z_indices.count() as i32))
        };
        for subset in n_or_z_indices.subsets() {
            let weight = subset.count() as i32;
            let prefactor = if source_parity {
                (-2.0f64).powi(weight)
            } else if weight % 2 == 0 {
                scale
            } else {
                -scale
            };
            result.insert_or_add(
                make_op(t.sign, lower, upper, subset),
                C::from_complex(t.coeff * prefactor),
            );
        }
    }
    result.remove_zeros();
    result
}

/// Convert GN or GZ operator strings into number-basis terms at the requested spin-orbital bit-string word count.
pub(crate) fn build_gn<C: Coeff, const W: usize>(
    terms: &[TermGnGz],
    n: usize,
    source_parity: bool,
) -> NumericTermsGn<C, W> {
    build_gn_gz(
        terms,
        n,
        source_parity,
        false,
        |g_sign, g_lower, g_upper, n| GnString {
            g_sign,
            g_lower,
            g_upper,
            // N^{n}
            n: NString(n),
        },
    )
}

/// Convert GN or GZ operator strings into parity-basis terms at the requested spin-orbital bit-string word count.
pub(crate) fn build_gz<C: Coeff, const W: usize>(
    terms: &[TermGnGz],
    n: usize,
    source_parity: bool,
) -> NumericTermsGz<C, W> {
    build_gn_gz(
        terms,
        n,
        source_parity,
        true,
        |g_sign, g_lower, g_upper, z| GzString {
            g_sign,
            g_lower,
            g_upper,
            // Z_{z}
            z: ZString(z),
        },
    )
}

/// Check the target's spin orbital capacity and coefficient support before conversion.
pub(crate) fn validate_target(target: Basis, n: usize, dtype: &str) -> Result<(), &'static str> {
    let gc = matches!(target, Basis::Ternary | Basis::Quinary);
    let capacity = crate::basis::MAX_SPIN_ORBITALS;
    if n > capacity {
        return Err("spin-orbital count exceeds the target basis capacity");
    }
    if !matches!(dtype, "c64" | "f64") && !(gc && dtype == "f32") {
        return Err("coefficient type is unsupported by the target basis");
    }
    Ok(())
}

/// An operator with an optional G operator and disjoint N or Z indices.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum GnGzString {
    Gn(GnString<4>),
    Gz(GzString<4>),
}
