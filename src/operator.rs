//! Operators, excitation generators, and operator-string terms shared by all bases.

use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use num_complex::Complex;

/// A G operator with a relative sign and lower and upper index sets.
/// Construction uses ordered lists until fermionic signs have been counted.
/// Propagation uses fixed-size bit strings without heap allocation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GOperator<I> {
    pub sign: i8,
    pub lower: I,
    pub upper: I,
}

/// A C operator with a relative sign and lower and upper occupation conditions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct COperator<I> {
    pub sign: i8,
    pub lower: I,
    pub upper: I,
}

/// A string of N operators with one unique index per operator.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub(crate) struct NString<const W: usize>(pub(crate) SpinOrbitalBitString<W>);

/// A string of Z operators with one unique index per operator.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub(crate) struct ZString<const W: usize>(pub(crate) SpinOrbitalBitString<W>);

/// Encode indices, rejecting repeated or out-of-range spin-orbital indices.
pub(crate) fn checked_indices<const W: usize>(
    indices: &[i64],
) -> Result<SpinOrbitalBitString<W>, &'static str> {
    // Check bounds and duplicates before bit construction would discard repeated indices.
    let mut result = SpinOrbitalBitString::empty();
    for &index in indices {
        if index < 0 || index as usize >= 64 * W {
            return Err("spin-orbital index exceeds the string size");
        }
        let singleton = SpinOrbitalBitString::from_indices(&[index]);
        if result.overlaps(singleton) {
            return Err("operator string contains a repeated spin-orbital index");
        }
        result = result.or(singleton);
    }
    Ok(result)
}

impl<const W: usize> NString<W> {
    /// Construct an N string, rejecting repeated or out-of-range spin-orbital indices.
    pub(crate) fn from_indices(indices: &[i64]) -> Result<Self, &'static str> {
        // N^{indices}
        checked_indices(indices).map(Self)
    }

    /// Multiply N strings by joining their indices, using Nᵢ² = Nᵢ.
    pub(crate) fn multiply(self, other: Self) -> Self {
        // N^{self.0 ∪ other.0}
        Self(self.0.or(other.0))
    }
}

impl<const W: usize> ZString<W> {
    /// Construct a Z string, rejecting repeated or out-of-range spin-orbital indices.
    pub(crate) fn from_indices(indices: &[i64]) -> Result<Self, &'static str> {
        // Z_{indices}
        checked_indices(indices).map(Self)
    }

    /// Multiply Z strings by cancelling their shared indices, using Zᵢ² = I.
    pub(crate) fn multiply(self, other: Self) -> Self {
        // Z_{self.0 △ other.0}
        Self(self.0.xor(other.0))
    }
}

/// Explicit operators used for construction, conversion, and inspection.
/// G and C lists preserve input ordering until their coefficient signs are computed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Operator {
    G(GOperator<Vec<i64>>),
    C(COperator<Vec<i64>>),
    N(NString<4>),
    Z(ZString<4>),
}

impl Operator {
    /// Check whether this is a G operator.
    pub(crate) fn is_g(&self) -> bool {
        matches!(self, Self::G(_))
    }

    /// Return the G/C relative sign, or +1 for an N/Z string.
    pub(crate) fn sign(&self) -> i8 {
        match self {
            Self::G(op) => op.sign,
            Self::C(op) => op.sign,
            Self::N(_) | Self::Z(_) => 1,
        }
    }

    /// Borrow a G or C operator's ordered lower indices.
    /// Panics for N and Z strings, whose index sets are accessed with `indices()`.
    pub(crate) fn lower(&self) -> &[i64] {
        match self {
            Self::G(op) => &op.lower,
            Self::C(op) => &op.lower,
            Self::N(_) | Self::Z(_) => panic!(
                "N and Z strings do not have lower and upper indices. Use indices() instead."
            ),
        }
    }

    /// Borrow a G or C operator's ordered upper indices.
    /// Panics for N and Z strings, whose index sets are accessed with `indices()`.
    pub(crate) fn upper(&self) -> &[i64] {
        match self {
            Self::G(op) => &op.upper,
            Self::C(op) => &op.upper,
            Self::N(_) | Self::Z(_) => panic!(
                "N and Z strings do not have lower and upper indices. Use indices() instead."
            ),
        }
    }

    /// Borrow the compact indices of an N or Z string without allocating.
    /// Panics for G and C operators, whose index lists are accessed with `lower()` and `upper()`.
    pub(crate) fn indices(&self) -> &SpinOrbitalBitString<4> {
        match self {
            Self::N(indices) => &indices.0,
            Self::Z(indices) => &indices.0,
            Self::G(_) | Self::C(_) => panic!(
                "G and C operators have separate lower and upper indices. Use lower() and upper() instead."
            ),
        }
    }
}

/// A complex coefficient and explicit operator string for construction and conversion.
#[derive(Clone, Debug)]
pub(crate) struct OperatorStringWithCoeff {
    pub coeff: Complex<f64>,
    pub ops: Vec<Operator>,
}

/// Expand disjoint explicit operators into G/C strings without changing their coefficients.
/// Reject repeated indices across the complete input string.
pub(crate) fn expand_gc(
    operators: Vec<Operator>,
    coefficient: Complex<f64>,
) -> Result<Vec<OperatorStringWithCoeff>, &'static str> {
    // Validate the complete index sequence before expansion duplicates any branches.
    validate_disjoint(&operators)?;

    // Use Zᵢ = -C(-)ⁱ and Nᵢ = (I + C(-)ⁱ)/2 for each included index.
    let mut pieces = vec![OperatorStringWithCoeff {
        coeff: coefficient,
        ops: vec![],
    }];
    for op in operators {
        let (indices, is_n) = match op {
            Operator::G(_) | Operator::C(_) => {
                for piece in &mut pieces {
                    piece.ops.push(op.clone());
                }
                continue;
            }
            Operator::N(n) => (n.0, true),
            Operator::Z(z) => (z.0, false),
        };
        for index in indices.iter_bits() {
            // C(-1)_{∅}^{{index}}
            let c = Operator::C(COperator {
                sign: -1,
                lower: vec![],
                upper: vec![index as i64],
            });
            if is_n {
                let mut extra = Vec::with_capacity(pieces.len());
                for piece in &mut pieces {
                    piece.coeff *= 0.5;
                    let mut with_c = piece.clone();
                    with_c.ops.push(c.clone());
                    extra.push(with_c);
                }
                pieces.extend(extra);
            } else {
                for piece in &mut pieces {
                    piece.coeff = -piece.coeff;
                    piece.ops.push(c.clone());
                }
            }
        }
    }
    Ok(pieces)
}

/// Reject repeated or invalid indices within an explicit operator string.
pub(crate) fn validate_disjoint(operators: &[Operator]) -> Result<(), &'static str> {
    // Check each operator before combining its indices with the rest of the string.
    let mut seen = SpinOrbitalBitString::<4>::empty();
    for op in operators {
        let bits = match op {
            Operator::G(g) => {
                let mut indices = g.lower.clone();
                indices.extend_from_slice(&g.upper);
                checked_indices::<4>(&indices)?
            }
            Operator::C(c) => {
                let mut indices = c.lower.clone();
                indices.extend_from_slice(&c.upper);
                checked_indices::<4>(&indices)?
            }
            Operator::N(_) | Operator::Z(_) => *op.indices(),
        };
        if seen.overlaps(bits) {
            return Err("operator string uses a spin-orbital index more than once");
        }
        seen = seen.or(bits);
    }
    Ok(())
}

#[cfg(test)]
#[path = "tests/operator.rs"]
mod tests;
