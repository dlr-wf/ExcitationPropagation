use crate::basis::g::orient_g;
use crate::basis::gc_operators::GcOperator;
use crate::coefficient::Coeff;
use crate::hash_partition::HashPartitionedTerms;
use crate::operator::GOperator;
use crate::operator::OperatorStringWithCoeff;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use smallvec::SmallVec;
use std::hash::Hash;

/// Expand Hamiltonian operator strings with at most one C and one G operator into the GN or GZ basis.
/// Sort and orient their index lists, expand the C operator, and merge matching operators.
pub(crate) fn build<C: Coeff, Op: Eq + Hash, const W: usize>(
    raw: Vec<OperatorStringWithCoeff>,
    n_spin_orbitals: usize,
    expand: impl Fn(
        i8,
        SpinOrbitalBitString<W>,
        SpinOrbitalBitString<W>,
    ) -> SmallVec<[(f64, SpinOrbitalBitString<W>); 8]>,
    expand_nz: impl Fn(bool, SpinOrbitalBitString<W>) -> SmallVec<[(f64, SpinOrbitalBitString<W>); 8]>,
    make_op: impl Fn(
        i8,
        SpinOrbitalBitString<W>,
        SpinOrbitalBitString<W>,
        SpinOrbitalBitString<W>,
    ) -> Op,
) -> HashPartitionedTerms<Op, C> {
    // Create output terms for the requested spin-orbital count.
    let mut terms = HashPartitionedTerms::empty(n_spin_orbitals);

    // Canonicalize each G/C string before expanding its C operator.
    for mut source in raw {
        // Separate explicit N/Z strings before canonicalizing ordered G/C input.
        let (gc, nz): (Vec<_>, Vec<_>) = source.ops.into_iter().partition(|op| {
            matches!(
                op,
                crate::operator::Operator::G(_) | crate::operator::Operator::C(_)
            )
        });
        let mut gc = gc
            .into_iter()
            .map(GcOperator::try_from)
            .collect::<Result<Vec<_>, _>>()
            .expect("N and Z input was separated before G/C canonicalization");
        if crate::basis::gc_canonical::sort_and_return_sign_flip_needed(&mut gc) {
            source.coeff = -source.coeff;
        }
        let c = gc.iter().find(|op| !op.is_g());
        let g = gc.iter().find(|op| op.is_g());
        debug_assert!(gc.len() <= 2);

        // Represent an absent G operator by empty index sets and sign +1.
        let (sign, lower, upper) = g.map_or(
            (
                1,
                SpinOrbitalBitString::empty(),
                SpinOrbitalBitString::empty(),
            ),
            |g| {
                (
                    g.sign(),
                    SpinOrbitalBitString::from_indices(&g.lower()),
                    SpinOrbitalBitString::from_indices(&g.upper()),
                )
            },
        );
        let (orientation, GOperator { sign, lower, upper }) =
            // G(sign)_{lower}^{upper}
            orient_g(GOperator { sign, lower, upper });

        // Expand C into N or Z operators, using the identity when C is absent.
        let pieces = c.map_or_else(
            || {
                let mut pieces = SmallVec::new();
                pieces.push((1.0, SpinOrbitalBitString::empty()));
                pieces
            },
            |c| {
                expand(
                    c.sign(),
                    SpinOrbitalBitString::from_indices(&c.lower()),
                    SpinOrbitalBitString::from_indices(&c.upper()),
                )
            },
        );

        // Expand explicit N/Z input directly in the target basis.
        let mut pieces = pieces;
        for op in nz {
            let (indices, is_n) = match op {
                crate::operator::Operator::N(n) => (n.0, true),
                crate::operator::Operator::Z(z) => (z.0, false),
                _ => unreachable!("G/C input was separated above"),
            };
            let indices = SpinOrbitalBitString::<W>::from_indices(&indices.to_indices());
            let expansion = expand_nz(is_n, indices);
            pieces = pieces
                .into_iter()
                .flat_map(|(left_coeff, left_indices)| {
                    expansion.iter().map(move |&(right_coeff, right_indices)| {
                        (left_coeff * right_coeff, left_indices.or(right_indices))
                    })
                })
                .collect();
        }

        // Combine the canonical sign and expansion prefactor before merging each term.
        for (prefactor, n_or_z_indices) in pieces {
            let coefficient = source.coeff * (orientation * prefactor);
            terms.insert_or_add(
                make_op(sign, lower, upper, n_or_z_indices),
                C::from_complex(coefficient),
            );
        }
    }

    // Truncate coefficients cancelled to zero during expansion and merging.
    terms.remove_zeros();
    terms
}
