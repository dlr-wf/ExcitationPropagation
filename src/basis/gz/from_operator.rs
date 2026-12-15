//! Hamiltonian construction directly into the minimal G/Z (parity) basis.

use crate::basis::gz::algebra::expand_c_to_z;
use crate::basis::gz::numeric::NumericTermsGz;
use crate::basis::gz::string::GzString;
use crate::coefficient::Coeff;
use crate::operator::OperatorStringWithCoeff;
use crate::operator::ZString;

/// Expand the supplied operator strings into parity-basis terms for the spin orbital count.
pub(crate) fn from_raw_terms_gz<C: Coeff, const W: usize>(
    raw: Vec<OperatorStringWithCoeff>,
    n_spin_orbitals: usize,
) -> NumericTermsGz<C, W> {
    // Expand C operators into the selected basis and merge matching operator strings.
    crate::basis::nz_from_operator::build(
        raw,
        n_spin_orbitals,
        expand_c_to_z::<W>,
        |is_n, indices| {
            if !is_n {
                let mut pieces = smallvec::SmallVec::new();
                pieces.push((1.0, indices));
                pieces
            } else {
                let scale = 2.0_f64.powi(-(indices.count() as i32));
                indices
                    .subsets()
                    .map(|subset| {
                        (
                            if subset.count() % 2 == 0 {
                                scale
                            } else {
                                -scale
                            },
                            subset,
                        )
                    })
                    .collect()
            }
        },
        |g_sign, g_lower, g_upper, z| {
            let op = GzString {
                g_sign,
                g_lower,
                g_upper,
                // Z_{z}
                z: ZString(z),
            };
            op.debug_check();
            op
        },
    )
}

#[cfg(test)]
#[path = "tests/from_operator_test_support.rs"]
mod test_support;
#[cfg(test)]
pub(crate) use test_support::from_integrals_gz;

#[cfg(test)]
#[path = "tests/from_operator.rs"]
mod tests;
