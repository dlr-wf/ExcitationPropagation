use crate::basis::gn::string::GnString;
use crate::operator::NString;

use crate::basis::gn::numeric::NumericTermsGn;

use crate::basis::gn::algebra::expand_c;
use crate::coefficient::Coeff;
use crate::operator::OperatorStringWithCoeff;

/// Expand the supplied operator strings into number-basis terms for the spin orbital count.
pub(crate) fn from_raw_terms_gn<C: Coeff, const W: usize>(
    raw: Vec<OperatorStringWithCoeff>,
    n_spin_orbitals: usize,
) -> NumericTermsGn<C, W> {
    // Expand C operators into the selected basis and merge matching operator strings.
    crate::basis::nz_from_operator::build(
        raw,
        n_spin_orbitals,
        expand_c::<W>,
        |is_n, indices| {
            if is_n {
                let mut pieces = smallvec::SmallVec::new();
                pieces.push((1.0, indices));
                pieces
            } else {
                indices
                    .subsets()
                    .map(|subset| ((-2.0_f64).powi(subset.count() as i32), subset))
                    .collect()
            }
        },
        |g_sign, g_lower, g_upper, n| {
            let op = GnString {
                g_sign,
                g_lower,
                g_upper,
                // N^{n}
                n: NString(n),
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
pub(crate) use test_support::from_integrals_gn;

#[cfg(test)]
#[path = "tests/from_operator.rs"]
mod tests;
