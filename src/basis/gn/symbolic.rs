//! Symbolic propagation in the GN basis.

use crate::basis::gn::ci::{
    CiDoomingCacheGn, term_is_doomed_ci_from_saved_results_gn, term_is_doomed_ci_gn,
};
use crate::basis::gn::propagation_core::propagate_operator_string_gn;
use crate::basis::gn::truncation::TruncationModeGn;
use crate::basis::gn::truncation::term_is_doomed_gn;
use crate::ci::space::CiView;
use crate::coefficient::Coeff;
use crate::operator::GOperator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::trig::EvolutionMode;
use crate::trig::TrigFunction;
use crate::truncation::CoefficientTruncationMode;
use crate::truncation::DoomMode;
use crate::truncation::DoomingIndexSets;
use num_complex::Complex;
use rayon::prelude::*;

/// Symbolic GN coefficients keyed by concrete operator strings.
pub(crate) type SymbolicTermsGn<C = num_complex::Complex<f64>, const W: usize = 4> =
    crate::symbolic_expressions::SymbolicTerms<crate::basis::gn::string::GnString<W>, C>;

/// Propagate symbolic terms through an excitation, saving trig expressions for later evaluation.
/// Use `evolution_mode` to select the branch formulas and save the function choice for `param_idx`.
pub(crate) fn propagate_terms_through_exc<C: Coeff, const W: usize>(
    terms: &mut SymbolicTermsGn<C, W>,
    excitation: GOperator<SpinOrbitalBitString<W>>,
    param_idx: u16,
    coeff_truncation: CoefficientTruncationMode,
    future_generators: Option<&[GOperator<SpinOrbitalBitString<W>>]>,
    occupied_orbitals: Option<&[i64]>,
    ci_view: Option<CiView<'_, W>>,
    doom: DoomMode,
    truncation: TruncationModeGn,
    evolution_mode: EvolutionMode,
) -> Result<(), &'static str> {
    // Encode the reference occupations used by propagation and truncation.
    let occupied = SpinOrbitalBitString::from_indices(occupied_orbitals.unwrap_or_default());

    // Collect the indices reached by the remaining generators for structural dooming.
    let dooming_index_sets = DoomingIndexSets::<W>::new(future_generators.unwrap_or_default());

    let allowed_n_indices = occupied_orbitals
        .zip(future_generators)
        .map(|_| occupied.or(dooming_index_sets.all_future_indices));

    // Workers produce expression contributions without changing the shared trig tree.
    let pending: Result<Vec<_>, _> = terms
        .terms
        .par_iter()
        .map_init(
            CiDoomingCacheGn::default,
            |ci_dooming_cache, (&operator_string, expression_coefficients)| {
                let mut contributions = Vec::new();
                let mut error = None;
                propagate_operator_string_gn(
                    &operator_string,
                    excitation,
                    evolution_mode,
                    &mut |kind, prefactor, branch_operator_string| {
                        // Apply the selected weight truncation to this propagation branch.
                        if truncation.is_term_truncated(&branch_operator_string, occupied) {
                            return;
                        }

                        // Apply structural or CI dooming when its mode is selected.
                        let doomed = match doom {
                            DoomMode::Dooming => term_is_doomed_gn(
                                &branch_operator_string,
                                &dooming_index_sets,
                                allowed_n_indices,
                            ),
                            DoomMode::CIDooming => term_is_doomed_ci_gn(
                                &branch_operator_string,
                                &ci_view.expect("validated CI context"),
                                ci_dooming_cache,
                            ),
                            _ => false,
                        };
                        if doomed {
                            return;
                        }

                        // Reject imaginary branch prefactors when the coefficient type is real.
                        // The tiny offset also permits an absolute tolerance when the real part is zero.
                        let prefactor = evolution_mode.branch_prefactor(kind, prefactor);
                        if C::IS_REAL && prefactor.im.abs() > 1e-9 * (prefactor.re.abs() + 1e-300) {
                            error = Some(
                                "real coefficients cannot represent imaginary propagation branches",
                            );
                            return;
                        }
                        let prefactor = if C::IS_REAL {
                            Complex::new(prefactor.re, 0.0)
                        } else {
                            prefactor
                        };

                        // Append the new trig_function to each coefficient contribution.
                        let trig_function = TrigFunction::new(kind, param_idx);
                        for (&parent, &coefficient) in expression_coefficients.iter() {
                            let coefficient = coefficient.mul_prefactor(prefactor);
                            if !coeff_truncation.is_branch_truncated(
                                &branch_operator_string,
                                coefficient.norm_sqr(),
                            ) {
                                contributions.push((
                                    branch_operator_string,
                                    parent,
                                    trig_function,
                                    coefficient,
                                ));
                            }
                        }
                    },
                );
                match error {
                    Some(error) => Err(error),
                    None => Ok(contributions),
                }
            },
        )
        .collect();

    // Validate all branches before changing the input terms.
    let pending = pending?;
    let out = terms;

    // Merge branches that have matching operator strings and trig expressions.
    out.trig.set_parameter_mode(param_idx, evolution_mode)?;
    out.merge_branches(pending);

    // For CI dooming, search each distinct G operator of the merged terms once.
    let mut saved_ci_results = CiDoomingCacheGn::<W>::default();
    if doom == DoomMode::CIDooming {
        saved_ci_results.add_g_operator_witnesses(
            out.terms
                .par_iter()
                .map(|(operator_string, _)| operator_string),
            &ci_view.expect("validated CI context"),
        );
    }

    // Apply the selected dooming rule to all terms after merging.
    out.terms
        .par_iter_mut()
        .for_each(|(operator_string, expression_coefficients)| {
            let doomed = match doom {
                DoomMode::Dooming => {
                    term_is_doomed_gn(operator_string, &dooming_index_sets, allowed_n_indices)
                }
                DoomMode::CIDooming => term_is_doomed_ci_from_saved_results_gn(
                    operator_string,
                    &ci_view.expect("validated CI context"),
                    &saved_ci_results,
                ),
                _ => false,
            };
            if doomed {
                expression_coefficients.clear();
            }
        });

    // Truncate cancelled coefficients and publish the completed propagation result.
    out.remove_zeros();
    Ok(())
}
