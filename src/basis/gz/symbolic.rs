//! Symbolic propagation in the GZ basis.

use crate::basis::gz::ci::{
    CiDoomingCacheGz, term_is_doomed_ci_from_saved_results_gz, term_is_doomed_ci_gz,
};
use crate::basis::gz::propagation_core::propagate_operator_string_gz;
use crate::basis::gz::truncation::TruncationModeGz;
use crate::basis::gz::truncation::term_is_doomed_gz;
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

/// Symbolic GZ coefficients keyed by concrete operator strings.
pub(crate) type SymbolicTermsGz<C = num_complex::Complex<f64>, const W: usize = 4> =
    crate::symbolic_expressions::SymbolicTerms<crate::basis::gz::string::GzString<W>, C>;

/// Propagate symbolic terms through an excitation, saving trig expressions for later evaluation.
/// Use `evolution_mode` to select the branch formulas and save the function choice for `param_idx`.
pub(crate) fn propagate_terms_through_exc<C: Coeff, const W: usize>(
    terms: &mut SymbolicTermsGz<C, W>,
    excitation: GOperator<SpinOrbitalBitString<W>>,
    param_idx: u16,
    coeff_truncation: CoefficientTruncationMode,
    future_generators: Option<&[GOperator<SpinOrbitalBitString<W>>]>,
    _occupied_orbitals: Option<&[i64]>,
    ci_view: Option<CiView<'_, W>>,
    doom: DoomMode,
    truncation: TruncationModeGz,
    evolution_mode: EvolutionMode,
) -> Result<(), &'static str> {
    // Collect the indices reached by the remaining generators for structural dooming.
    let dooming_index_sets = DoomingIndexSets::<W>::new(future_generators.unwrap_or_default());

    // Workers produce expression contributions without changing the shared trig tree.
    let pending: Result<Vec<_>, _> = terms
        .terms
        .par_iter()
        .map_init(
            CiDoomingCacheGz::default,
            |ci_dooming_cache, (&operator_string, expression_coefficients)| {
                let mut contributions = Vec::new();
                let mut error = None;
                propagate_operator_string_gz(
                    &operator_string,
                    excitation,
                    evolution_mode,
                    &mut |kind, prefactor, branch_operator_string| {
                        // Apply the selected weight truncation to this propagation branch.
                        if truncation.is_term_truncated(&branch_operator_string) {
                            return;
                        }

                        // Apply structural or CI dooming when its mode is selected.
                        let doomed = match doom {
                            DoomMode::Dooming => {
                                term_is_doomed_gz(&branch_operator_string, &dooming_index_sets)
                            }
                            DoomMode::CIDooming => term_is_doomed_ci_gz(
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
    let mut saved_ci_results = CiDoomingCacheGz::<W>::default();
    if doom == DoomMode::CIDooming {
        saved_ci_results.add_g_operator_results(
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
                DoomMode::Dooming => term_is_doomed_gz(operator_string, &dooming_index_sets),
                DoomMode::CIDooming => term_is_doomed_ci_from_saved_results_gz(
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
