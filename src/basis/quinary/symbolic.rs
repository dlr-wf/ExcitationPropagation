//! Symbolic propagation in the quinary basis.

use crate::basis::quinary::propagation_core::propagate_operator_string_quinary;
use crate::basis::quinary::string::QuinaryString;
use crate::ci::space::CiView;
use crate::coefficient::Coeff;
use crate::operator::GOperator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::trig::EvolutionMode;

use crate::basis::gc_truncation::TruncationModeGc;
use crate::trig::TrigFunction;
use crate::truncation::CoefficientTruncationMode;
use crate::truncation::DoomMode;
use rayon::prelude::*;

#[cfg(test)]
#[path = "tests/symbolic_reference.rs"]
pub(crate) mod reference;
#[cfg(test)]
#[path = "tests/symbolic_shared.rs"]
mod shared_tests;

/// Symbolic quinary terms indexed by complete quinary operator strings.
pub(crate) type SymbolicTermsQuinary<C, const W: usize = 2> =
    crate::symbolic_expressions::SymbolicTerms<QuinaryString<W>, C>;

/// Propagate quinary terms through `exc` and append expressions using `param_idx`.
/// Apply the selected coefficient and weight truncation, then doom terms using the
/// remaining generators, reference occupations, and optional ci_view.
/// Use `evolution_mode` to select the branch formulas and save the function choice for `param_idx`.
pub(crate) fn propagate_terms_through_exc<C: Coeff, const W: usize>(
    terms: &mut SymbolicTermsQuinary<C, W>,
    exc: GOperator<crate::basis::gc_operators::SpinOrbitalBitString<W>>,
    param_idx: u16,
    coeff_truncation: CoefficientTruncationMode,
    future_generators: Option<&[GOperator<SpinOrbitalBitString<W>>]>,
    occupied_orbitals: Option<&[i64]>,
    ci_view: Option<CiView<'_, W>>,
    doom: DoomMode,
    truncation: TruncationModeGc,
    evolution_mode: EvolutionMode,
) -> Result<(), &'static str> {
    use crate::basis::gc_ci::{
        CiDoomingCacheGc, g_operators_key_gc, term_is_doomed_ci_from_saved_results_gc,
    };
    use crate::basis::gc_truncation::{DoomingIndexSetsGc, term_is_doomed_gc};

    // Generate branches from the input strings before changing any terms.
    let pending = terms
        .terms
        .par_iter()
        .map(|(&string, expression_coefficients)| {
            let mut branches = Vec::new();
            propagate_operator_string_quinary(
                string,
                &exc,
                evolution_mode,
                &mut |kind, prefactor, branch| {
                    // Apply weight truncation to each new operator string.
                    if truncation.is_term_truncated(&branch) {
                        return;
                    }

                    // Apply coefficient truncation to each expression contribution.
                    let prefactor = evolution_mode.branch_prefactor(kind, prefactor);
                    C::validate_prefactor(prefactor);
                    let trig = TrigFunction::new(kind, param_idx);
                    for (&parent, &coefficient) in expression_coefficients.iter() {
                        let coefficient = coefficient.mul_prefactor(prefactor);
                        if !coeff_truncation.is_branch_truncated(&branch, coefficient.norm_sqr()) {
                            branches.push((branch, parent, trig, coefficient));
                        }
                    }
                },
            );
            branches
        })
        .collect::<Vec<_>>();

    // Merge matching strings and expressions without evaluating their trig_functions.
    terms.trig.set_parameter_mode(param_idx, evolution_mode)?;
    terms.merge_branches(pending);

    // Apply structural and optional CI dooming after merging when selected.
    if doom != DoomMode::Off {
        let occupied: Vec<u16> = occupied_orbitals
            .unwrap_or_default()
            .iter()
            .map(|&index| index as u16)
            .collect();
        let index_sets = DoomingIndexSetsGc::<W>::build(
            Some(future_generators.unwrap_or_default()),
            Some(&occupied),
        )
        .expect("future generators are provided");
        // With CI dooming, search the G operators of each distinct string kept by structural dooming once.
        let mut saved_ci_results = CiDoomingCacheGc::<W>::default();
        if let Some(ci_view) = ci_view.as_ref() {
            saved_ci_results.add_g_operator_witnesses(
                terms
                    .terms
                    .par_iter()
                    .filter(|(string, _)| !term_is_doomed_gc(*string, &index_sets))
                    .map(|(string, _)| g_operators_key_gc(string)),
                ci_view,
            );
        }

        // Decide for each string in parallel, then truncate the strings ruled out by the checks.
        let keep_by_string: Vec<bool> = terms
            .terms
            .par_iter()
            .map(|(string, _)| {
                !term_is_doomed_gc(string, &index_sets)
                    && ci_view.as_ref().is_none_or(|ci_view| {
                        !term_is_doomed_ci_from_saved_results_gc(string, ci_view, &saved_ci_results)
                    })
            })
            .collect();
        let mut keep_by_string = keep_by_string.into_iter();
        terms
            .terms
            .filter_entries(|_, _| keep_by_string.next().expect("one decision per string"));
    }

    // Remove expressions whose coefficients cancel and strings with no expressions.
    terms.remove_zeros();
    Ok(())
}
