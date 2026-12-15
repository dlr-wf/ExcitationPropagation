//! Per-step operator-string canonicalization (C/G reductions).

use crate::basis::Basis;
use crate::basis::g::g_pair_phase;
use crate::basis::gc_canonical::{insert_in_sorted, sort_op_and_check_sign_flip};
use crate::basis::gc_operators::GcOperator;
use crate::basis::gc_term_tables::SymbolicTermsGc;
use crate::coefficient::Coeff;
use crate::operator::{COperator, GOperator};

/// Copy the ordered indices in a followed by b into a new list without sorting them.
/// The caller applies sort_op_and_check_sign_flip when canonical ordering is required.
#[inline]
fn concatenate_indices(a: &[i64], b: &[i64]) -> Vec<i64> {
    let mut v = Vec::with_capacity(a.len() + b.len());
    v.extend_from_slice(a);
    v.extend_from_slice(b);
    v
}

/// Reduce the C operator string `cs` to a sum of individual C operators with prefactors.
fn reduce_c_operator_string(cs: &[&GcOperator<Vec<i64>>]) -> Vec<(f64, GcOperator<Vec<i64>>)> {
    if cs.is_empty() {
        return Vec::new();
    }
    let mut acc: Vec<(f64, GcOperator<Vec<i64>>)> = vec![(1.0, cs[0].clone())];
    for c in &cs[1..] {
        let beta = c.sign();
        let mut next: Vec<(f64, GcOperator<Vec<i64>>)> = Vec::with_capacity(acc.len() * 2);
        for (sigma, a) in &acc {
            let gamma = a.sign() * beta;
            next.push((
                *sigma,
                // C(gamma)_{concatenate_indices(&a.lower(), &c.lower())}^{concatenate_indices(&a.upper(), &c.upper())}
                GcOperator::C(COperator {
                    sign: gamma,
                    lower: concatenate_indices(&a.lower(), &c.lower()),
                    upper: concatenate_indices(&a.upper(), &c.upper()),
                }),
            ));
            next.push((
                *sigma * beta as f64,
                // C(gamma)_{concatenate_indices(&a.lower(), &c.upper())}^{concatenate_indices(&a.upper(), &c.lower())}
                GcOperator::C(COperator {
                    sign: gamma,
                    lower: concatenate_indices(&a.lower(), &c.upper()),
                    upper: concatenate_indices(&a.upper(), &c.lower()),
                }),
            ));
        }
        acc = next;
    }
    acc
}

/// Reduce the G operator string `gs` to a sum of individual G operators with prefactors.
fn reduce_g_operator_string(gs: &[&GcOperator<Vec<i64>>]) -> Vec<(f64, GcOperator<Vec<i64>>)> {
    if gs.is_empty() {
        return Vec::new();
    }
    debug_assert!(
        gs.iter().all(|g| g.lower().len() == g.upper().len()),
        "reduce_g_operator_string: non-number-conserving G (|p| != |q|)"
    );
    let mut acc: Vec<(f64, GcOperator<Vec<i64>>)> = vec![(1.0, gs[0].clone())];
    for g in &gs[1..] {
        let beta = g.sign();
        let mut next: Vec<(f64, GcOperator<Vec<i64>>)> = Vec::with_capacity(acc.len() * 2);
        for (sigma, a) in &acc {
            let gamma = a.sign() * beta;
            let phase = g_pair_phase(a.sign(), beta, a.upper().len(), g.upper().len());
            next.push((
                *sigma * phase,
                // G(gamma)_{concatenate_indices(&a.lower(), &g.lower())}^{concatenate_indices(&a.upper(), &g.upper())}
                GcOperator::G(GOperator {
                    sign: gamma,
                    lower: concatenate_indices(&a.lower(), &g.lower()),
                    upper: concatenate_indices(&a.upper(), &g.upper()),
                }),
            ));
            next.push((
                *sigma * phase * beta as f64,
                // G(gamma)_{concatenate_indices(&a.lower(), &g.upper())}^{concatenate_indices(&a.upper(), &g.lower())}
                GcOperator::G(GOperator {
                    sign: gamma,
                    lower: concatenate_indices(&a.lower(), &g.upper()),
                    upper: concatenate_indices(&a.upper(), &g.lower()),
                }),
            ));
        }
        acc = next;
    }
    acc
}

/// Canonicalize a single operator in place and return the real sign prefactor (`±1`) that
/// [`sort_op_and_check_sign_flip`] dictates.
#[inline]
fn canonicalize_operator(op: &mut GcOperator<Vec<i64>>) -> f64 {
    if sort_op_and_check_sign_flip(op) {
        -1.0
    } else {
        1.0
    }
}

/// Reduce one operator string (an operator string `ops[0]·ops[1]·…`) to a sum of canonical short strings
/// from `{C, G, C·G}` (each ≤ 2 operators).
pub(crate) fn reduce_op_string(
    ops: &[GcOperator<Vec<i64>>],
) -> Vec<(f64, Vec<GcOperator<Vec<i64>>>)> {
    #[cfg(debug_assertions)]
    {
        let mut all: Vec<i64> = Vec::new();
        for o in ops {
            all.extend_from_slice(&o.lower());
            all.extend_from_slice(&o.upper());
        }
        let n = all.len();
        all.sort_unstable();
        all.dedup();
        debug_assert_eq!(
            all.len(),
            n,
            "reduce_op_string: indices not pairwise disjoint"
        );
    }

    // Reduce the C and G parts independently before combining their results.
    let cs: Vec<&GcOperator<Vec<i64>>> = ops.iter().filter(|o| !o.is_g()).collect();
    let gs: Vec<&GcOperator<Vec<i64>>> = ops.iter().filter(|o| o.is_g()).collect();
    let c_terms = reduce_c_operator_string(&cs);
    let g_terms = reduce_g_operator_string(&gs);

    match (c_terms.is_empty(), g_terms.is_empty()) {
        (true, true) => vec![(1.0, Vec::new())],
        (false, true) => c_terms
            .into_iter()
            .map(|(s, mut c)| {
                let f = canonicalize_operator(&mut c);
                (s * f, vec![c])
            })
            .collect(),
        (true, false) => g_terms
            .into_iter()
            .map(|(s, mut g)| {
                let f = canonicalize_operator(&mut g);
                (s * f, vec![g])
            })
            .collect(),
        (false, false) => {
            let mut out = Vec::with_capacity(c_terms.len() * g_terms.len());
            for (sc, c) in &c_terms {
                for (sg, g) in &g_terms {
                    let mut cop = c.clone();
                    let fc = canonicalize_operator(&mut cop);
                    let mut gop = g.clone();
                    let fg = canonicalize_operator(&mut gop);
                    let mut v: Vec<GcOperator<Vec<i64>>> = Vec::with_capacity(2);
                    insert_in_sorted(&mut v, cop);
                    insert_in_sorted(&mut v, gop);
                    out.push((sc * sg * fc * fg, v));
                }
            }
            out
        }
    }
}

/// Reduce every operator string in `src` to its canonical short form and merge the results:
/// Sum coefficients for equal output strings and trig leaves.
/// Truncate squared coefficient magnitudes at or below `coeff_tol` after merging, preserving the trig tree.
pub(crate) fn reduce_prop_terms<C: Coeff, const W: usize>(
    src: &SymbolicTermsGc<C, W>,
    coeff_tol: f64,
) -> SymbolicTermsGc<C, W> {
    let mut out = SymbolicTermsGc::<C, W>::with_basis(Basis::Quinary);
    out.set_trig(src.trig().clone());
    for term in src.iter() {
        let operators = term
            .operators
            .iter()
            .map(|op| op.to_op())
            .map(GcOperator::try_from)
            .collect::<Result<Vec<_>, _>>()
            .expect("GC reduction requires G or C operators");
        for (prefactor, ops) in reduce_op_string(&operators) {
            let ops: Vec<_> = ops.into_iter().map(Into::into).collect();
            for (&leaf, &coefficient) in term.trig_leaves.iter().zip(term.coeffs) {
                out.add(ops.clone(), leaf, coefficient.mul_real(prefactor));
            }
        }
    }
    if let SymbolicTermsGc::<C, W>::Quinary(terms) = &mut out {
        terms.terms.filter_entries(|_, pairs| {
            pairs.truncate(coeff_tol);
            pairs.len() != 0
        });
    }
    out.remove_zeros();
    out
}

#[cfg(test)]
#[path = "tests/reduce_test_support.rs"]
mod test_support;
#[cfg(test)]
pub(crate) use test_support::reduce_op_string_bits;

#[cfg(test)]
#[path = "tests/reduce.rs"]
mod tests;
