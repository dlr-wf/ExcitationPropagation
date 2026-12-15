//! Bit-string reduction helpers used by dense-matrix and propagation tests.

use super::g_pair_phase;
use crate::basis::gc_canonical::{canon_orient, insert_in_sorted_bits};
use crate::basis::gc_operators::GcOperator;
use crate::basis::gc_operators::SpinOrbitalBitString;
use crate::operator::{COperator, GOperator};
use smallvec::{SmallVec, smallvec};

/// Combine an operator string of C operators into a sum of single C operators (bit-string version of
/// [`reduce_c_operator_string`]).
fn reduce_c_operator_string_bits(
    cs: &[GcOperator<SpinOrbitalBitString>],
) -> SmallVec<[(f64, GcOperator<SpinOrbitalBitString>); 4]> {
    if cs.is_empty() {
        return SmallVec::new();
    }
    let mut acc: SmallVec<[(f64, GcOperator<SpinOrbitalBitString>); 4]> = smallvec![(1.0, cs[0])];
    for c in &cs[1..] {
        let beta = c.sign() as f64;
        let mut next: SmallVec<[(f64, GcOperator<SpinOrbitalBitString>); 4]> = SmallVec::new();
        for &(sigma, a) in &acc {
            let gamma = a.sign() * c.sign();
            next.push((
                sigma,
                // C(gamma)_{a.lower() ∪ c.lower()}^{a.upper() ∪ c.upper()}
                GcOperator::C(COperator {
                    sign: gamma,
                    lower: a.lower().or(c.lower()),
                    upper: a.upper().or(c.upper()),
                }),
            ));
            next.push((
                sigma * beta,
                // C(gamma)_{a.lower() ∪ c.upper()}^{a.upper() ∪ c.lower()}
                GcOperator::C(COperator {
                    sign: gamma,
                    lower: a.lower().or(c.upper()),
                    upper: a.upper().or(c.lower()),
                }),
            ));
        }
        acc = next;
    }
    acc
}

/// Expand a disjoint G operator string into single G operators with their signs.
fn reduce_g_operator_string_bits(
    gs: &[GcOperator<SpinOrbitalBitString>],
) -> SmallVec<[(f64, GcOperator<SpinOrbitalBitString>); 4]> {
    if gs.is_empty() {
        return SmallVec::new();
    }
    let mut acc: SmallVec<[(f64, GcOperator<SpinOrbitalBitString>); 4]> = smallvec![(1.0, gs[0])];
    for g in &gs[1..] {
        let beta = g.sign() as f64;
        let mut next: SmallVec<[(f64, GcOperator<SpinOrbitalBitString>); 4]> = SmallVec::new();
        for &(sigma, a) in &acc {
            let gamma = a.sign() * g.sign();
            let phase = g_pair_phase(
                a.sign(),
                g.sign(),
                a.upper().count() as usize,
                g.upper().count() as usize,
            );
            let r1 = a.lower().cross_inv(g.lower()) + a.upper().cross_inv(g.upper());
            let s1 = if r1 % 2 == 1 { -1.0 } else { 1.0 };
            next.push((
                sigma * phase * s1,
                // G(gamma)_{a.lower() ∪ g.lower()}^{a.upper() ∪ g.upper()}
                GcOperator::G(GOperator {
                    sign: gamma,
                    lower: a.lower().or(g.lower()),
                    upper: a.upper().or(g.upper()),
                }),
            ));
            let r2 = a.lower().cross_inv(g.upper()) + a.upper().cross_inv(g.lower());
            let s2 = if r2 % 2 == 1 { -1.0 } else { 1.0 };
            next.push((
                sigma * phase * beta * s2,
                // G(gamma)_{a.lower() ∪ g.upper()}^{a.upper() ∪ g.lower()}
                GcOperator::G(GOperator {
                    sign: gamma,
                    lower: a.lower().or(g.upper()),
                    upper: a.upper().or(g.lower()),
                }),
            ));
        }
        acc = next;
    }
    acc
}

/// Orient one `GcOperator` with [`canon_orient`] and return the resulting +1/-1 sign.
#[inline]
fn canon_bits(op: &mut GcOperator<SpinOrbitalBitString>) -> f64 {
    if canon_orient(op) { -1.0 } else { 1.0 }
}

/// Reduce an operator string to a sum of short canonical strings,
/// each being a single C, a single G, or one C times one G (bit-string version of
/// [`reduce_op_string`]). Returns `(sign, short_ops)` pairs.
pub(crate) fn reduce_op_string_bits(
    ops: &[GcOperator<SpinOrbitalBitString>],
) -> SmallVec<[(f64, SmallVec<[GcOperator<SpinOrbitalBitString>; 2]>); 4]> {
    let cs: SmallVec<[GcOperator<SpinOrbitalBitString>; 4]> =
        ops.iter().copied().filter(|o| !o.is_g()).collect();
    let gs: SmallVec<[GcOperator<SpinOrbitalBitString>; 4]> =
        ops.iter().copied().filter(|o| o.is_g()).collect();
    reduce_pools_bits(&cs, &gs)
}

/// Combine disjoint C and G operators into short canonical operator strings.
pub(crate) fn reduce_pools_bits(
    cs: &[GcOperator<SpinOrbitalBitString>],
    gs: &[GcOperator<SpinOrbitalBitString>],
) -> SmallVec<[(f64, SmallVec<[GcOperator<SpinOrbitalBitString>; 2]>); 4]> {
    let c_terms = reduce_c_operator_string_bits(cs);
    let g_terms = reduce_g_operator_string_bits(gs);

    let mut out: SmallVec<[(f64, SmallVec<[GcOperator<SpinOrbitalBitString>; 2]>); 4]> =
        SmallVec::new();
    match (c_terms.is_empty(), g_terms.is_empty()) {
        (true, true) => out.push((1.0, SmallVec::new())),
        (false, true) => {
            for (s, mut c) in c_terms {
                let f = canon_bits(&mut c); // Orient the operator and apply its sign to the prefactor.
                let mut v: SmallVec<[GcOperator<SpinOrbitalBitString>; 2]> = SmallVec::new();
                v.push(c);
                out.push((s * f, v));
            }
        }
        (true, false) => {
            for (s, mut g) in g_terms {
                let f = canon_bits(&mut g); // Orient the operator and apply its sign to the prefactor.
                let mut v: SmallVec<[GcOperator<SpinOrbitalBitString>; 2]> = SmallVec::new();
                v.push(g);
                out.push((s * f, v));
            }
        }
        (false, false) => {
            for &(sc, c) in &c_terms {
                for &(sg, g) in &g_terms {
                    let mut cop = c;
                    let fc = canon_bits(&mut cop); // orient the C
                    let mut gop = g;
                    let fg = canon_bits(&mut gop); // orient the G
                    let mut v: SmallVec<[GcOperator<SpinOrbitalBitString>; 2]> = SmallVec::new();
                    insert_in_sorted_bits(&mut v, cop);
                    insert_in_sorted_bits(&mut v, gop);
                    out.push((sc * sg * fc * fg, v));
                }
            }
        }
    }
    out
}
