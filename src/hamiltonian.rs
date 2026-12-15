//! Expand molecular integrals into explicit Hamiltonian contributions.

use crate::operator::{COperator, GOperator};
use num_complex::Complex;
use numpy::ndarray::{ArrayView2, ArrayView4};

use crate::operator::Operator;

use crate::operator::OperatorStringWithCoeff;

/// Map spatial-orbital index `p` in spin block `sigma` to `n_spatial_orbitals * sigma + p`.
/// Require `p < n_spatial_orbitals` and spin block 0 or 1.
pub(crate) fn spin_orbital_index(p: usize, sigma: usize, n_spatial_orbitals: usize) -> usize {
    n_spatial_orbitals * sigma + p
}

/// Append the G contribution with lower spin-orbital index `p`, upper index `q`, relative `sign`, and prefactor `coeff` to `terms`.
/// For equal indices, append the identity and C contributions for sign +1 and nothing for sign -1.
/// Ignore coefficient magnitudes below 1e-15.
fn add_one_body(
    p: usize,
    q: usize,
    coeff: f64,
    sign: i8,
    terms: &mut Vec<OperatorStringWithCoeff>,
) {
    if coeff.abs() < 1e-15 {
        return;
    }
    if p == q {
        if sign == 1 {
            terms.push(OperatorStringWithCoeff {
                coeff: Complex::new(coeff, 0.0),
                ops: vec![],
            }); // scalar 1 part
            terms.push(OperatorStringWithCoeff {
                coeff: Complex::new(coeff, 0.0),
                // C(-1)_{∅}^{p}
                ops: vec![Operator::C(COperator {
                    sign: -1,
                    lower: vec![],
                    upper: vec![p as i64],
                })],
            });
        }
    } else {
        terms.push(OperatorStringWithCoeff {
            coeff: Complex::new(coeff, 0.0),
            // G(sign)_{p}^{q}
            ops: vec![Operator::G(GOperator {
                sign,
                lower: vec![p as i64],
                upper: vec![q as i64],
            })],
        });
    }
}

/// Append the G/C expansion with ordered lower indices `lower_index_0`, `lower_index_1`
/// and upper indices `upper_index_0`, `upper_index_1` to `terms`, scaled by `coeff` and relative `sign`.
/// Shared lower and upper indices determine the C contributions.
/// Append nothing for coefficient magnitudes below 1e-15 or repeated indices on either side.
fn add_two_body(
    lower_index_0: usize,
    lower_index_1: usize,
    upper_index_0: usize,
    upper_index_1: usize,
    coeff: f64,
    sign: i8,
    terms: &mut Vec<OperatorStringWithCoeff>,
) {
    if coeff.abs() < 1e-15 {
        return;
    }
    if lower_index_0 == lower_index_1 || upper_index_0 == upper_index_1 {
        return;
    }

    // Count shared creation and annihilation indices to select the G and C expansion.
    let lower_0_matches_upper_0 = lower_index_0 == upper_index_0;
    let lower_0_matches_upper_1 = lower_index_0 == upper_index_1;
    let lower_1_matches_upper_0 = lower_index_1 == upper_index_0;
    let lower_1_matches_upper_1 = lower_index_1 == upper_index_1;
    let n_matches = [
        lower_0_matches_upper_0,
        lower_0_matches_upper_1,
        lower_1_matches_upper_0,
        lower_1_matches_upper_1,
    ]
    .iter()
    .filter(|&&x| x)
    .count();

    // Use pure G, mixed GC, or pure C strings for 0, 1, or 2 shared indices.
    match n_matches {
        0 => {
            terms.push(OperatorStringWithCoeff {
                coeff: Complex::new(coeff, 0.0),
                // G(sign)_{lower_index_0,lower_index_1}^{upper_index_0,upper_index_1}
                ops: vec![Operator::G(GOperator {
                    sign,
                    lower: vec![lower_index_0 as i64, lower_index_1 as i64],
                    upper: vec![upper_index_0 as i64, upper_index_1 as i64],
                })],
            });
        }

        1 => {
            let (shared_index, remaining_lower_index, remaining_upper_index, prefactor) =
                if lower_0_matches_upper_0 {
                    (lower_index_0, lower_index_1, upper_index_1, -1.0)
                } else if lower_0_matches_upper_1 {
                    (lower_index_0, lower_index_1, upper_index_0, 1.0)
                } else if lower_1_matches_upper_0 {
                    (lower_index_1, lower_index_0, upper_index_1, 1.0)
                } else {
                    (lower_index_1, lower_index_0, upper_index_0, -1.0)
                };
            add_one_body(
                remaining_lower_index,
                remaining_upper_index,
                prefactor * coeff / 2.0,
                sign,
                terms,
            );
            terms.push(OperatorStringWithCoeff {
                coeff: Complex::new(prefactor * coeff / 2.0, 0.0),
                ops: vec![
                    // C(-1)_{∅}^{shared_index}
                    Operator::C(COperator {
                        sign: -1,
                        lower: vec![],
                        upper: vec![shared_index as i64],
                    }),
                    // G(sign)_{remaining_lower_index}^{remaining_upper_index}
                    Operator::G(GOperator {
                        sign,
                        lower: vec![remaining_lower_index as i64],
                        upper: vec![remaining_upper_index as i64],
                    }),
                ],
            });
        }

        2 => {
            if sign == -1 {
                return;
            }
            if lower_0_matches_upper_1 && lower_1_matches_upper_0 {
                let (p, q) = (lower_index_0 as i64, lower_index_1 as i64);
                terms.push(OperatorStringWithCoeff {
                    coeff: Complex::new(coeff, 0.0),
                    // C(1)_{∅}^{p,q}
                    ops: vec![Operator::C(COperator {
                        sign: 1,
                        lower: vec![],
                        upper: vec![p, q],
                    })],
                });
                terms.push(OperatorStringWithCoeff {
                    coeff: Complex::new(coeff / 2.0, 0.0),
                    // C(-1)_{∅}^{p}
                    ops: vec![Operator::C(COperator {
                        sign: -1,
                        lower: vec![],
                        upper: vec![p],
                    })],
                });
                terms.push(OperatorStringWithCoeff {
                    coeff: Complex::new(coeff / 2.0, 0.0),
                    // C(-1)_{∅}^{q}
                    ops: vec![Operator::C(COperator {
                        sign: -1,
                        lower: vec![],
                        upper: vec![q],
                    })],
                });
            } else if lower_0_matches_upper_0 && lower_1_matches_upper_1 {
                let (p, q) = (lower_index_0 as i64, lower_index_1 as i64);
                terms.push(OperatorStringWithCoeff {
                    coeff: Complex::new(-coeff, 0.0),
                    // C(1)_{∅}^{p,q}
                    ops: vec![Operator::C(COperator {
                        sign: 1,
                        lower: vec![],
                        upper: vec![p, q],
                    })],
                });
                terms.push(OperatorStringWithCoeff {
                    coeff: Complex::new(-coeff / 2.0, 0.0),
                    // C(-1)_{∅}^{p}
                    ops: vec![Operator::C(COperator {
                        sign: -1,
                        lower: vec![],
                        upper: vec![p],
                    })],
                });
                terms.push(OperatorStringWithCoeff {
                    coeff: Complex::new(-coeff / 2.0, 0.0),
                    // C(-1)_{∅}^{q}
                    ops: vec![Operator::C(COperator {
                        sign: -1,
                        lower: vec![],
                        upper: vec![q],
                    })],
                });
            }
        }

        _ => {} // n_matches > 2 not possible given lower_index_0≠lower_index_1 and upper_index_0≠upper_index_1
    }
}

/// One- and two-electron integrals indexed by spatial orbitals.
/// `h_pqrs[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂`.
/// This equals `(ps|qr)` in chemist notation.
/// Indices `p,s` share one electron coordinate and spin σ, and `q,r` share the other coordinate and spin τ.
/// Use `spin_orbital_index(p, σ, n_spatial_orbitals)` to obtain the corresponding spin-orbital index.
pub(crate) enum Integrals<'a> {
    /// Spin-restricted: the same spatial integrals for every (σ, τ).
    Restricted {
        h_pq: ArrayView2<'a, Complex<f64>>,
        h_pqrs: ArrayView4<'a, Complex<f64>>,
    },
    /// Spin-unrestricted (UHF): `h_pq[σ]`, `h_pqrs_same[σ]` for σ = τ, and `h_pqrs_01` for (σ, τ) = (0,
    /// 1), i.e. p,s in block 0 and q,r in block 1. The (1, 0) block is the same integral with the
    /// two electrons swapped: `h_pqrs_01[[q, p, s, r]]`.
    SpinResolved {
        h_pq: [ArrayView2<'a, Complex<f64>>; 2],
        h_pqrs_same: [ArrayView4<'a, Complex<f64>>; 2],
        h_pqrs_01: ArrayView4<'a, Complex<f64>>,
    },
}

impl Integrals<'_> {
    /// Return the number of spatial orbitals represented by the integrals.
    fn n_spatial_orbitals(&self) -> usize {
        match self {
            Integrals::Restricted { h_pq, .. } => h_pq.shape()[0],
            Integrals::SpinResolved { h_pq, .. } => h_pq[0].shape()[0],
        }
    }

    /// Read the one-electron integral for the spin and spatial orbital pair.
    #[inline]
    fn one(&self, sigma: usize, p: usize, q: usize) -> Complex<f64> {
        match self {
            Integrals::Restricted { h_pq, .. } => h_pq[[p, q]],
            Integrals::SpinResolved { h_pq, .. } => h_pq[sigma][[p, q]],
        }
    }

    /// Read the two-electron integral for the spin pair and four spatial orbitals.
    #[inline]
    fn two(
        &self,
        sigma: usize,
        tau: usize,
        p: usize,
        q: usize,
        r: usize,
        s: usize,
    ) -> Complex<f64> {
        match self {
            Integrals::Restricted { h_pqrs, .. } => h_pqrs[[p, q, r, s]],
            Integrals::SpinResolved {
                h_pqrs_same,
                h_pqrs_01,
                ..
            } => match (sigma, tau) {
                (0, 1) => h_pqrs_01[[p, q, r, s]],
                (1, 0) => h_pqrs_01[[q, p, s, r]],
                _ => h_pqrs_same[sigma][[p, q, r, s]],
            },
        }
    }
}

/// Shared body of H+ (`imag = false`: real parts, sign +1) and H- (`imag = true`: imaginary parts,
/// sign -1).
fn hamiltonian_part(ints: &Integrals, imag: bool) -> Vec<OperatorStringWithCoeff> {
    let part = |z: Complex<f64>| if imag { z.im } else { z.re };
    let sign: i8 = if imag { -1 } else { 1 };
    let n_spatial_orbitals = ints.n_spatial_orbitals();
    let mut terms: Vec<OperatorStringWithCoeff> = Vec::new();
    for p in 0..n_spatial_orbitals {
        for q in 0..n_spatial_orbitals {
            for sigma in 0..2usize {
                let coeff = 0.5 * part(ints.one(sigma, p, q));
                add_one_body(
                    spin_orbital_index(q, sigma, n_spatial_orbitals),
                    spin_orbital_index(p, sigma, n_spatial_orbitals),
                    coeff,
                    sign,
                    &mut terms,
                );
            }
        }
    }
    for p in 0..n_spatial_orbitals {
        for q in 0..n_spatial_orbitals {
            for r in 0..n_spatial_orbitals {
                for s in 0..n_spatial_orbitals {
                    for sigma in 0..2usize {
                        for tau in 0..2usize {
                            let coeff = 0.25 * part(ints.two(sigma, tau, p, q, r, s));
                            if coeff.abs() < 1e-15 {
                                continue;
                            }
                            add_two_body(
                                spin_orbital_index(r, tau, n_spatial_orbitals),
                                spin_orbital_index(s, sigma, n_spatial_orbitals),
                                spin_orbital_index(p, sigma, n_spatial_orbitals),
                                spin_orbital_index(q, tau, n_spatial_orbitals),
                                coeff,
                                sign,
                                &mut terms,
                            );
                        }
                    }
                }
            }
        }
    }

    terms
}

/// H+ followed by H-, the flat term list every basis builder starts from.
pub(crate) fn hamiltonian_raw_terms(ints: &Integrals) -> Vec<OperatorStringWithCoeff> {
    let mut terms = hamiltonian_part(ints, false);
    terms.extend(hamiltonian_part(ints, true));
    terms
}
