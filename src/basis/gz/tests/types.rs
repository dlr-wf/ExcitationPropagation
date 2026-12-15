use super::oracle::*;
use super::*;
use crate::basis::gn::string::oracle::{Mat, ident};
use crate::operator::ZString;
use num_complex::Complex;

/// Sum diagonal matrices from the supplied expansion coefficients and index sets.
fn dense_from_expansion<const W: usize>(
    pieces: &[(f64, SpinOrbitalBitString<W>)],
    n_so: usize,
) -> Mat {
    let dim = 1usize << n_so;
    let mut acc = vec![Complex::new(0.0, 0.0); dim * dim];
    for (c, w) in pieces {
        let idx: Vec<usize> = w.iter_bits().collect();
        let m = z_matrix(&idx, n_so);
        for k in 0..dim * dim {
            acc[k] += Complex::new(*c, 0.0) * m[k];
        }
    }
    acc
}

/// Dense `C(λ)_p^q = N^q N̄^p + λ N^p N̄^q`, built straight from the definition.
fn dense_c(lambda: i8, p: &[usize], q: &[usize], n_so: usize) -> Mat {
    let dim = 1usize << n_so;
    let mut m = vec![Complex::new(0.0, 0.0); dim * dim];
    for c in 0..dim {
        let nq: f64 = if q
            .iter()
            .all(|&i| crate::basis::gn::string::oracle::bit(c, i))
        {
            1.0
        } else {
            0.0
        };
        let nbp: f64 = if p
            .iter()
            .all(|&i| !crate::basis::gn::string::oracle::bit(c, i))
        {
            1.0
        } else {
            0.0
        };
        let np: f64 = if p
            .iter()
            .all(|&i| crate::basis::gn::string::oracle::bit(c, i))
        {
            1.0
        } else {
            0.0
        };
        let nbq: f64 = if q
            .iter()
            .all(|&i| !crate::basis::gn::string::oracle::bit(c, i))
        {
            1.0
        } else {
            0.0
        };
        m[c * dim + c] = Complex::new(nq * nbp + (lambda as f64) * np * nbq, 0.0);
    }
    m
}

/// Return the largest entrywise difference between the matrices.
fn max_abs_diff(a: &Mat, b: &Mat) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

/// `expand_c_to_z` against the dense definition, for EVERY disjoint `(p,q)` pair on 5 modes and
/// both `λ`. This is the identity the whole propagation rests on.
#[test]
fn expand_c_to_z_matches_dense_definition() {
    const N_SO: usize = 5;
    let all: Vec<usize> = (0..N_SO).collect();
    let mut checked = 0usize;
    for pm in 0..(1u32 << N_SO) {
        for qm in 0..(1u32 << N_SO) {
            if pm & qm != 0 {
                continue; // p and q must be disjoint
            }
            let p: Vec<usize> = all
                .iter()
                .copied()
                .filter(|&i| (pm >> i) & 1 == 1)
                .collect();
            let q: Vec<usize> = all
                .iter()
                .copied()
                .filter(|&i| (qm >> i) & 1 == 1)
                .collect();
            let p_indices = SpinOrbitalBitString::<1>::from_indices(
                &p.iter().map(|&i| i as i64).collect::<Vec<_>>(),
            );
            let q_indices = SpinOrbitalBitString::<1>::from_indices(
                &q.iter().map(|&i| i as i64).collect::<Vec<_>>(),
            );
            for lambda in [1i8, -1i8] {
                let pieces = expand_c_to_z(lambda, p_indices, q_indices);
                let got = dense_from_expansion(&pieces, N_SO);
                let want = dense_c(lambda, &p, &q, N_SO);
                assert!(
                    max_abs_diff(&got, &want) < 1e-12,
                    "expand_c_to_z(λ={lambda}, p={p:?}, q={q:?}) mismatch"
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 400, "coverage too thin: only {checked} cases");
}

/// Empty C index sets give the identity with prefactor 2.0 for sign +1.
/// Sign -1 gives no contributions because C(-1)_∅^∅ = 0.
#[test]
fn expand_c_to_z_degenerate_is_two_or_nothing() {
    let e = SpinOrbitalBitString::<1>::empty();
    let plus = expand_c_to_z(1, e, e);
    assert_eq!(plus.len(), 1);
    assert_eq!(plus[0].0, 2.0);
    assert!(plus[0].1.is_empty());

    let minus = expand_c_to_z(-1, e, e);
    assert!(
        minus.is_empty(),
        "C(−1)_∅^∅ must expand to nothing (it is 0)"
    );
}

/// Half the subsets survive the parity filter (all of them when the index set is empty and `λ = +1`).
#[test]
fn expand_c_to_z_keeps_exactly_half() {
    for k in 1..=4usize {
        let idx: Vec<i64> = (0..k as i64).collect();
        let p = SpinOrbitalBitString::<1>::from_indices(&idx);
        let e = SpinOrbitalBitString::<1>::empty();
        for lambda in [1i8, -1i8] {
            let got = expand_c_to_z(lambda, p, e).len();
            assert_eq!(got, 1 << (k - 1), "λ={lambda}, |p|={k}");
        }
    }
}

/// `Z^u · Z^v = Z^{u Δ v}`, so multiplying two Z strings produces one Z string.
#[test]
fn z_monomials_multiply_by_xor() {
    const N_SO: usize = 4;
    let dim = 1usize << N_SO;
    for um in 0..(1u32 << N_SO) {
        for vm in 0..(1u32 << N_SO) {
            let u: Vec<usize> = (0..N_SO).filter(|&i| (um >> i) & 1 == 1).collect();
            let v: Vec<usize> = (0..N_SO).filter(|&i| (vm >> i) & 1 == 1).collect();
            let prod = crate::basis::gn::string::oracle::matmul(
                &z_matrix(&u, N_SO),
                &z_matrix(&v, N_SO),
                dim,
            );
            let x: Vec<usize> = (0..N_SO).filter(|&i| ((um ^ vm) >> i) & 1 == 1).collect();
            assert!(max_abs_diff(&prod, &z_matrix(&x, N_SO)) < 1e-12);
        }
    }
}

/// Check symmetric difference is symmetric difference.
#[test]
fn symmetric_difference_matches_index_sets() {
    let a = SpinOrbitalBitString::<2>::from_indices(&[1, 5, 70]);
    let b = SpinOrbitalBitString::<2>::from_indices(&[5, 9, 70]);
    let x: Vec<usize> = a.xor(b).iter_bits().collect();
    assert_eq!(x, vec![1, 9]);
    assert!(a.xor(a).is_empty());
}

/// Check majorana weight is g plus two z.
#[test]
fn majorana_weight_is_g_plus_two_z() {
    let op = GzString::<1> {
        g_lower: SpinOrbitalBitString::from_indices(&[0]),
        g_upper: SpinOrbitalBitString::from_indices(&[1]),
        // Z_{{2, 3, 4}}
        z: ZString(SpinOrbitalBitString::from_indices(&[2, 3, 4])),
        g_sign: 1,
    };
    assert_eq!(op.g_weight(), 2);
    assert_eq!(op.z_weight(), 3);
    assert_eq!(op.majorana_weight(), 2 + 2 * 3);
    op.debug_check();
}

/// `Z^r` is `±1` everywhere and never zero. This is the fact that removes any HF-relative threshold and
/// that makes energy readout a fully cancelling sum.
#[test]
fn z_matrix_is_never_zero_on_the_diagonal() {
    const N_SO: usize = 4;
    let dim = 1usize << N_SO;
    let m = z_matrix(&[0, 2], N_SO);
    for c in 0..dim {
        assert_eq!(m[c * dim + c].norm(), 1.0);
    }
    assert!(max_abs_diff(&z_matrix(&[], N_SO), &ident(dim)) < 1e-12);
}
