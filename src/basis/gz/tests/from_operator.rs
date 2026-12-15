use super::*;
use crate::basis::gn::string::oracle::{Mat, ident, matmul};
use crate::basis::gz::string::oracle::z_matrix;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use num_complex::Complex;

/// Return the largest entrywise difference between the matrices.
fn max_abs_diff(a: &Mat, b: &Mat) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

/// Sum the diagonal matrices of the supplied indices expansion.
fn dense_from_pieces(pieces: &[(f64, SpinOrbitalBitString<1>)], n_so: usize) -> Mat {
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

/// The two `C` shapes the Hamiltonian decomposition actually produces, checked in closed form
/// against the dense reference:
#[test]
fn hamiltonian_c_shapes_expand_correctly() {
    const N_SO: usize = 5;
    let dim = 1usize << N_SO;

    for p in 0..N_SO as i64 {
        let pieces = expand_c_to_z::<1>(
            -1,
            SpinOrbitalBitString::empty(),
            SpinOrbitalBitString::from_indices(&[p]),
        );
        let got = dense_from_pieces(&pieces, N_SO);
        let mut want = z_matrix(&[p as usize], N_SO);
        for v in want.iter_mut() {
            *v = -*v;
        }
        assert!(max_abs_diff(&got, &want) < 1e-12, "C(−1)_∅^{{{p}}}");
    }

    for p in 0..N_SO as i64 {
        for q in (p + 1)..N_SO as i64 {
            let pieces = expand_c_to_z::<1>(
                1,
                SpinOrbitalBitString::empty(),
                SpinOrbitalBitString::from_indices(&[p, q]),
            );
            let got = dense_from_pieces(&pieces, N_SO);
            let zz = matmul(
                &z_matrix(&[p as usize], N_SO),
                &z_matrix(&[q as usize], N_SO),
                dim,
            );
            let id = ident(dim);
            let mut want = vec![Complex::new(0.0, 0.0); dim * dim];
            for k in 0..dim * dim {
                want[k] = (id[k] + zz[k]) * 0.5;
            }
            assert!(max_abs_diff(&got, &want) < 1e-12, "C(+1)_∅^{{{p},{q}}}");
        }
    }
}
