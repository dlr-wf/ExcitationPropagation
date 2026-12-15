use super::*;
use crate::basis::gn::string::oracle::*;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use num_complex::Complex;

/// Closed-form assertion: `C(-1)_∅^{p} = 2N^p - 1`, checked directly against the dense reference for a
/// range of single indices.
#[test]
fn c_minus_single_closed_form() {
    const N_SO: usize = 5;
    for p in 0..N_SO {
        let terms = expand_c::<1>(
            -1,
            SpinOrbitalBitString::empty(),
            SpinOrbitalBitString::from_indices(&[p as i64]),
        );
        let dim = 1usize << N_SO;
        let mut acc = vec![num_complex::Complex::new(0.0, 0.0); dim * dim];
        for (sign, w) in &terms {
            let idx: Vec<usize> = w.iter_bits().collect();
            let m = n_matrix(&idx, N_SO);
            for k in 0..dim * dim {
                acc[k] += num_complex::Complex::new(*sign, 0.0) * m[k];
            }
        }
        let np = n_matrix(&[p], N_SO);
        let id = ident(dim);
        let mut expected = vec![num_complex::Complex::new(0.0, 0.0); dim * dim];
        for k in 0..dim * dim {
            expected[k] = num_complex::Complex::new(2.0, 0.0) * np[k] - id[k];
        }
        for k in 0..dim * dim {
            assert!((acc[k] - expected[k]).norm() < 1e-12, "p={p} k={k}");
        }
    }
}

/// Closed-form assertion: `C(+1)_∅^{p,q} = 2N^{pq} - N^p - N^q + 1`, checked directly against the
/// dense reference for a range of index pairs.
#[test]
fn c_plus_pair_closed_form() {
    const N_SO: usize = 5;
    for p in 0..N_SO {
        for q in (p + 1)..N_SO {
            let terms = expand_c::<1>(
                1,
                SpinOrbitalBitString::empty(),
                SpinOrbitalBitString::from_indices(&[p as i64, q as i64]),
            );
            let dim = 1usize << N_SO;
            let mut acc = vec![num_complex::Complex::new(0.0, 0.0); dim * dim];
            for (sign, w) in &terms {
                let idx: Vec<usize> = w.iter_bits().collect();
                let m = n_matrix(&idx, N_SO);
                for k in 0..dim * dim {
                    acc[k] += num_complex::Complex::new(*sign, 0.0) * m[k];
                }
            }
            let npq = n_matrix(&[p, q], N_SO);
            let np = n_matrix(&[p], N_SO);
            let nq = n_matrix(&[q], N_SO);
            let id = ident(dim);
            let mut expected = vec![num_complex::Complex::new(0.0, 0.0); dim * dim];
            for k in 0..dim * dim {
                expected[k] = num_complex::Complex::new(2.0, 0.0) * npq[k] - np[k] - nq[k] + id[k];
            }
            for k in 0..dim * dim {
                assert!((acc[k] - expected[k]).norm() < 1e-12, "p={p} q={q} k={k}");
            }
        }
    }
}

/// Check gn from integrals runs.
#[test]
fn gn_from_integrals_runs() {
    use numpy::ndarray::array;
    let h_pq = array![[Complex::new(1.0, 0.0)]];
    let h_pqrs = array![[[[Complex::new(0.0, 0.0)]]]];
    let terms: NumericTermsGn<Complex<f64>, 1> = from_integrals_gn(&h_pq.view(), &h_pqrs.view(), 2);
    assert!(terms.n_ops() > 0);
}
