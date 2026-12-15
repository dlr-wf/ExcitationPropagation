use super::*;
use crate::hamiltonian::spin_orbital_index;
use numpy::ndarray::array;

/// Check spin_orbital_index.
#[test]
fn test_so() {
    assert_eq!(spin_orbital_index(0, 0, 4), 0);
    assert_eq!(spin_orbital_index(3, 0, 4), 3);
    assert_eq!(spin_orbital_index(0, 1, 4), 4);
    assert_eq!(spin_orbital_index(3, 1, 4), 7);
}

/// Check from integrals runs.
#[test]
fn test_from_integrals_runs() {
    let h_pq = array![[Complex::new(1.0, 0.0)]];
    let h_pqrs = array![[[[Complex::new(0.0, 0.0)]]]];
    let merged: SymbolicTermsGc<Complex<f64>> =
        from_integrals_ternary_gc(&h_pq.view(), &h_pqrs.view());
    assert!(merged.n_ops() > 0);
}

/// UHF builder with identical blocks must produce exactly the restricted term list.
#[test]
fn spin_resolved_equal_blocks_matches_restricted() {
    use numpy::ndarray::{Array2, Array4};
    let n = 3;
    let h1 = Array2::from_shape_fn((n, n), |(p, q)| {
        Complex::new(((p + 2 * q) as f64).sin() + ((q + 2 * p) as f64).sin(), 0.0)
    });
    let chem = Array4::from_shape_fn((n, n, n, n), |(p, q, r, s)| {
        let (a, b) = (p.min(q), p.max(q));
        let (c, d) = (r.min(s), r.max(s));
        let ((a, b), (c, d)) = if (a, b) <= (c, d) {
            ((a, b), (c, d))
        } else {
            ((c, d), (a, b))
        };
        ((a + 3 * b + 5 * c + 7 * d) as f64).cos()
    });
    let ep = Array4::from_shape_fn((n, n, n, n), |(p, q, r, s)| {
        Complex::new(chem[[p, s, q, r]], 0.0)
    });
    let restricted = hamiltonian_raw_terms(&Integrals::Restricted {
        h_pq: h1.view(),
        h_pqrs: ep.view(),
    });
    let uhf = hamiltonian_raw_terms(&Integrals::SpinResolved {
        h_pq: [h1.view(), h1.view()],
        h_pqrs_same: [ep.view(), ep.view()],
        h_pqrs_01: ep.view(),
    });
    assert_eq!(restricted.len(), uhf.len());
    for (a, b) in restricted.iter().zip(uhf.iter()) {
        assert_eq!(a.coeff, b.coeff);
        assert_eq!(a.ops, b.ops);
    }
}
