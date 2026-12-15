use super::*;
use crate::basis::gz::numeric::NumericTermsGz;
use crate::basis::gz::string::GzString;
use crate::operator::ZString;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use num_complex::Complex;

struct Rng(u64);
impl Rng {
    /// Initialize the deterministic random generator with the supplied seed.
    fn new(seed: u64) -> Self {
        Rng(seed ^ 0xD1B5_4A32_D192_ED03)
    }
    /// Advance the deterministic random state and return the next integer.
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// Return a deterministic random value in [-1, 1).
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// Direct evaluation on hand-built terms: the G-skip, the `±1` parity prefactor, and `Z^∅ = 1`.
#[test]
fn hf_energy_gz_basic() {
    let mut terms: NumericTermsGz<Complex<f64>, 1> = NumericTermsGz::empty(4);
    terms.insert_or_add(
        GzString {
            g_lower: SpinOrbitalBitString::empty(),
            g_upper: SpinOrbitalBitString::empty(),
            // Z_{{0, 1}}
            z: ZString(SpinOrbitalBitString::from_indices(&[0, 1])),
            g_sign: 1,
        },
        Complex::new(3.0, 0.0),
    );
    terms.insert_or_add(
        GzString {
            g_lower: SpinOrbitalBitString::from_indices(&[2]),
            g_upper: SpinOrbitalBitString::from_indices(&[3]),
            // Z_{{0}}
            z: ZString(SpinOrbitalBitString::from_indices(&[0])),
            g_sign: 1,
        },
        Complex::new(100.0, 0.0),
    );
    terms.insert_or_add(
        GzString {
            g_lower: SpinOrbitalBitString::empty(),
            g_upper: SpinOrbitalBitString::empty(),
            // Z_{∅} = I
            z: ZString(SpinOrbitalBitString::empty()),
            g_sign: 1,
        },
        Complex::new(5.0, 0.0),
    );
    let e = numeric_hf_energy_gz(&terms, &[1.0, 1.0, 0.0, 1.0], 10.0);
    assert!((e - (10.0 + 3.0 + 5.0)).abs() < 1e-12, "got {e}");
    let e2 = numeric_hf_energy_gz(&terms, &[1.0, 0.0, 0.0, 1.0], 10.0);
    assert!((e2 - (10.0 - 3.0 + 5.0)).abs() < 1e-12, "got {e2}");
}

/// Check hf energy gz matches c basis reference.
#[test]
fn hf_energy_gz_matches_c_basis_reference() {
    use numpy::ndarray::Array4;

    for (n_spatial, seed) in [(2usize, 1u64), (2, 2), (3, 3), (3, 4)] {
        let n_so = 2 * n_spatial;
        let mut rng = Rng::new(seed);

        let mut h_pq = numpy::ndarray::Array2::<Complex<f64>>::zeros((n_spatial, n_spatial));
        for p in 0..n_spatial {
            for q in p..n_spatial {
                let v = rng.next_f64();
                h_pq[[p, q]] = Complex::new(v, 0.0);
                h_pq[[q, p]] = Complex::new(v, 0.0);
            }
        }

        let mut h_pqrs =
            Array4::<Complex<f64>>::zeros((n_spatial, n_spatial, n_spatial, n_spatial));
        for p in 0..n_spatial {
            for q in 0..n_spatial {
                for r in 0..n_spatial {
                    for s in 0..n_spatial {
                        if h_pqrs[[p, q, r, s]] != Complex::new(0.0, 0.0) {
                            continue;
                        }
                        let c = Complex::new(rng.next_f64(), 0.0);
                        for (a, b, cc, d) in
                            [(p, q, r, s), (q, p, s, r), (r, s, p, q), (s, r, q, p)]
                        {
                            h_pqrs[[a, b, cc, d]] = c;
                        }
                    }
                }
            }
        }

        let h_pq_view = h_pq.view();
        let h_pqrs_view = h_pqrs.view();

        let c_terms: crate::basis::gc_term_tables::SymbolicTermsGc<Complex<f64>> =
            crate::basis::gc_from_operator::from_integrals_ternary_gc(&h_pq_view, &h_pqrs_view);
        let gz_terms: NumericTermsGz<Complex<f64>, 1> =
            crate::basis::gz::from_operator::from_integrals_gz(&h_pq_view, &h_pqrs_view, n_so);

        for occ_seed in 0..6u64 {
            let mut orng = Rng::new(seed * 1000 + occ_seed);
            let mo_occ: Vec<f64> = (0..n_so)
                .map(|_| if orng.next_u64() % 2 == 0 { 1.0 } else { 0.0 })
                .collect();
            let core_constant = 1.23456;

            let e_ref =
                crate::basis::gc_energy::symbolic_hf_energy_gc(&c_terms, &mo_occ, core_constant);
            let e_gz = numeric_hf_energy_gz(&gz_terms, &mo_occ, core_constant);

            assert!(
                (e_ref - e_gz).abs() < 1e-12,
                "n_spatial={n_spatial} seed={seed} occ_seed={occ_seed}: \
                 e_ref={e_ref} e_gz={e_gz} delta={}",
                (e_ref - e_gz).abs()
            );
        }
    }
}
