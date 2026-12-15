use super::*;
use crate::basis::gn::string::GnString;
use crate::operator::NString;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use num_complex::Complex;

struct Rng(u64);
impl Rng {
    /// Initialize the deterministic random generator with the supplied seed.
    fn new(seed: u64) -> Self {
        Rng(seed ^ 0xD1B54A32D192ED03)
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

/// Direct evaluation of `numeric_hf_energy_gn` for a hand-built `NumericTermsGn<_, 1>` with a single N-only term
/// and a single G-carrying term, checking the G-skip and the plain operator string-of-occupations rule
/// without going through a full Hamiltonian.
#[test]
fn hf_energy_gn_basic() {
    let mut terms: NumericTermsGn<Complex<f64>, 1> = NumericTermsGn::empty(4);
    terms.insert_or_add(
        GnString {
            g_lower: SpinOrbitalBitString::empty(),
            g_upper: SpinOrbitalBitString::empty(),
            // N^{{0, 1}}
            n: NString(SpinOrbitalBitString::from_indices(&[0, 1])),
            g_sign: 1,
        },
        Complex::new(3.0, 0.0),
    );
    terms.insert_or_add(
        GnString {
            g_lower: SpinOrbitalBitString::from_indices(&[2]),
            g_upper: SpinOrbitalBitString::from_indices(&[3]),
            // N^{{0}}
            n: NString(SpinOrbitalBitString::from_indices(&[0])),
            g_sign: 1,
        },
        Complex::new(100.0, 0.0),
    );
    terms.insert_or_add(
        GnString {
            g_lower: SpinOrbitalBitString::empty(),
            g_upper: SpinOrbitalBitString::empty(),
            // N^{∅} = I
            n: NString(SpinOrbitalBitString::empty()),
            g_sign: 1,
        },
        Complex::new(5.0, 0.0),
    );

    let mo_occ = [1.0, 1.0, 0.0, 1.0];
    let e = numeric_hf_energy_gn(&terms, &mo_occ, 10.0);
    assert!((e - 18.0).abs() < 1e-12, "got {e}");

    let mo_occ2 = [1.0, 0.0, 0.0, 1.0];
    let e2 = numeric_hf_energy_gn(&terms, &mo_occ2, 10.0);
    assert!((e2 - (10.0 + 5.0)).abs() < 1e-12, "got {e2}");
    let (ec, abs_sum) = numeric_hf_energy_with_cancellation_gn(&terms, &mo_occ, 10.0);
    assert_eq!(ec, e);
    assert!((abs_sum - 8.0).abs() < 1e-12, "got {abs_sum}");
    assert!(abs_sum < 100.0);
    let (e2c, abs2) = numeric_hf_energy_with_cancellation_gn(&terms, &mo_occ2, 10.0);
    assert_eq!(e2c, e2);
    assert!((abs2 - 5.0).abs() < 1e-12, "got {abs2}");
}

/// `abs_sum` bounds the non-core part of the energy from above for any terms, which is what makes
/// the ratio a cancellation ratio rather than an arbitrary number.
#[test]
fn hf_energy_gn_cancellation_bounds_the_energy() {
    let mut rng = Rng::new(0xC0FFEE);
    for _ in 0..200 {
        let mut terms: NumericTermsGn<Complex<f64>, 1> = NumericTermsGn::empty(8);
        for _ in 0..40 {
            let bits: Vec<i64> = (0..8i64).filter(|_| rng.next_f64() > 0.0).collect();
            terms.insert_or_add(
                GnString {
                    g_lower: SpinOrbitalBitString::empty(),
                    g_upper: SpinOrbitalBitString::empty(),
                    // N^{bits}
                    n: NString(SpinOrbitalBitString::from_indices(&bits)),
                    g_sign: 1,
                },
                Complex::new(rng.next_f64(), 0.0),
            );
        }
        let mo_occ: Vec<f64> = (0..8)
            .map(|_| if rng.next_f64() > 0.0 { 1.0 } else { 0.0 })
            .collect();
        let (e, abs_sum) = numeric_hf_energy_with_cancellation_gn(&terms, &mo_occ, 0.0);
        assert!(
            e.abs() <= abs_sum + 1e-12,
            "|E| {e} exceeds abs_sum {abs_sum}"
        );
    }
}

/// Check hf energy gn matches c basis reference.
#[test]
fn hf_energy_gn_matches_c_basis_reference() {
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
                        let v = rng.next_f64();
                        let c = Complex::new(v, 0.0);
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
        let gn_terms: NumericTermsGn<Complex<f64>, 1> =
            crate::basis::gn::from_operator::from_integrals_gn(&h_pq_view, &h_pqrs_view, n_so);

        for occ_seed in 0..6u64 {
            let mut orng = Rng::new(seed * 1000 + occ_seed);
            let mo_occ: Vec<f64> = (0..n_so)
                .map(|_| if orng.next_u64() % 2 == 0 { 1.0 } else { 0.0 })
                .collect();
            let core_constant = 1.23456;

            let e_ref =
                crate::basis::gc_energy::symbolic_hf_energy_gc(&c_terms, &mo_occ, core_constant);
            let e_gn = numeric_hf_energy_gn(&gn_terms, &mo_occ, core_constant);

            assert!(
                (e_ref - e_gn).abs() < 1e-12,
                "n_spatial={n_spatial} seed={seed} occ_seed={occ_seed}: \
                 e_ref={e_ref} e_gn={e_gn} delta={}",
                (e_ref - e_gn).abs()
            );
        }
    }
}
