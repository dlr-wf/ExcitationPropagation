use super::oracle::*;
use super::*;
use crate::basis::g::canon_orient_indices;
use crate::basis::g::g_times_g;
use crate::basis::gn::numeric::NumericTermsGn;
use crate::operator::{GOperator, NString};
use num_complex::Complex;
struct Rng(u64);
impl Rng {
    /// Initialize the deterministic random generator with the supplied seed.
    fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E3779B97F4A7C15)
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
    /// Return a deterministic random integer smaller than n.
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % (n as u64)) as usize
    }
}

/// Count index crossings by comparing every pair from the two lists.
fn brute_cross_inv(a: &[usize], b: &[usize]) -> u32 {
    let mut n = 0u32;
    for &x in a {
        for &y in b {
            if x > y {
                n += 1;
            }
        }
    }
    n
}

/// Choose two disjoint random index sets within the spin orbital count.
fn random_disjoint_index_sets<const W: usize>(
    rng: &mut Rng,
    n_so: usize,
) -> (SpinOrbitalBitString<W>, SpinOrbitalBitString<W>) {
    let mut pool: Vec<usize> = (0..n_so).collect();
    for i in (1..pool.len()).rev() {
        let j = rng.below(i + 1);
        pool.swap(i, j);
    }
    let k1 = rng.below(pool.len() / 2 + 1);
    let rest = pool.len() - k1;
    let k2 = if rest == 0 {
        0
    } else {
        rng.below(rest / 2 + 1)
    };
    let a: Vec<i64> = pool[0..k1].iter().map(|&x| x as i64).collect();
    let b: Vec<i64> = pool[k1..k1 + k2].iter().map(|&x| x as i64).collect();
    (
        SpinOrbitalBitString::from_indices(&a),
        SpinOrbitalBitString::from_indices(&b),
    )
}
/// Compare spin-orbital set operations against explicit index lists using seeded inputs.
fn check_spin_orbital_set_operations<const W: usize>(n_so: usize, seed: u64) {
    let mut rng = Rng::new(seed);
    for _ in 0..500 {
        let (a, b): (SpinOrbitalBitString<W>, SpinOrbitalBitString<W>) =
            random_disjoint_index_sets(&mut rng, n_so);
        let a_bits: Vec<usize> = a.iter_bits().collect();
        let b_bits: Vec<usize> = b.iter_bits().collect();

        assert_eq!(a.cross_inv(b), brute_cross_inv(&a_bits, &b_bits));
        assert_eq!(a.count() as usize, a_bits.len());
        assert_eq!(b.count() as usize, b_bits.len());

        let expected_min = a_bits.iter().copied().min().unwrap_or(usize::MAX);
        assert_eq!(a.min(), expected_min);
        let u = a.or(b);
        assert!(a.subset_of(u));
        assert!(b.subset_of(u));
        assert_eq!(a.subset_of(b), a_bits.is_empty() || a == b);
    }
}

/// Check spin-orbital set operations w1.
#[test]
fn spin_orbital_set_operations_w1() {
    check_spin_orbital_set_operations::<1>(60, 1);
}
/// Check spin-orbital set operations w2.
#[test]
fn spin_orbital_set_operations_w2() {
    check_spin_orbital_set_operations::<2>(120, 2);
}
/// Check spin-orbital set operations w3.
#[test]
fn spin_orbital_set_operations_w3() {
    check_spin_orbital_set_operations::<3>(180, 3);
}
/// Check spin-orbital set operations w4.
#[test]
fn spin_orbital_set_operations_w4() {
    check_spin_orbital_set_operations::<4>(250, 4);
}
/// Check subsets cardinality and correctness.
#[test]
fn subsets_cardinality_and_correctness() {
    let mut rng = Rng::new(7);
    for _ in 0..200 {
        let (m, _): (SpinOrbitalBitString<2>, SpinOrbitalBitString<2>) =
            random_disjoint_index_sets(&mut rng, 20);
        let k = m.count() as usize;

        let all: Vec<SpinOrbitalBitString<2>> = m.subsets().collect();
        assert_eq!(all.len(), 1usize << k);
        let mut uniq = all.clone();
        uniq.sort_by_key(|x| x.0);
        uniq.dedup();
        assert_eq!(uniq.len(), all.len(), "subsets must be pairwise distinct");
        for s in &all {
            assert!(s.subset_of(m));
        }
        assert!(all.iter().any(|s| *s == m), "subsets must include self");
        assert!(all.iter().any(|s| s.is_empty()), "subsets must include ∅");

        let proper: Vec<SpinOrbitalBitString<2>> = m.proper_subsets().collect();
        assert_eq!(proper.len(), (1usize << k) - 1);
        for s in &proper {
            assert!(s.subset_of(m));
            assert!(*s != m, "proper_subsets must exclude self");
        }
    }
}
/// Check expand nbar matches reference.
#[test]
fn expand_nbar_matches_oracle() {
    const N_SO: usize = 6;
    let mut rng = Rng::new(11);
    for _ in 0..200 {
        let (u, _): (SpinOrbitalBitString<1>, SpinOrbitalBitString<1>) =
            random_disjoint_index_sets(&mut rng, N_SO);
        let u_idx: Vec<i64> = u.iter_bits().map(|i| i as i64).collect();
        let nbar_direct = n_matrix(&u_idx.iter().map(|&x| x as usize).collect::<Vec<_>>(), N_SO);
        let dim = 1usize << N_SO;
        let mut nbar_true = vec![Complex::new(0.0, 0.0); dim * dim];
        for c in 0..dim {
            if u_idx.iter().all(|&i| !bit(c, i as usize)) {
                nbar_true[c * dim + c] = Complex::new(1.0, 0.0);
            }
        }
        let _ = nbar_direct; // (unused, kept to mirror the reference style)

        let mut acc = vec![Complex::new(0.0, 0.0); dim * dim];
        for (sign, w) in expand_nbar(u) {
            let w_idx: Vec<usize> = w.iter_bits().collect();
            let m = n_matrix(&w_idx, N_SO);
            for k in 0..dim * dim {
                acc[k] += Complex::new(sign, 0.0) * m[k];
            }
        }
        for k in 0..dim * dim {
            assert!((acc[k] - nbar_true[k]).norm() < 1e-12);
        }
    }
}
/// Build the C operator matrix directly from occupied and empty spin orbital constraints.
fn c_true(lambda: i8, p: &[usize], q: &[usize], n_so: usize) -> Mat {
    let dim = 1usize << n_so;
    let lam = lambda as f64;
    let mut m = vec![Complex::new(0.0, 0.0); dim * dim];
    for c in 0..dim {
        let q_occ = q.iter().all(|&i| bit(c, i));
        let p_emp = p.iter().all(|&i| !bit(c, i));
        let q_emp = q.iter().all(|&i| !bit(c, i));
        let p_occ = p.iter().all(|&i| bit(c, i));
        let mut v = 0.0;
        if q_occ && p_emp {
            v += 1.0;
        }
        if q_emp && p_occ {
            v += lam;
        }
        m[c * dim + c] = Complex::new(v, 0.0);
    }
    m
}

/// Check expand c matches reference.
#[test]
fn expand_c_matches_oracle() {
    const N_SO: usize = 7;
    let mut rng = Rng::new(23);
    for _ in 0..300 {
        let (p, q): (SpinOrbitalBitString<1>, SpinOrbitalBitString<1>) =
            random_disjoint_index_sets(&mut rng, N_SO);
        let lambda: i8 = if rng.below(2) == 0 { 1 } else { -1 };
        let p_idx: Vec<usize> = p.iter_bits().collect();
        let q_idx: Vec<usize> = q.iter_bits().collect();

        let dim = 1usize << N_SO;
        let truth = c_true(lambda, &p_idx, &q_idx, N_SO);

        let mut acc = vec![Complex::new(0.0, 0.0); dim * dim];
        for (sign, w) in expand_c(lambda, p, q) {
            let w_idx: Vec<usize> = w.iter_bits().collect();
            let m = n_matrix(&w_idx, N_SO);
            for k in 0..dim * dim {
                acc[k] += Complex::new(sign, 0.0) * m[k];
            }
        }
        for k in 0..dim * dim {
            assert!(
                (acc[k] - truth[k]).norm() < 1e-12,
                "expand_c mismatch: p={p_idx:?} q={q_idx:?} lambda={lambda}"
            );
        }
    }
}

/// The exact 6-term expansion from the spec: `expand_c(-1, {p,q}, {r,s})` == `n_r n_s − n_r n_s n_p
/// − n_r n_s n_q − n_p n_q + n_r n_p n_q + n_s n_p n_q`.
#[test]
fn expand_c_exact_six_terms() {
    let p_set: SpinOrbitalBitString<1> = SpinOrbitalBitString::from_indices(&[0, 1]); // {p, q} = {0, 1}
    let q_set: SpinOrbitalBitString<1> = SpinOrbitalBitString::from_indices(&[2, 3]); // {r, s} = {2, 3}
    let terms = expand_c(-1, p_set, q_set);

    let mk = |idx: &[i64]| -> SpinOrbitalBitString<1> { SpinOrbitalBitString::from_indices(idx) };
    let mut expected: Vec<(f64, SpinOrbitalBitString<1>)> = vec![
        (1.0, mk(&[2, 3])),     // n_r n_s
        (-1.0, mk(&[2, 3, 0])), // -n_r n_s n_p
        (-1.0, mk(&[2, 3, 1])), // -n_r n_s n_q
        (-1.0, mk(&[0, 1])),    // -n_p n_q
        (1.0, mk(&[2, 0, 1])),  // +n_r n_p n_q
        (1.0, mk(&[3, 0, 1])),  // +n_s n_p n_q
    ];

    assert_eq!(terms.len(), 6, "expected exactly 6 terms, got {terms:?}");
    for (sign, w) in &terms {
        let pos = expected
            .iter()
            .position(|(s, m)| (*s - sign).abs() < 1e-12 && m == w)
            .unwrap_or_else(|| panic!("unexpected term ({sign}, {w:?}) in {terms:?}"));
        expected.remove(pos);
    }
    assert!(expected.is_empty(), "missing expected terms: {expected:?}");
}
/// Check gnop sizes.
#[test]
fn gnop_sizes() {
    assert_eq!(std::mem::size_of::<GnString<1>>(), 32);
    assert_eq!(std::mem::size_of::<GnString<2>>(), 56);
    assert_eq!(std::mem::size_of::<GnString<3>>(), 80);
    assert_eq!(std::mem::size_of::<GnString<4>>(), 104);
}
/// Check canon orient indices normalizes.
#[test]
fn canon_orient_indices_normalizes() {
    let sign: i8 = -1;
    let mut lower: SpinOrbitalBitString<1> = SpinOrbitalBitString::empty();
    let mut upper: SpinOrbitalBitString<1> = SpinOrbitalBitString::from_indices(&[3, 5]);
    let flipped = canon_orient_indices(sign, &mut lower, &mut upper);
    assert!(flipped);
    assert_eq!(lower, SpinOrbitalBitString::from_indices(&[3, 5]));
    assert!(upper.is_empty());
    let sign2: i8 = -1;
    let mut lower2: SpinOrbitalBitString<1> = SpinOrbitalBitString::empty();
    let mut upper2: SpinOrbitalBitString<1> = SpinOrbitalBitString::empty();
    let flipped2 = canon_orient_indices(sign2, &mut lower2, &mut upper2);
    assert!(!flipped2);
}

/// Check gn terms insert or add merges.
#[test]
fn gn_terms_insert_or_add_merges() {
    let mut terms: NumericTermsGn<Complex<f64>, 1> = NumericTermsGn::empty(8);
    let op = GnString {
        g_lower: SpinOrbitalBitString::empty(),
        g_upper: SpinOrbitalBitString::empty(),
        // N^{{1, 2}}
        n: NString(SpinOrbitalBitString::from_indices(&[1, 2])),
        g_sign: 1,
    };
    terms.insert_or_add(op, Complex::new(1.0, 0.0));
    terms.insert_or_add(op, Complex::new(2.0, 0.0));
    assert_eq!(terms.n_ops(), 1);
    let (_, c) = terms.iter().next().unwrap();
    assert_eq!(*c, Complex::new(3.0, 0.0));
}

/// Check g times g matches reference.
#[test]
fn g_times_g_matches_oracle() {
    const N_SO: usize = 6;
    let mut rng = Rng::new(99);
    let mut hit = 0;
    for _ in 0..300 {
        let mut pool: Vec<i64> = (0..N_SO as i64).collect();
        for i in (1..pool.len()).rev() {
            let j = rng.below(i + 1);
            pool.swap(i, j);
        }
        let max_k1 = pool.len() / 4;
        let k1 = if max_k1 == 0 {
            0
        } else {
            rng.below(max_k1 + 1)
        };
        let remaining = pool.len() - 2 * k1;
        let max_k2 = remaining / 2;
        let k2 = if max_k2 == 0 {
            0
        } else {
            rng.below(max_k2 + 1)
        };
        let mut off = 0usize;
        let p = SpinOrbitalBitString::<1>::from_indices(&pool[off..off + k1]);
        off += k1;
        let q = SpinOrbitalBitString::<1>::from_indices(&pool[off..off + k1]);
        off += k1;
        let x = SpinOrbitalBitString::<1>::from_indices(&pool[off..off + k2]);
        off += k2;
        let y = SpinOrbitalBitString::<1>::from_indices(&pool[off..off + k2]);

        if p.is_empty() && q.is_empty() {
            continue;
        }
        if x.is_empty() && y.is_empty() {
            continue;
        }
        hit += 1;
        let alpha: i8 = if rng.below(2) == 0 { 1 } else { -1 };
        let beta: i8 = if rng.below(2) == 0 { 1 } else { -1 };

        let dim = 1usize << N_SO;
        let op1 = GnString {
            g_lower: p,
            g_upper: q,
            // N^{∅} = I
            n: NString(SpinOrbitalBitString::empty()),
            g_sign: alpha,
        };
        let op2 = GnString {
            g_lower: x,
            g_upper: y,
            // N^{∅} = I
            n: NString(SpinOrbitalBitString::empty()),
            g_sign: beta,
        };
        let m1 = gn_matrix(&op1, N_SO);
        let m2 = gn_matrix(&op2, N_SO);
        let truth = matmul(&m1, &m2, dim);

        let mut acc = vec![Complex::new(0.0, 0.0); dim * dim];
        for (
            sign,
            // G(gamma)_{lo}^{hi}
            GOperator {
                sign: gamma,
                lower: lo,
                upper: hi,
            },
        ) in g_times_g(
            // G(alpha)_{p}^{q}
            GOperator {
                sign: alpha,
                lower: p,
                upper: q,
            },
            // G(beta)_{x}^{y}
            GOperator {
                sign: beta,
                lower: x,
                upper: y,
            },
        ) {
            let op = GnString {
                g_lower: lo,
                g_upper: hi,
                // N^{∅} = I
                n: NString(SpinOrbitalBitString::empty()),
                g_sign: gamma,
            };
            let m = gn_matrix(&op, N_SO);
            for k in 0..dim * dim {
                acc[k] += Complex::new(sign, 0.0) * m[k];
            }
        }
        for k in 0..dim * dim {
            assert!(
                (acc[k] - truth[k]).norm() < 1e-9,
                "mismatch: p={:?} q={:?} x={:?} y={:?} alpha={alpha} beta={beta} k={k} acc={:?} truth={:?}",
                p.iter_bits().collect::<Vec<_>>(),
                q.iter_bits().collect::<Vec<_>>(),
                x.iter_bits().collect::<Vec<_>>(),
                y.iter_bits().collect::<Vec<_>>(),
                acc[k],
                truth[k],
            );
        }
    }
    assert!(
        hit >= 50,
        "g_times_g_matches_oracle only exercised {hit} cases"
    );
}
