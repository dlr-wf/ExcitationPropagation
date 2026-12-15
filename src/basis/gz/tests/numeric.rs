use super::*;
use crate::basis::gn::string::oracle::{Mat, dagger, ident, matmul};
use crate::basis::gz::string::GzString;
use crate::basis::gz::string::oracle::gz_matrix;
use crate::ci::space::CiSpace;
use crate::operator::{GOperator, ZString};
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::truncation::CoefficientTruncationMode;
struct Rng(u64);
impl Rng {
    /// Initialize the deterministic random generator with the supplied seed.
    fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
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
    /// Return a deterministic random boolean.
    fn coin(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }
    /// Return a deterministic random value between zero and one.
    fn frac(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Shuffle the index slice in place using the supplied random state.
fn shuffle(v: &mut [i64], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        let j = rng.below(i + 1);
        v.swap(i, j);
    }
}

/// Copy the next k indices from the pool and advance the cursor.
fn take_n(pool: &[i64], cur: &mut usize, k: usize) -> Vec<i64> {
    let k = k.min(pool.len() - *cur);
    let v = pool[*cur..*cur + k].to_vec();
    *cur += k;
    v
}

/// Choose k distinct entries from the input using the supplied random state.
fn pick_subset(rng: &mut Rng, v: &[i64], k: usize) -> Vec<i64> {
    let mut c = v.to_vec();
    shuffle(&mut c, rng);
    c.truncate(k.min(c.len()));
    c
}

/// Return the largest entrywise difference between the matrices.
fn max_abs_diff(a: &Mat, b: &Mat) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

/// Check expm g.
fn expm_g(g: &Mat, dim: usize, theta: f64) -> Mat {
    let g2 = matmul(g, g, dim);
    let c = Complex::new(theta.cos() - 1.0, 0.0);
    let s = Complex::new(0.0, theta.sin());
    let mut u = ident(dim);
    for k in 0..dim * dim {
        u[k] += c * g2[k] + s * g[k];
    }
    u
}

/// `e^{iθG} M(H) e^{-iθG}` vs `M(H) + Σ trig_k(θ)·coeff_k·M(op_k)`. Returns the max elementwise
/// deviation and the propagation branch count.
fn oracle_diff(
    term: &GzString<1>,
    exc_a: SpinOrbitalBitString<1>,
    exc_b: SpinOrbitalBitString<1>,
    generator_sign: i8,
    theta: f64,
    n_so: usize,
) -> (f64, usize) {
    let dim = 1usize << n_so;
    let mut outputs: Vec<(TrigKind, Complex<f64>, GzString<1>)> = Vec::new();
    propagate_operator_string_gz(
        term,
        // G(generator_sign)_{exc_a}^{exc_b}
        GOperator {
            sign: generator_sign,
            lower: exc_a,
            upper: exc_b,
        },
        crate::trig::EvolutionMode::Unitary,
        &mut |k, c, op| outputs.push((k, c, op)),
    );

    let h_mat = gz_matrix(term, n_so);
    let exc_op = GzString::<1> {
        g_lower: exc_a,
        g_upper: exc_b,
        // Z_{∅} = I
        z: ZString(SpinOrbitalBitString::empty()),
        g_sign: generator_sign,
    };
    let g_mat = gz_matrix(&exc_op, n_so);
    let u = expm_g(&g_mat, dim, theta);
    let ud = dagger(&u, dim);
    let lhs = matmul(&matmul(&u, &h_mat, dim), &ud, dim);

    let mut rhs = h_mat;
    for (k, c, op) in &outputs {
        let trig_val = match k {
            TrigKind::C1 => theta.cos() - 1.0,
            TrigKind::C2 => (2.0 * theta).cos() - 1.0,
            TrigKind::S1 => theta.sin(),
            TrigKind::S2 => (2.0 * theta).sin(),
        };
        let m = gz_matrix(op, n_so);
        for idx in 0..dim * dim {
            rhs[idx] += Complex::new(trig_val, 0.0) * (*c) * m[idx];
        }
    }
    (max_abs_diff(&lhs, &rhs), outputs.len())
}
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CaseTag {
    InvalidG,
    NoOp,
    Case1,
    Case2,
    Case3,
}

/// Classify overlaps of this operator with the excitation and compute the sign.
fn classify(
    term: &GzString<1>,
    a: SpinOrbitalBitString<1>,
    b: SpinOrbitalBitString<1>,
) -> (CaseTag, i32) {
    let (bp, bq) = (term.g_lower, term.g_upper);
    let has_g = term.has_g();
    let (mut p, mut q) = (bp, bq);
    let mut g_overlaps = false;
    if has_g {
        let lo_x_lo = bp.overlaps(a);
        let lo_x_hi = bp.overlaps(b);
        let hi_x_lo = bq.overlaps(a);
        let hi_x_hi = bq.overlaps(b);
        if (lo_x_lo && lo_x_hi)
            || (lo_x_lo && hi_x_lo)
            || (hi_x_lo && hi_x_hi)
            || (lo_x_hi && hi_x_hi)
        {
            return (CaseTag::InvalidG, 1);
        }
        g_overlaps = lo_x_lo || lo_x_hi || hi_x_lo || hi_x_hi;
        if lo_x_lo || hi_x_hi {
            core::mem::swap(&mut p, &mut q);
        }
    }
    let z_hit = term.z.0.and(a).count() + term.z.0.and(b).count();
    let beta = if z_hit % 2 == 0 { 1 } else { -1 };
    if !g_overlaps && z_hit == 0 {
        return (CaseTag::NoOp, beta);
    }
    let (p_idc, q_idc) = if g_overlaps {
        (p, q)
    } else {
        (SpinOrbitalBitString::empty(), SpinOrbitalBitString::empty())
    };
    if a.subset_of(q_idc) && b.subset_of(p_idc) {
        (CaseTag::Case1, beta)
    } else if !g_overlaps {
        (CaseTag::Case2, beta)
    } else {
        (CaseTag::Case3, beta)
    }
}

/// Check gen case.
fn gen_case(
    rng: &mut Rng,
    n_so: usize,
) -> (
    GzString<1>,
    SpinOrbitalBitString<1>,
    SpinOrbitalBitString<1>,
    i8,
    f64,
) {
    let mut pool: Vec<i64> = (0..n_so as i64).collect();
    shuffle(&mut pool, rng);
    let mut cur = 0usize;

    let g_len = rng.below(3).min(pool.len() / 4);
    let g_lower_v = take_n(&pool, &mut cur, g_len);
    let g_upper_v = take_n(&pool, &mut cur, g_len);
    let z_len = rng.below(4).min(pool.len() - cur);
    let z_v = take_n(&pool, &mut cur, z_len);
    let leftover: Vec<i64> = pool[cur..].to_vec();

    let g_sign: i8 = if g_lower_v.is_empty() || rng.coin() {
        1
    } else {
        -1
    };
    let term = GzString::<1> {
        g_lower: SpinOrbitalBitString::from_indices(&g_lower_v),
        g_upper: SpinOrbitalBitString::from_indices(&g_upper_v),
        // Z_{z_v}
        z: ZString(SpinOrbitalBitString::from_indices(&z_v)),
        g_sign,
    };

    let scenario = rng.below(8);
    let (a_v, b_v): (Vec<i64>, Vec<i64>) = match scenario {
        0 if !g_lower_v.is_empty() => {
            let k = 1 + rng.below(g_lower_v.len());
            (
                pick_subset(rng, &g_upper_v, k),
                pick_subset(rng, &g_lower_v, k),
            )
        }
        1 if !z_v.is_empty() && !leftover.is_empty() => {
            if rng.coin() {
                (vec![z_v[0]], vec![leftover[0]])
            } else {
                (vec![leftover[0]], vec![z_v[0]])
            }
        }
        2 if z_v.len() >= 2 => (vec![z_v[0]], vec![z_v[1]]),
        3 if z_v.len() >= 2 && leftover.len() >= 2 => {
            (vec![z_v[0], z_v[1]], vec![leftover[0], leftover[1]])
        }
        4 if !g_upper_v.is_empty() && !z_v.is_empty() && !leftover.is_empty() => (
            vec![g_upper_v[0], z_v[0]],
            vec![leftover[0], leftover[1.min(leftover.len() - 1)]],
        ),
        5 if !g_upper_v.is_empty() && leftover.len() >= 3 => (
            vec![g_upper_v[0], leftover[0]],
            vec![leftover[1], leftover[2]],
        ),
        6 if g_lower_v.len() >= 2 => (vec![g_lower_v[0]], vec![g_lower_v[1]]),
        6 if g_len == 1 && leftover.len() >= 2 => (
            vec![g_lower_v[0], g_upper_v[0]],
            vec![leftover[0], leftover[1]],
        ),
        _ => {
            let k = rng.below(3).min(leftover.len() / 2);
            (leftover[0..k].to_vec(), leftover[k..2 * k].to_vec())
        }
    };
    let mut a_s: Vec<i64> = Vec::new();
    for x in a_v {
        if !a_s.contains(&x) {
            a_s.push(x);
        }
    }
    let mut b_s: Vec<i64> = Vec::new();
    for x in b_v {
        if !b_s.contains(&x) && !a_s.contains(&x) {
            b_s.push(x);
        }
    }
    let k = a_s.len().min(b_s.len());
    let (a_v, b_v) = (a_s[..k].to_vec(), b_s[..k].to_vec());

    let generator_sign: i8 = if rng.coin() { 1 } else { -1 };
    let theta = 0.15 + 0.45 * rng.frac();
    (
        term,
        SpinOrbitalBitString::from_indices(&a_v),
        SpinOrbitalBitString::from_indices(&b_v),
        generator_sign,
        theta,
    )
}

/// Check gz dense matrix reference.
#[test]
fn gz_dense_matrix_oracle() {
    const N_CASES: usize = 5000;
    let mut rng = Rng::new(0x5A5A_4321_6789_DCBA);

    let (mut n_case1, mut n_case2, mut n_case3) = (0usize, 0usize, 0usize);
    let (mut n_invalid_g, mut n_noop) = (0usize, 0usize);
    let (mut n_beta_pos, mut n_beta_neg) = (0usize, 0usize);
    let (mut n_c2_beta_pos, mut n_c2_beta_neg) = (0usize, 0usize);
    let (mut n_c3_zovl, mut n_c3_nozovl) = (0usize, 0usize);
    let (mut n_sigma_pos, mut n_sigma_neg) = (0usize, 0usize);
    let (mut n_alpha_pos, mut n_alpha_neg) = (0usize, 0usize);
    let (mut n_exc_single, mut n_exc_double) = (0usize, 0usize);
    let (mut n_pure_z, mut n_pure_g, mut n_both) = (0usize, 0usize, 0usize);
    let mut n_empty_branch = 0usize;
    let mut worst = 0.0f64;

    for trial in 0..N_CASES {
        let n_so = if trial % 5 == 0 { 7 } else { 6 };
        let (term, exc_a, exc_b, generator_sign, theta) = gen_case(&mut rng, n_so);
        let (tag, beta) = classify(&term, exc_a, exc_b);

        match tag {
            CaseTag::InvalidG => n_invalid_g += 1,
            CaseTag::NoOp => n_noop += 1,
            CaseTag::Case1 => n_case1 += 1,
            CaseTag::Case2 => {
                n_case2 += 1;
                if beta == 1 {
                    n_c2_beta_pos += 1;
                } else {
                    n_c2_beta_neg += 1;
                }
            }
            CaseTag::Case3 => {
                n_case3 += 1;
                if term.z.0.overlaps(exc_a) || term.z.0.overlaps(exc_b) {
                    n_c3_zovl += 1;
                } else {
                    n_c3_nozovl += 1;
                }
            }
        }
        if beta == 1 {
            n_beta_pos += 1;
        } else {
            n_beta_neg += 1;
        }
        if generator_sign == 1 {
            n_sigma_pos += 1;
        } else {
            n_sigma_neg += 1;
        }
        if term.has_g() {
            if term.g_sign == 1 {
                n_alpha_pos += 1;
            } else {
                n_alpha_neg += 1;
            }
        }
        match exc_a.count() {
            1 => n_exc_single += 1,
            2 => n_exc_double += 1,
            _ => {}
        }
        match (term.has_g(), term.z.0.is_empty()) {
            (false, false) => n_pure_z += 1,
            (true, true) => n_pure_g += 1,
            (true, false) => n_both += 1,
            _ => {}
        }

        let (diff, n_out) = oracle_diff(&term, exc_a, exc_b, generator_sign, theta, n_so);
        if n_out == 0 {
            n_empty_branch += 1;
        }
        worst = worst.max(diff);
        assert!(
            diff < 1e-9,
            "ORACLE MISMATCH diff={diff}\n  term={term:?}\n  a={exc_a:?} b={exc_b:?} \
             sigma={generator_sign} theta={theta} tag={tag:?} beta={beta} n_out={n_out}"
        );
    }
    for (name, n) in [
        ("case1", n_case1),
        ("case2", n_case2),
        ("case3", n_case3),
        ("invalid_g", n_invalid_g),
        ("noop", n_noop),
        ("beta=+1", n_beta_pos),
        ("beta=-1", n_beta_neg),
        ("case2 beta=+1 (no propagation branch)", n_c2_beta_pos),
        ("case2 beta=-1", n_c2_beta_neg),
        ("case3 with Z overlap", n_c3_zovl),
        ("case3 without Z overlap", n_c3_nozovl),
        ("sigma=+1", n_sigma_pos),
        ("sigma=-1", n_sigma_neg),
        ("alpha=+1", n_alpha_pos),
        ("alpha=-1", n_alpha_neg),
        ("single excitation", n_exc_single),
        ("double excitation", n_exc_double),
        ("pure Z", n_pure_z),
        ("pure G", n_pure_g),
        ("G and Z", n_both),
        ("empty propagation branch", n_empty_branch),
    ] {
        assert!(n > 0, "coverage gap: bucket '{name}' was never exercised");
    }
    eprintln!(
        "gz oracle: {N_CASES} cases, worst diff {worst:.2e}; case1/2/3={n_case1}/{n_case2}/{n_case3} \
         invalidG={n_invalid_g} noop={n_noop} beta+/-={n_beta_pos}/{n_beta_neg} \
         c2beta+/-={n_c2_beta_pos}/{n_c2_beta_neg} c3 z-ovl/no={n_c3_zovl}/{n_c3_nozovl} \
         pureZ/pureG/both={n_pure_z}/{n_pure_g}/{n_both} empty={n_empty_branch}"
    );
}

/// Check a Z string of even length commutes and produces no propagation branch.
#[test]
fn even_z_length_commutes_and_produces_no_branch() {
    let n_so = 6;
    let mut checked_even = 0usize;
    let mut checked_odd = 0usize;
    for (a_v, b_v) in [
        (vec![0i64], vec![1i64]),
        (vec![0, 1], vec![2, 3]),
        (vec![0], vec![2]),
        (vec![1, 2], vec![3, 4]),
    ] {
        let a = SpinOrbitalBitString::<1>::from_indices(&a_v);
        let b = SpinOrbitalBitString::<1>::from_indices(&b_v);
        for zm in 0u32..(1 << n_so) {
            let z_v: Vec<i64> = (0..n_so as i64).filter(|i| (zm >> i) & 1 == 1).collect();
            let z = SpinOrbitalBitString::<1>::from_indices(&z_v);
            let parity = (z.and(a).count() + z.and(b).count()) % 2;
            let term = GzString::<1> {
                g_lower: SpinOrbitalBitString::empty(),
                g_upper: SpinOrbitalBitString::empty(),
                // Z_{z}
                z: ZString(z),
                g_sign: 1,
            };
            for generator_sign in [1i8, -1i8] {
                let mut n_out = 0usize;
                propagate_operator_string_gz(
                    &term,
                    // G(generator_sign)_{a}^{b}
                    GOperator {
                        sign: generator_sign,
                        lower: a,
                        upper: b,
                    },
                    crate::trig::EvolutionMode::Unitary,
                    &mut |_, _, _| n_out += 1,
                );
                if parity == 0 {
                    assert_eq!(
                        n_out, 0,
                        "Z string of even length must commute: z={z_v:?} a={a_v:?} b={b_v:?}"
                    );
                    checked_even += 1;
                } else {
                    assert!(
                        n_out > 0,
                        "odd parity must produce a propagation branch: z={z_v:?} a={a_v:?} b={b_v:?}"
                    );
                    checked_odd += 1;
                    let (diff, _) = oracle_diff(&term, a, b, generator_sign, 0.371, n_so);
                    assert!(diff < 1e-9, "Z string of odd length mismatch diff={diff}");
                }
            }
        }
    }
    assert!(
        checked_even > 100 && checked_odd > 100,
        "{checked_even}/{checked_odd}"
    );
}

/// Case 1's Z operator is left unchanged: `a ⊆ q` and `b ⊆ p` give `a ∪ b ⊆ p ∪ q`, and the `GzString`
/// invariant `(p∪q) ∩ z = ∅` then forces `z ∩ (a∪b) = ∅`. Checked exhaustively over every `z` for a
/// case-1 configuration.
#[test]
fn case1_z_is_always_a_pure_spectator() {
    let n_so = 6;
    let g_lower = SpinOrbitalBitString::<1>::from_indices(&[2, 3]);
    let g_upper = SpinOrbitalBitString::<1>::from_indices(&[0, 1]);
    let a = SpinOrbitalBitString::<1>::from_indices(&[0, 1]);
    let b = SpinOrbitalBitString::<1>::from_indices(&[2, 3]);
    assert!(a.subset_of(g_upper) && b.subset_of(g_lower));
    for zm in 0u32..(1 << n_so) {
        let z_v: Vec<i64> = (0..n_so as i64).filter(|i| (zm >> i) & 1 == 1).collect();
        let z = SpinOrbitalBitString::<1>::from_indices(&z_v);
        if z.overlaps(g_lower) || z.overlaps(g_upper) {
            continue; // violates the GzString invariant
        }
        assert!(!z.overlaps(a) && !z.overlaps(b));
        for g_sign in [1i8, -1i8] {
            for generator_sign in [1i8, -1i8] {
                let term = GzString::<1> {
                    g_lower,
                    g_upper,
                    // Z_{z}
                    z: ZString(z),
                    g_sign,
                };
                let (diff, _) = oracle_diff(&term, a, b, generator_sign, 0.283, n_so);
                assert!(diff < 1e-9, "case-1 mismatch diff={diff} z={z_v:?}");
            }
        }
    }
}

/// A term that overlaps the excitation nowhere commutes with it, so no propagation branch is produced, and the
/// reference confirms the commutator really is zero.
#[test]
fn no_overlap_produces_no_branch() {
    let n_so = 6;
    let term = GzString::<1> {
        g_lower: SpinOrbitalBitString::from_indices(&[0]),
        g_upper: SpinOrbitalBitString::from_indices(&[1]),
        // Z_{{2}}
        z: ZString(SpinOrbitalBitString::from_indices(&[2])),
        g_sign: 1,
    };
    let a = SpinOrbitalBitString::<1>::from_indices(&[3]);
    let b = SpinOrbitalBitString::<1>::from_indices(&[4]);
    for generator_sign in [1i8, -1i8] {
        let mut n_out = 0usize;
        propagate_operator_string_gz(
            &term,
            // G(generator_sign)_{a}^{b}
            GOperator {
                sign: generator_sign,
                lower: a,
                upper: b,
            },
            crate::trig::EvolutionMode::Unitary,
            &mut |_, _, _| n_out += 1,
        );
        assert_eq!(n_out, 0);
        let (diff, _) = oracle_diff(&term, a, b, generator_sign, 0.4, n_so);
        assert!(diff < 1e-9, "diff={diff}");
    }
}

/// Truncation modes: a weight threshold above every input weight must be a bit-exact no-op, and `MajoranaWeight` must agree
/// with `|g| + 2|r|`.
#[test]
fn truncation_modes_behave() {
    let op = GzString::<1> {
        g_lower: SpinOrbitalBitString::from_indices(&[0]),
        g_upper: SpinOrbitalBitString::from_indices(&[1]),
        // Z_{{2, 3}}
        z: ZString(SpinOrbitalBitString::from_indices(&[2, 3])),
        g_sign: 1,
    };
    assert!(!TruncationModeGz::NoTruncation.is_term_truncated(&op));
    assert!(!TruncationModeGz::GWeight(2).is_term_truncated(&op));
    assert!(TruncationModeGz::GWeight(1).is_term_truncated(&op));
    assert!(!TruncationModeGz::ZWeight(2).is_term_truncated(&op));
    assert!(TruncationModeGz::ZWeight(1).is_term_truncated(&op));
    assert!(!TruncationModeGz::MajoranaWeight(6).is_term_truncated(&op));
    assert!(TruncationModeGz::MajoranaWeight(5).is_term_truncated(&op));
    assert!(!TruncationModeGz::GWeightZWeight(2, 2).is_term_truncated(&op));
    assert!(TruncationModeGz::GWeightZWeight(2, 1).is_term_truncated(&op));
    assert!(TruncationModeGz::GWeightZWeight(1, 2).is_term_truncated(&op));
}

/// Check the Majorana weight threshold against the encoded bit count.
#[test]
fn majorana_weight_paired_matches_encoded_bit_count() {
    const NMODES: usize = 5;
    /// Encode each G index as one bit and each parity index as two bits.
    fn majorana_word(op: &GzString<1>) -> u64 {
        let mut w = 0u64;
        for i in op.g_lower.iter_bits().chain(op.g_upper.iter_bits()) {
            w |= 1u64 << (2 * i);
        }
        for i in op.z.0.iter_bits() {
            w |= 0b11u64 << (2 * i);
        }
        w
    }
    /// Count singly occupied bit pairs and all set bits in the encoded operator.
    fn cutoff_sums(w: u64) -> (u32, u32) {
        let mut even_position_bits = 0u64;
        for i in 0..NMODES {
            even_position_bits |= 1u64 << (2 * i);
        }
        let first_pair = w & even_position_bits;
        let second_pair = (w >> 1) & even_position_bits;
        ((first_pair ^ second_pair).count_ones(), w.count_ones())
    }

    let mut n_checked = 0usize;
    let mut n_exempt = 0usize;
    for code in 0..4usize.pow(NMODES as u32) {
        let (mut gl, mut gu, mut z) = (Vec::new(), Vec::new(), Vec::new());
        let mut c = code;
        for i in 0..NMODES as i64 {
            match c % 4 {
                1 => gl.push(i),
                2 => gu.push(i),
                3 => z.push(i),
                _ => {}
            }
            c /= 4;
        }
        let op = GzString::<1> {
            g_lower: SpinOrbitalBitString::from_indices(&gl),
            g_upper: SpinOrbitalBitString::from_indices(&gu),
            // Z_{z}
            z: ZString(SpinOrbitalBitString::from_indices(&z)),
            g_sign: 1,
        };
        op.debug_check();

        let (xor_sum, popcount_sum) = cutoff_sums(majorana_word(&op));
        assert_eq!(xor_sum, op.g_weight(), "xor_sum != g_weight for {op:?}");
        assert_eq!(
            popcount_sum,
            op.majorana_weight(),
            "popcount_sum != majorana_weight for {op:?}"
        );
        assert_eq!(
            xor_sum == 0,
            !op.has_g(),
            "fully-paired != G-less for {op:?}"
        );

        for cutoff in 0..=12u32 {
            let encoded_keeps = xor_sum == 0 || popcount_sum <= cutoff;
            let we_keep = !TruncationModeGz::MajoranaWeightPaired(cutoff).is_term_truncated(&op);
            assert_eq!(encoded_keeps, we_keep, "{op:?} at cutoff {cutoff}");
            let plain_keeps = !TruncationModeGz::MajoranaWeight(cutoff).is_term_truncated(&op);
            assert_eq!(
                plain_keeps,
                popcount_sum <= cutoff,
                "{op:?} at cutoff {cutoff}"
            );
            if encoded_keeps != plain_keeps {
                n_exempt += 1;
            }
        }
        n_checked += 1;
    }
    assert_eq!(n_checked, 4usize.pow(NMODES as u32));
    assert!(
        n_exempt > 0,
        "the G-less exception never differed from plain weight truncation, so the test proves nothing"
    );
}

/// Check the strict coefficient threshold boundaries on squared magnitudes and the identity exemption.
/// `Flat` uses `tol`, `GWeightScaled` uses `tol * 2^(g_weight - 1)` or `tol` without a G operator,
/// and `TotalWeightScaled` uses `tol * 2^(g_weight - 1 + z_weight)`.
#[test]
fn coeff_truncation_has_strict_boundaries_and_identity_exemption() {
    let mk = |gl: &[i64], gu: &[i64], z: &[i64]| GzString::<1> {
        g_lower: SpinOrbitalBitString::from_indices(gl),
        g_upper: SpinOrbitalBitString::from_indices(gu),
        // Z_{z}
        z: ZString(SpinOrbitalBitString::from_indices(z)),
        g_sign: 1,
    };
    let identity = mk(&[], &[], &[]);
    let pure_z = mk(&[], &[], &[0]);
    let g2 = mk(&[0], &[1], &[]);
    let g4 = mk(&[0, 1], &[2, 3], &[]);
    let g2z1 = mk(&[0], &[1], &[2]);
    let keeps = |mode: CoefficientTruncationMode, op: &GzString<1>, n2: f64| {
        !mode.is_branch_truncated(op, n2)
    };
    let flat = CoefficientTruncationMode::Flat;
    let g_scaled = CoefficientTruncationMode::GWeightScaled;
    let t_scaled = CoefficientTruncationMode::TotalWeightScaled;

    for mode in [flat(0.5), g_scaled(0.5), t_scaled(0.5)] {
        assert!(keeps(mode, &identity, 0.0), "{mode:?}");
        assert!(keeps(mode, &g2, f64::NAN), "{mode:?}");
        assert!(keeps(mode, &g2, f64::INFINITY), "{mode:?}");
    }
    for mode in [flat(0.0), g_scaled(0.0), t_scaled(0.0)] {
        assert!(!keeps(mode, &pure_z, 0.0), "{mode:?}");
        assert!(keeps(mode, &pure_z, 1e-300), "{mode:?}");
    }

    assert!(!keeps(g_scaled(0.5), &pure_z, 0.25));
    assert!(keeps(
        g_scaled(0.5),
        &pure_z,
        0.300_001 * 0.300_001 + 0.4 * 0.4
    ));
    assert!(!keeps(g_scaled(0.25), &g2, 0.5 * 0.5));
    assert!(keeps(g_scaled(0.25), &g2, 0.500_001 * 0.500_001));
    assert!(!keeps(g_scaled(0.125), &g4, 1.0));
    assert!(keeps(g_scaled(0.125), &g4, 1.000_001 * 1.000_001));

    // Flat ignores both weights.
    assert!(!keeps(flat(0.25), &g4, 0.25 * 0.25));
    assert!(keeps(flat(0.25), &g4, 0.250_001 * 0.250_001));

    // Z weight scales only TotalWeightScaled: 0.25 * 2^(2 - 1) = 0.5 and 0.25 * 2^(2 - 1 + 1) = 1.0.
    assert!(!keeps(g_scaled(0.25), &g2z1, 0.5 * 0.5));
    assert!(keeps(g_scaled(0.25), &g2z1, 0.500_001 * 0.500_001));
    assert!(!keeps(t_scaled(0.25), &g2z1, 1.0));
    assert!(keeps(t_scaled(0.25), &g2z1, 1.000_001 * 1.000_001));
    // Without a G operator TotalWeightScaled uses the same formula: 0.5 * 2^(0 - 1 + 1) = 0.5.
    assert!(!keeps(t_scaled(0.5), &pure_z, 0.25));
    assert!(keeps(t_scaled(0.5), &pure_z, 0.500_001 * 0.500_001));

    let all_g: Vec<i64> = (0..256).collect();
    let extreme = GzString::<4> {
        g_lower: SpinOrbitalBitString::from_indices(&all_g),
        g_upper: SpinOrbitalBitString::empty(),
        // Z_{∅} = I
        z: ZString(SpinOrbitalBitString::empty()),
        g_sign: 1,
    };
    assert!(!g_scaled(1e-300).is_branch_truncated(&extreme, f64::MAX));
}

/// Coefficient truncation applies only to propagation branches.
/// Terms that commute with the excitation produce no branch and keep their coefficient, even below the threshold.
/// The identity is kept at zero coefficient.
#[test]
fn coeff_truncation_keeps_commuting_terms_and_identity() {
    let identity = GzString::<1> {
        g_lower: SpinOrbitalBitString::empty(),
        g_upper: SpinOrbitalBitString::empty(),
        // Z_{∅} = I
        z: ZString(SpinOrbitalBitString::empty()),
        g_sign: 1,
    };
    let z = GzString::<1> {
        g_lower: SpinOrbitalBitString::empty(),
        g_upper: SpinOrbitalBitString::empty(),
        // Z_{{2}}
        z: ZString(SpinOrbitalBitString::from_indices(&[2])),
        g_sign: 1,
    };
    for coeff_truncation in [
        CoefficientTruncationMode::Flat(0.5),
        CoefficientTruncationMode::GWeightScaled(0.5),
        CoefficientTruncationMode::TotalWeightScaled(0.5),
    ] {
        let mut terms = NumericTermsGz::<f64, 1>::empty(4);
        terms.insert_or_add(identity, 0.0);
        terms.insert_or_add(z, 0.25);
        let terms = propagate_terms_through_exc(
            terms,
            (crate::operator::Operator::new(true, -1, (&[0]).to_vec(), (&[1]).to_vec()))
                .to_g_operator(),
            0.0,
            coeff_truncation,
            None,
            None,
            None,
            DoomMode::Off,
            TruncationModeGz::MajoranaWeightPaired(4),
            crate::trig::EvolutionMode::Unitary,
        );
        assert_eq!(terms.n_ops(), 2);
        assert!(
            terms.iter().any(|(op, _)| *op == identity),
            "{coeff_truncation:?}: identity must survive even at zero coefficient"
        );
        assert!(
            terms.iter().any(|(op, c)| *op == z && *c == 0.25),
            "{coeff_truncation:?}: a commuting term below the threshold must keep its coefficient"
        );
    }
}

/// Return the source term, the target term and the per-unit propagation prefactor shared by the
/// propagation-level coefficient truncation tests.
fn single_branch_fixture(pv: f64) -> (GzString<1>, GzString<1>, f64) {
    let src_op = GzString::<1> {
        g_lower: SpinOrbitalBitString::empty(),
        g_upper: SpinOrbitalBitString::empty(),
        // Z_{{1}}
        z: ZString(SpinOrbitalBitString::from_indices(&[1])),
        g_sign: 1,
    };
    let out_op = GzString::<1> {
        g_lower: SpinOrbitalBitString::from_indices(&[0]),
        g_upper: SpinOrbitalBitString::from_indices(&[1]),
        // Z_{∅} = I
        z: ZString(SpinOrbitalBitString::empty()),
        g_sign: -1,
    };
    let mut k = None;
    propagate_operator_string_gz(
        &src_op,
        // G(1)_{{0}}^{{1}}
        GOperator {
            sign: 1,
            lower: SpinOrbitalBitString::from_indices(&[0]),
            upper: SpinOrbitalBitString::from_indices(&[1]),
        },
        crate::trig::EvolutionMode::Unitary,
        &mut |kind, coeff, op| {
            if op == out_op {
                k = Some(k.unwrap_or(0.0) + coeff.re * trig_value(kind, pv));
            }
        },
    );
    let k =
        k.expect("expected src_op to produce a propagation branch into out_op for this fixture");
    assert!(
        k.abs() > 1e-6,
        "k too small to build a clean boundary test: {k}"
    );
    (src_op, out_op, k)
}

/// Check the coefficient threshold boundary of every coefficient truncation mode through `propagate_terms_through_exc`.
/// The target term has G weight 2 and Z weight 0, so `Flat` uses `tol` and both scaled modes use `2 * tol`.
/// The test runs with and without weight truncation to show that coefficient truncation is independent of it.
#[test]
fn coeff_threshold_boundary_survives_above_drops_below() {
    let pv = 0.9f64;
    let (src_op, out_op, k) = single_branch_fixture(pv);
    let tol = 0.01f64;
    for (coeff_truncation, threshold) in [
        (CoefficientTruncationMode::Flat(tol), tol),
        (CoefficientTruncationMode::GWeightScaled(tol), 2.0 * tol),
        (CoefficientTruncationMode::TotalWeightScaled(tol), 2.0 * tol),
    ] {
        for trunc in [
            TruncationModeGz::NoTruncation,
            TruncationModeGz::MajoranaWeightPaired(100),
        ] {
            let run = |margin: f64| -> bool {
                let mut terms = NumericTermsGz::<f64, 1>::empty(2);
                terms.insert_or_add(src_op, (threshold * margin) / k);
                let terms = propagate_terms_through_exc(
                    terms,
                    (crate::operator::Operator::new(true, 1, (&[0]).to_vec(), (&[1]).to_vec()))
                        .to_g_operator(),
                    pv,
                    coeff_truncation,
                    None,
                    None,
                    None,
                    DoomMode::Off,
                    trunc,
                    crate::trig::EvolutionMode::Unitary,
                );
                terms.iter().any(|(op, c)| *op == out_op && *c != 0.0)
            };
            assert!(
                run(1.0001),
                "{coeff_truncation:?} with {trunc:?}: just above threshold must survive"
            );
            assert!(
                !run(0.9999),
                "{coeff_truncation:?} with {trunc:?}: just below threshold must be dropped"
            );
        }
    }
}

/// `TotalWeight` scores `g_weight + z_weight`.
#[test]
fn total_weight_scores_g_and_z_weight() {
    for (gl, gu, z) in [
        (vec![], vec![], vec![0i64, 1, 2]),
        (vec![0i64], vec![1i64], vec![2, 3]),
        (vec![0i64, 4], vec![1i64, 5], vec![2, 3]),
        (vec![], vec![], vec![]),
    ] {
        let op = GzString::<1> {
            g_lower: SpinOrbitalBitString::from_indices(&gl),
            g_upper: SpinOrbitalBitString::from_indices(&gu),
            // Z_{z}
            z: ZString(SpinOrbitalBitString::from_indices(&z)),
            g_sign: 1,
        };
        op.debug_check();
        for threshold in 0..=10u32 {
            assert_eq!(
                TruncationModeGz::TotalWeight(threshold).is_term_truncated(&op),
                op.g_weight() + op.z_weight() > threshold,
                "{op:?} threshold {threshold}"
            );
        }
    }
}

/// With a zero threshold all coefficient truncation modes truncate only exactly zero propagation
/// branches, so they give identical terms.
#[test]
fn zero_threshold_coeff_modes_agree() {
    let pv = 0.9f64;
    let (src_op, _, _) = single_branch_fixture(pv);
    let run = |coeff_truncation| {
        let mut t = NumericTermsGz::<f64, 1>::empty(2);
        t.insert_or_add(src_op, 0.37);
        let t = propagate_terms_through_exc(
            t,
            (crate::operator::Operator::new(true, 1, (&[0]).to_vec(), (&[1]).to_vec()))
                .to_g_operator(),
            pv,
            coeff_truncation,
            None,
            None,
            None,
            DoomMode::Off,
            TruncationModeGz::NoTruncation,
            crate::trig::EvolutionMode::Unitary,
        );
        let key = |x: &(GzString<1>, f64)| format!("{:?}", x.0);
        let mut v: Vec<_> = t.iter().map(|(o, c)| (*o, *c)).collect();
        v.sort_by_key(key);
        v
    };
    let flat = run(CoefficientTruncationMode::Flat(0.0));
    assert!(!flat.is_empty());
    for mode in [
        CoefficientTruncationMode::GWeightScaled(0.0),
        CoefficientTruncationMode::TotalWeightScaled(0.0),
    ] {
        assert_eq!(run(mode), flat, "{mode:?}");
    }
}

/// Two propagation branches that are each below the coefficient threshold are truncated before merging,
/// even though their sum is above the threshold.
#[test]
fn coeff_truncation_drops_convergent_branches_before_merging() {
    let exc_a = SpinOrbitalBitString::<1>::from_indices(&[0]);
    let exc_b = SpinOrbitalBitString::<1>::from_indices(&[1]);
    let pv = 0.9f64;

    let op_z1 = GzString::<1> {
        g_lower: SpinOrbitalBitString::empty(),
        g_upper: SpinOrbitalBitString::empty(),
        // Z_{{1}}
        z: ZString(SpinOrbitalBitString::from_indices(&[1])),
        g_sign: 1,
    };
    let op_z0 = GzString::<1> {
        g_lower: SpinOrbitalBitString::empty(),
        g_upper: SpinOrbitalBitString::empty(),
        // Z_{{0}}
        z: ZString(SpinOrbitalBitString::from_indices(&[0])),
        g_sign: 1,
    };
    let out_op = GzString::<1> {
        g_lower: SpinOrbitalBitString::from_indices(&[0]),
        g_upper: SpinOrbitalBitString::from_indices(&[1]),
        // Z_{∅} = I
        z: ZString(SpinOrbitalBitString::empty()),
        g_sign: -1,
    };

    let per_unit_prefactor = |src_op: &GzString<1>| -> f64 {
        let mut k = None;
        propagate_operator_string_gz(
            src_op,
            // G(1)_{exc_a}^{exc_b}
            GOperator {
                sign: 1,
                lower: exc_a,
                upper: exc_b,
            },
            crate::trig::EvolutionMode::Unitary,
            &mut |kind, coeff, op| {
                if op == out_op {
                    let contrib = coeff.re * trig_value(kind, pv);
                    k = Some(k.unwrap_or(0.0) + contrib);
                }
            },
        );
        k.expect("expected propagation branch into out_op for this fixture")
    };
    let k1 = per_unit_prefactor(&op_z1);
    let k2 = per_unit_prefactor(&op_z0);
    assert!(k1.abs() > 1e-6 && k2.abs() > 1e-6);
    assert!(
        (k1 + k2).abs() < 1e-9 * k1.abs().max(1.0),
        "fixture assumption (opposite-sign per-unit operators) violated: k1={k1} k2={k2}"
    );

    let tol = 0.01f64;
    let threshold = 2.0 * tol; // out_op has g_weight()==2: tol * 2^(2-1)
    let target_each = 0.75 * threshold;
    let c1 = target_each / k1;
    let c2 = target_each / k2; // opposite sign vs c1, since k2 = -k1

    let build_terms = || {
        let mut terms = NumericTermsGz::<f64, 1>::empty(2);
        terms.insert_or_add(op_z1, c1);
        terms.insert_or_add(op_z0, c2);
        terms
    };
    assert!((c1 * k1).abs() < threshold);
    assert!((c2 * k2).abs() < threshold);
    assert!((c1 * k1 + c2 * k2).abs() > threshold);

    let coeff_terms = propagate_terms_through_exc(
        build_terms(),
        (crate::operator::Operator::new(true, 1, (&[0]).to_vec(), (&[1]).to_vec())).to_g_operator(),
        pv,
        CoefficientTruncationMode::GWeightScaled(tol),
        None,
        None,
        None,
        DoomMode::Off,
        TruncationModeGz::MajoranaWeightPaired(100),
        crate::trig::EvolutionMode::Unitary,
    );
    let coeff_out = coeff_terms
        .iter()
        .find(|(op, _)| **op == out_op)
        .map(|(_, c)| *c);
    assert!(
        coeff_out.is_none() || coeff_out == Some(0.0),
        "each independently sub-threshold contribution must be dropped \
         before merging, got {coeff_out:?}"
    );
}

/// Check that coefficient truncation on a small system gives a finite energy.
#[test]
fn coeff_truncation_small_system_yields_finite_energy() {
    use numpy::ndarray::Array4;

    let n_spatial = 2usize;
    let n_so = 2 * n_spatial;
    let mut rng = Rng::new(0xC0FF_EE12_3456_789A);

    let mut h_pq = numpy::ndarray::Array2::<Complex<f64>>::zeros((n_spatial, n_spatial));
    for p in 0..n_spatial {
        for q in p..n_spatial {
            let v = rng.frac() - 0.5;
            h_pq[[p, q]] = Complex::new(v, 0.0);
            h_pq[[q, p]] = Complex::new(v, 0.0);
        }
    }
    let mut h_pqrs = Array4::<Complex<f64>>::zeros((n_spatial, n_spatial, n_spatial, n_spatial));
    for p in 0..n_spatial {
        for q in 0..n_spatial {
            for r in 0..n_spatial {
                for s in 0..n_spatial {
                    if h_pqrs[[p, q, r, s]] != Complex::new(0.0, 0.0) {
                        continue;
                    }
                    let c = Complex::new(rng.frac() - 0.5, 0.0);
                    for (a, b, cc, d) in [(p, q, r, s), (q, p, s, r), (r, s, p, q), (s, r, q, p)] {
                        h_pqrs[[a, b, cc, d]] = c;
                    }
                }
            }
        }
    }

    let gz_terms: NumericTermsGz<Complex<f64>, 1> =
        crate::basis::gz::from_operator::from_integrals_gz(&h_pq.view(), &h_pqrs.view(), n_so);

    let trunc = TruncationModeGz::MajoranaWeightPaired(4);
    let excitations = [(vec![0i64], vec![1i64]), (vec![2i64], vec![3i64])];
    let mut terms = gz_terms;
    for (lower, upper) in excitations {
        let next = propagate_terms_through_exc(
            terms,
            (crate::operator::Operator::new(true, -1, (&lower).to_vec(), (&upper).to_vec()))
                .to_g_operator(),
            0.37,
            CoefficientTruncationMode::GWeightScaled(1e-6),
            None,
            None,
            None,
            DoomMode::Off,
            trunc,
            crate::trig::EvolutionMode::Unitary,
        );
        terms = next;
    }

    let mo_occ = vec![1.0, 1.0, 0.0, 0.0];
    let e = crate::basis::gz::energy::numeric_hf_energy_gz(&terms, &mo_occ, 1.5);
    assert!(e.is_finite(), "energy must be finite, got {e}");
}
mod ci_doom_tests {
    use super::*;

    /// `dets`, as basis-state indices into the dense `2^n_so`-dimensional Jordan-Wigner reference space.
    fn determinant_to_index(m: crate::spin_orbital_bit_string::SpinOrbitalBitString<1>) -> usize {
        m.iter_bits().fold(0usize, |acc, i| acc | (1usize << i))
    }

    /// Projector onto `dets` (diagonal 1 at each valid-CI-string basis state).
    fn proj_matrix(
        dets: &[crate::spin_orbital_bit_string::SpinOrbitalBitString<1>],
        n_so: usize,
    ) -> Mat {
        let dim = 1usize << n_so;
        let mut m = vec![Complex::new(0.0, 0.0); dim * dim];
        for &d in dets {
            let c = determinant_to_index(d);
            m[c * dim + c] = Complex::new(1.0, 0.0);
        }
        m
    }

    /// `‖P_V · M(op) · P_V‖ == 0`, the exact ground-truth criterion `CIDooming` approximates: `op`
    /// contributes nothing to `<HF|U_f† op U_f|HF>` iff no pair of valid CI strings is connected by
    /// it.
    fn oracle_doomed(op: &GzString<1>, proj: &Mat, n_so: usize) -> bool {
        let dim = 1usize << n_so;
        let m = gz_matrix(op, n_so);
        let pmp = matmul(&matmul(proj, &m, dim), proj, dim);
        let norm = pmp.iter().map(|c| c.norm()).fold(0.0, f64::max);
        norm < 1e-9
    }

    /// Check rand gz op.
    fn rand_gz_op(rng: &mut Rng, n_so: usize) -> GzString<1> {
        let mut idx: Vec<i64> = (0..n_so as i64).collect();
        shuffle(&mut idx, rng);
        let has_g = rng.coin();
        let (g_lower, g_upper) = if has_g {
            let ng = 1 + rng.below(2); // 1 or 2 indices per side
            let mut cur = 0usize;
            let lo = take_n(&idx, &mut cur, ng);
            let up = take_n(&idx, &mut cur, ng);
            (
                SpinOrbitalBitString::<1>::from_indices(&lo),
                SpinOrbitalBitString::<1>::from_indices(&up),
            )
        } else {
            (
                SpinOrbitalBitString::<1>::empty(),
                SpinOrbitalBitString::<1>::empty(),
            )
        };
        let g_indices: Vec<i64> = g_lower
            .iter_bits()
            .chain(g_upper.iter_bits())
            .map(|i| i as i64)
            .collect();
        let remaining: Vec<i64> = idx
            .iter()
            .copied()
            .filter(|i| !g_indices.contains(i))
            .collect();
        let nz = rng.below(remaining.len().min(3) + 1);
        let z = SpinOrbitalBitString::<1>::from_indices(&pick_subset(rng, &remaining, nz));
        let g_sign = if has_g && rng.coin() { -1 } else { 1 };
        let op = GzString::<1> {
            g_lower,
            g_upper,
            // Z_{z}
            z: ZString(z),
            g_sign,
        };
        op.debug_check();
        op
    }

    /// After each Schrödinger propagation step count `k` in a short excitation sequence, `term_is_doomed_ci_gz` must agree EXACTLY
    /// with the dense-matrix projector reference over a randomized sweep of `GzString`s. This pins the
    /// exact truncate boundary, not just energy agreement.
    #[test]
    fn term_is_doomed_ci_gz_matches_dense_oracle() {
        let n_so = 7usize;
        let occ: Vec<i64> = vec![0, 1, 2];
        let gens = vec![
            // G(-1)_{{0}}^{{3}}
            GOperator {
                sign: -1,
                lower: SpinOrbitalBitString::<1>::from_indices(&[0]),
                upper: SpinOrbitalBitString::<1>::from_indices(&[3]),
            },
            // G(-1)_{{1}}^{{4}}
            GOperator {
                sign: -1,
                lower: SpinOrbitalBitString::<1>::from_indices(&[1]),
                upper: SpinOrbitalBitString::<1>::from_indices(&[4]),
            },
            // G(-1)_{{2}}^{{5}}
            GOperator {
                sign: -1,
                lower: SpinOrbitalBitString::<1>::from_indices(&[2]),
                upper: SpinOrbitalBitString::<1>::from_indices(&[5]),
            },
        ];
        let cs = CiSpace::from_excitations(
            &gens,
            &(&occ)
                .iter()
                .map(|&index| i64::from(index))
                .collect::<Vec<_>>(),
            None,
            None,
        )
        .unwrap();
        let mut rng = Rng::new(0xC1_D00E_9AB5);
        let mut checked = 0usize;
        let mut n_doomed = 0usize;
        let mut n_kept = 0usize;
        for k in 0..=gens.len() {
            cs.check_propagation_step(k).unwrap();
            let v = cs.view(k);
            let proj = proj_matrix(&v.determinants.iter().collect::<Vec<_>>(), n_so);
            let mut memo = CiDoomingCacheGz::default();
            for _ in 0..400 {
                let op = rand_gz_op(&mut rng, n_so);
                let doomed = term_is_doomed_ci_gz(&op, &v, &mut memo);
                let want = oracle_doomed(&op, &proj, n_so);
                assert_eq!(
                    doomed,
                    want,
                    "Schrödinger propagation steps k={k}: term_is_doomed_ci_gz={doomed} oracle={want} op={op:?} \
                     |V_k|={}",
                    v.determinants.len()
                );
                if doomed {
                    n_doomed += 1;
                } else {
                    n_kept += 1;
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 400 * (gens.len() + 1));
        assert!(n_doomed > 50, "doom branch under-covered: {n_doomed}");
        assert!(n_kept > 50, "keep branch under-covered: {n_kept}");
    }

    /// Compare coefficient-based determinant checks with the dense projected operator.
    #[test]
    fn saved_determinants_match_dense_operator_checks() {
        let gens = vec![
            // G(-1)_{{3}}^{{0}}
            GOperator {
                sign: -1,
                lower: SpinOrbitalBitString::<1>::from_indices(&[3]),
                upper: SpinOrbitalBitString::<1>::from_indices(&[0]),
            },
            // G(-1)_{{4}}^{{1}}
            GOperator {
                sign: -1,
                lower: SpinOrbitalBitString::<1>::from_indices(&[4]),
                upper: SpinOrbitalBitString::<1>::from_indices(&[1]),
            },
            // G(-1)_{{5}}^{{2}}
            GOperator {
                sign: -1,
                lower: SpinOrbitalBitString::<1>::from_indices(&[5]),
                upper: SpinOrbitalBitString::<1>::from_indices(&[2]),
            },
        ];
        let space = CiSpace::from_excitations_with_parameters(
            &gens,
            &[0.6, 0.9, 0.4],
            &[0, 1, 2],
            0.2,
            None,
        )
        .unwrap();
        let mut rng = Rng::new(0xC1_D00E_73);
        for step in 0..=gens.len() {
            let view = space.view(step);
            let projection = proj_matrix(&view.determinants.iter().collect::<Vec<_>>(), 7);
            let mut memo = CiDoomingCacheGz::default();
            for _ in 0..200 {
                let op = rand_gz_op(&mut rng, 7);
                assert_eq!(
                    term_is_doomed_ci_gz(&op, &space.view(step), &mut memo),
                    oracle_doomed(&op, &projection, 7)
                );
            }
        }
    }

    /// Check verdict is independent of z given the same g.
    #[test]
    fn verdict_is_independent_of_z_given_the_same_g() {
        let _n_so = 8usize;
        let occ: Vec<i64> = vec![0, 1, 2, 3];
        let gens = vec![
            // G(-1)_{{0, 1}}^{{4, 5}}
            GOperator {
                sign: -1,
                lower: SpinOrbitalBitString::<1>::from_indices(&[0, 1]),
                upper: SpinOrbitalBitString::<1>::from_indices(&[4, 5]),
            },
            // G(-1)_{{2, 3}}^{{6, 7}}
            GOperator {
                sign: -1,
                lower: SpinOrbitalBitString::<1>::from_indices(&[2, 3]),
                upper: SpinOrbitalBitString::<1>::from_indices(&[6, 7]),
            },
        ];
        let cs = CiSpace::from_excitations(
            &gens,
            &(&occ)
                .iter()
                .map(|&index| i64::from(index))
                .collect::<Vec<_>>(),
            None,
            None,
        )
        .unwrap();
        cs.check_propagation_step(1).unwrap();
        let v = cs.view(1);
        let mut memo = CiDoomingCacheGz::default();

        let g_lower = SpinOrbitalBitString::<1>::from_indices(&[0]);
        let g_upper = SpinOrbitalBitString::<1>::from_indices(&[4]);
        let zs: Vec<SpinOrbitalBitString<1>> = vec![
            SpinOrbitalBitString::<1>::empty(),
            SpinOrbitalBitString::<1>::from_indices(&[1]),
            SpinOrbitalBitString::<1>::from_indices(&[2, 3]),
            SpinOrbitalBitString::<1>::from_indices(&[5, 6, 7]),
        ];
        let mut verdicts = Vec::new();
        for &z in &zs {
            let op = GzString::<1> {
                g_lower,
                g_upper,
                // Z_{z}
                z: ZString(z),
                g_sign: 1,
            };
            op.debug_check();
            verdicts.push(term_is_doomed_ci_gz(&op, &v, &mut memo));
        }
        assert!(
            verdicts.iter().all(|&d| d == verdicts[0]),
            "verdict must not depend on z: {verdicts:?}"
        );
    }

    /// A bare `Z^r` (no G operator at all) is NEVER CI-doomed, after any number of Schrödinger propagation steps and for any `r`:
    /// `<HF|Z^r|HF>` is always a valid witness (HF is always in `V_k`, and `Z^r` is never zero).
    #[test]
    fn bare_z_never_doomed() {
        let occ: Vec<i64> = vec![0, 1];
        // G(-1)_{{0}}^{{2}}
        let gens = vec![GOperator {
            sign: -1,
            lower: SpinOrbitalBitString::<1>::from_indices(&[0]),
            upper: SpinOrbitalBitString::<1>::from_indices(&[2]),
        }];
        let cs = CiSpace::from_excitations(
            &gens,
            &(&occ)
                .iter()
                .map(|&index| i64::from(index))
                .collect::<Vec<_>>(),
            None,
            None,
        )
        .unwrap();
        let mut rng = Rng::new(0xBA5E_2001);
        for k in 0..=1 {
            cs.check_propagation_step(k).unwrap();
            let v = cs.view(k);
            let mut memo = CiDoomingCacheGz::default();
            let identity = GzString::<1>::identity();
            assert!(!term_is_doomed_ci_gz(&identity, &v, &mut memo));
            for _ in 0..20 {
                let nz = 1 + rng.below(3);
                let z = SpinOrbitalBitString::<1>::from_indices(&pick_subset(
                    &mut rng,
                    &[0, 1, 2, 3, 4],
                    nz,
                ));
                let op = GzString::<1> {
                    g_lower: SpinOrbitalBitString::<1>::empty(),
                    g_upper: SpinOrbitalBitString::<1>::empty(),
                    // Z_{z}
                    z: ZString(z),
                    g_sign: 1,
                };
                assert!(!term_is_doomed_ci_gz(&op, &v, &mut memo));
            }
        }
    }

    /// Check ci doom gz tier1 catches joint unreachable hop.
    #[test]
    fn ci_doom_gz_tier1_catches_joint_unreachable_hop() {
        let n_so = 8usize;
        let occ: Vec<i64> = vec![0, 1, 2, 3];
        let gens = vec![
            // G(-1)_{{0, 1}}^{{4, 5}}
            GOperator {
                sign: -1,
                lower: SpinOrbitalBitString::<1>::from_indices(&[0, 1]),
                upper: SpinOrbitalBitString::<1>::from_indices(&[4, 5]),
            },
            // G(-1)_{{2, 3}}^{{6, 7}}
            GOperator {
                sign: -1,
                lower: SpinOrbitalBitString::<1>::from_indices(&[2, 3]),
                upper: SpinOrbitalBitString::<1>::from_indices(&[6, 7]),
            },
        ];
        let cs = CiSpace::from_excitations(
            &gens,
            &(&occ)
                .iter()
                .map(|&index| i64::from(index))
                .collect::<Vec<_>>(),
            None,
            None,
        )
        .unwrap();
        cs.check_propagation_step(2).unwrap();
        let v = cs.view(2);

        let dm = DoomingIndexSets {
            all_future_indices: SpinOrbitalBitString::<1>::from_indices(&[0, 1, 2, 3, 4, 5, 6, 7]),
        };
        let mut memo = CiDoomingCacheGz::default();
        let proj = proj_matrix(&v.determinants.iter().collect::<Vec<_>>(), n_so);

        for z in [
            SpinOrbitalBitString::<1>::empty(),
            SpinOrbitalBitString::<1>::from_indices(&[2]),
        ] {
            let op = GzString::<1> {
                g_lower: SpinOrbitalBitString::<1>::from_indices(&[0]),
                g_upper: SpinOrbitalBitString::<1>::from_indices(&[4]),
                // Z_{z}
                z: ZString(z),
                g_sign: 1,
            };
            op.debug_check();
            assert!(
                !term_is_doomed_gz(&op, &dm),
                "sanity: the frozen-G check alone must NOT catch this term"
            );
            assert!(
                term_is_doomed_ci_gz(&op, &v, &mut memo),
                "CIDooming's determinant scan must catch what the frozen-G check misses (z={z:?})"
            );
            assert!(oracle_doomed(&op, &proj, n_so));
        }
    }
}
