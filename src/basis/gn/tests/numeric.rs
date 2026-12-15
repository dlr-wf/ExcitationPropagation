use super::*;
use crate::basis::gn::string::GnString;
use crate::basis::gn::string::oracle::*;
use crate::ci::space::CiSpace;
use crate::operator::{GOperator, NString};
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::truncation::CoefficientTruncationMode;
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
    let avail = pool.len() - *cur;
    let k = k.min(avail);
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

/// Exact `exp(iθG)` for one of this basis's excitation generators, using the closed form `exp(iθG)
/// = I + (cosθ−1)G² + i·sinθ·G`.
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

/// Sanity check on the closed form's premise, independent of the propagation algebra under test:
/// `G³ == G` for a handful of random excitation generators.
#[test]
fn excitation_generator_cubes_to_itself() {
    let mut rng = Rng::new(777);
    for _ in 0..30 {
        let n_so = 6;
        let dim = 1usize << n_so;
        let mut pool: Vec<i64> = (0..n_so as i64).collect();
        shuffle(&mut pool, &mut rng);
        let k = 1 + rng.below(2);
        let a: Vec<i64> = pool[0..k].to_vec();
        let b: Vec<i64> = pool[k..2 * k].to_vec();
        let sign: i8 = if rng.coin() { 1 } else { -1 };
        let op = GnString::<1> {
            g_lower: SpinOrbitalBitString::from_indices(&a),
            g_upper: SpinOrbitalBitString::from_indices(&b),
            // N^{∅} = I
            n: NString(SpinOrbitalBitString::empty()),
            g_sign: sign,
        };
        let g = gn_matrix(&op, n_so);
        let g2 = matmul(&g, &g, dim);
        let g3 = matmul(&g2, &g, dim);
        assert!(
            max_abs_diff(&g3, &g) < 1e-10,
            "G^3 != G for a={a:?} b={b:?} sign={sign}"
        );
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CaseTag {
    InvalidN,
    InvalidG,
    NoOp,
    Case1,
    Case2,
    Case3,
}

/// Classify overlaps of this operator with the excitation and compute the sign.
fn classify_case<const W: usize>(
    term: &GnString<W>,
    exc_a: SpinOrbitalBitString<W>,
    exc_b: SpinOrbitalBitString<W>,
) -> (CaseTag, bool) {
    let n = term.n.0;
    let n_hit_a = n.overlaps(exc_a);
    let n_hit_b = n.overlaps(exc_b);
    if n_hit_a && n_hit_b {
        return (CaseTag::InvalidN, false);
    }
    let flip = n_hit_b;
    let (a, b) = if flip { (exc_b, exc_a) } else { (exc_a, exc_b) };
    let n_overlaps = n_hit_a || n_hit_b;

    let (bp, bq) = (term.g_lower, term.g_upper);
    let has_g = term.has_g();
    let mut g_overlaps = false;
    let (mut p, mut q) = (bp, bq);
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
            return (CaseTag::InvalidG, flip);
        }
        let parallel = lo_x_lo || hi_x_hi;
        g_overlaps = lo_x_lo || lo_x_hi || hi_x_lo || hi_x_hi;
        if parallel {
            std::mem::swap(&mut p, &mut q);
        }
    }
    if !g_overlaps && !n_overlaps {
        return (CaseTag::NoOp, flip);
    }
    let (p_idc, q_idc) = if g_overlaps {
        (p, q)
    } else {
        (SpinOrbitalBitString::empty(), SpinOrbitalBitString::empty())
    };
    let case1 = a.subset_of(q_idc) && b.subset_of(p_idc);
    let case2 = !g_overlaps;
    if case1 {
        (CaseTag::Case1, flip)
    } else if case2 {
        (CaseTag::Case2, flip)
    } else {
        (CaseTag::Case3, flip)
    }
}
/// Draw a disjoint operator and excitation within the spin orbital count.
fn gen_case(
    rng: &mut Rng,
    n_so: usize,
) -> (
    GnString<1>,
    SpinOrbitalBitString<1>,
    SpinOrbitalBitString<1>,
    i8,
    f64,
) {
    let mut pool: Vec<i64> = (0..n_so as i64).collect();
    shuffle(&mut pool, rng);
    let mut cur = 0usize;

    let g_len = rng.below(3).min(pool.len() / 2);
    let g_lower_v = take_n(&pool, &mut cur, g_len);
    let g_upper_v = take_n(&pool, &mut cur, g_len);

    let avail1 = pool.len() - cur;
    let n_len = rng.below(3).min(avail1);
    let n_v = take_n(&pool, &mut cur, n_len);

    let leftover: Vec<i64> = pool[cur..].to_vec();

    let g_sign: i8 = if g_lower_v.is_empty() {
        1
    } else if rng.coin() {
        1
    } else {
        -1
    };
    let term = GnString::<1> {
        g_lower: SpinOrbitalBitString::from_indices(&g_lower_v),
        g_upper: SpinOrbitalBitString::from_indices(&g_upper_v),
        // N^{n_v}
        n: NString(SpinOrbitalBitString::from_indices(&n_v)),
        g_sign,
    };

    let scenario = rng.below(7);
    let (a_v, b_v): (Vec<i64>, Vec<i64>) = match scenario {
        0 if !g_lower_v.is_empty() => {
            let k = 1 + rng.below(g_lower_v.len());
            (
                pick_subset(rng, &g_upper_v, k),
                pick_subset(rng, &g_lower_v, k),
            )
        }
        1 if !n_v.is_empty() && !leftover.is_empty() => {
            let k = (1 + rng.below(n_v.len())).min(leftover.len());
            if rng.coin() {
                (pick_subset(rng, &n_v, k), leftover[0..k].to_vec())
            } else {
                (leftover[0..k].to_vec(), pick_subset(rng, &n_v, k))
            }
        }
        2 if !g_upper_v.is_empty() && leftover.len() >= 3 => {
            if rng.coin() {
                (
                    vec![g_upper_v[0], leftover[0]],
                    vec![leftover[1], leftover[2]],
                )
            } else {
                (
                    vec![leftover[0], leftover[1]],
                    vec![g_lower_v[0], leftover[2]],
                )
            }
        }
        3 if n_v.len() >= 2 => (vec![n_v[0]], vec![n_v[1]]),
        4 if g_lower_v.len() >= 2 => (vec![g_lower_v[0]], vec![g_lower_v[1]]),
        4 if g_upper_v.len() >= 2 => (vec![g_upper_v[0]], vec![g_upper_v[1]]),
        6 if !g_upper_v.is_empty() && !n_v.is_empty() => (vec![g_upper_v[0]], vec![n_v[0]]),
        _ => {
            let avail = leftover.len();
            let k = rng.below(3).min(avail / 2);
            (leftover[0..k].to_vec(), leftover[k..2 * k].to_vec())
        }
    };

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

/// Check case3 no marginalization needs genuine expand c.
#[test]
fn case3_no_marginalization_needs_genuine_expand_c() {
    let n_so = 6;
    let dim = 1usize << n_so;
    let term = GnString::<1> {
        g_lower: SpinOrbitalBitString::from_indices(&[5]),
        g_upper: SpinOrbitalBitString::from_indices(&[2]),
        // N^{∅} = I
        n: NString(SpinOrbitalBitString::empty()),
        g_sign: 1,
    };
    let exc_a = SpinOrbitalBitString::<1>::from_indices(&[4]);
    let exc_b = SpinOrbitalBitString::<1>::from_indices(&[5]);
    let generator_sign: i8 = 1;
    let theta = 0.4789098717482816;
    let mut outputs = Vec::new();
    propagate_operator_string_gn(
        &term,
        // G(generator_sign)_{exc_a}^{exc_b}
        GOperator {
            sign: generator_sign,
            lower: exc_a,
            upper: exc_b,
        },
        crate::trig::EvolutionMode::Unitary,
        &mut |k, c, op| outputs.push((k, c, op)),
    );

    let h_mat = gn_matrix(&term, n_so);
    let exc_op = GnString::<1> {
        g_lower: exc_a,
        g_upper: exc_b,
        // N^{∅} = I
        n: NString(SpinOrbitalBitString::empty()),
        g_sign: generator_sign,
    };
    let g_mat = gn_matrix(&exc_op, n_so);
    let u = expm_g(&g_mat, dim, theta);
    let ud = dagger(&u, dim);
    let lhs = matmul(&matmul(&u, &h_mat, dim), &ud, dim);
    let mut rhs = h_mat.clone();
    for (k, c, op) in &outputs {
        let trig_val = match k {
            TrigKind::C1 => theta.cos() - 1.0,
            TrigKind::C2 => (2.0 * theta).cos() - 1.0,
            TrigKind::S1 => theta.sin(),
            TrigKind::S2 => (2.0 * theta).sin(),
        };
        let m = gn_matrix(op, n_so);
        for idx in 0..dim * dim {
            rhs[idx] += Complex::new(trig_val, 0.0) * (*c) * m[idx];
        }
    }
    let diff = max_abs_diff(&lhs, &rhs);
    assert!(diff < 1e-9, "diff={diff} outputs={outputs:?}");
}

/// Check gn dense matrix reference.
#[test]
fn gn_dense_matrix_oracle() {
    const N_CASES: usize = 5000;
    let mut rng = Rng::new(0xA5A5_1234_9876_ABCD);

    let mut n_case1 = 0usize;
    let mut n_case2 = 0usize;
    let mut n_case3 = 0usize;
    let mut n_flip = 0usize;
    let mut n_flip_case2 = 0usize;
    let mut n_flip_case3 = 0usize;
    let mut n_invalid_n = 0usize;
    let mut n_invalid_g = 0usize;
    let mut n_noop = 0usize;
    let mut n_sigma_pos = 0usize;
    let mut n_sigma_neg = 0usize;
    let mut n_alpha_pos = 0usize;
    let mut n_alpha_neg = 0usize;
    let mut n_exc_single = 0usize;
    let mut n_exc_double = 0usize;
    let mut n_obs_g_single = 0usize;
    let mut n_obs_g_double = 0usize;
    let mut n_pure_n = 0usize;
    let mut n_pure_g = 0usize;
    let mut n_both = 0usize;
    let mut checked = 0usize;

    for trial in 0..N_CASES {
        let n_so = if trial % 5 == 0 { 7 } else { 6 };
        let (term, exc_a, exc_b, generator_sign, theta) = gen_case(&mut rng, n_so);
        let (tag, flip) = classify_case(&term, exc_a, exc_b);

        match tag {
            CaseTag::InvalidN => n_invalid_n += 1,
            CaseTag::InvalidG => n_invalid_g += 1,
            CaseTag::NoOp => n_noop += 1,
            CaseTag::Case1 => n_case1 += 1,
            CaseTag::Case2 => n_case2 += 1,
            CaseTag::Case3 => n_case3 += 1,
        }
        if flip {
            n_flip += 1;
            if tag == CaseTag::Case2 {
                n_flip_case2 += 1;
            }
            if tag == CaseTag::Case3 {
                n_flip_case3 += 1;
            }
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
            if term.g_weight() == 2 {
                n_obs_g_single += 1;
            } else if term.g_weight() == 4 {
                n_obs_g_double += 1;
            }
        }
        let exc_weight = exc_a.count();
        if exc_weight == 1 {
            n_exc_single += 1;
        } else if exc_weight == 2 {
            n_exc_double += 1;
        }
        match (term.has_g(), term.n_weight() > 0) {
            (false, true) => n_pure_n += 1,
            (true, false) => n_pure_g += 1,
            (true, true) => n_both += 1,
            (false, false) => {}
        }

        let dim = 1usize << n_so;
        let h_mat = gn_matrix(&term, n_so);
        let exc_op = GnString::<1> {
            g_lower: exc_a,
            g_upper: exc_b,
            // N^{∅} = I
            n: NString(SpinOrbitalBitString::empty()),
            g_sign: generator_sign,
        };
        let g_mat = gn_matrix(&exc_op, n_so);
        let u = expm_g(&g_mat, dim, theta);
        let ud = dagger(&u, dim);
        let lhs = matmul(&matmul(&u, &h_mat, dim), &ud, dim);

        let mut outputs: Vec<(TrigKind, Complex<f64>, GnString<1>)> = Vec::new();
        propagate_operator_string_gn(
            &term,
            // G(generator_sign)_{exc_a}^{exc_b}
            GOperator {
                sign: generator_sign,
                lower: exc_a,
                upper: exc_b,
            },
            crate::trig::EvolutionMode::Unitary,
            &mut |k, c, op| outputs.push((k, c, op)),
        );

        if matches!(tag, CaseTag::InvalidN | CaseTag::InvalidG | CaseTag::NoOp) {
            assert!(
                outputs.is_empty(),
                "expected empty propagation branch for {tag:?} at trial {trial}: term={term:?} a={exc_a:?} b={exc_b:?}"
            );
        }

        let mut rhs = h_mat.clone();
        for (k, c, op) in &outputs {
            let trig_val = match k {
                TrigKind::C1 => theta.cos() - 1.0,
                TrigKind::C2 => (2.0 * theta).cos() - 1.0,
                TrigKind::S1 => theta.sin(),
                TrigKind::S2 => (2.0 * theta).sin(),
            };
            let m = gn_matrix(op, n_so);
            for idx in 0..dim * dim {
                rhs[idx] += Complex::new(trig_val, 0.0) * (*c) * m[idx];
            }
        }

        let diff = max_abs_diff(&lhs, &rhs);
        assert!(
            diff < 1e-9,
            "oracle mismatch at trial {trial} (n_so={n_so}, case={tag:?}, flip={flip}): diff={diff}\n\
             term={term:?}\n exc_a={exc_a:?} exc_b={exc_b:?} generator_sign={generator_sign} theta={theta}\n\
             outputs={outputs:?}"
        );
        checked += 1;
    }

    eprintln!(
        "gn oracle coverage: checked={checked} case1={n_case1} case2={n_case2} case3={n_case3} \
         flip={n_flip} (case2={n_flip_case2} case3={n_flip_case3}) invalid_n={n_invalid_n} \
         invalid_g={n_invalid_g} noop={n_noop} sigma+={n_sigma_pos} sigma-={n_sigma_neg} \
         alpha+={n_alpha_pos} alpha-={n_alpha_neg} exc_single={n_exc_single} exc_double={n_exc_double} \
         obs_g_single={n_obs_g_single} obs_g_double={n_obs_g_double} pure_n={n_pure_n} pure_g={n_pure_g} both={n_both}"
    );

    assert_eq!(checked, N_CASES);
    assert!(n_case1 >= 200, "case1 under-covered: {n_case1}");
    assert!(n_case2 >= 200, "case2 under-covered: {n_case2}");
    assert!(n_case3 >= 200, "case3 under-covered: {n_case3}");
    assert!(n_flip >= 200, "flip under-covered: {n_flip}");
    assert!(n_flip_case2 > 0, "flip never exercised inside case2");
    assert!(n_flip_case3 > 0, "flip never exercised inside case3");
    assert!(
        n_invalid_n >= 20,
        "invalid-N-overlap under-covered: {n_invalid_n}"
    );
    assert!(
        n_invalid_g >= 20,
        "invalid-G-overlap under-covered: {n_invalid_g}"
    );
    assert!(
        n_sigma_pos >= 200 && n_sigma_neg >= 200,
        "sigma not covered both ways"
    );
    assert!(
        n_alpha_pos >= 200 && n_alpha_neg >= 200,
        "alpha not covered both ways"
    );
    assert!(
        n_exc_single >= 200 && n_exc_double >= 200,
        "excitation singles/doubles under-covered"
    );
    assert!(
        n_obs_g_single >= 200 && n_obs_g_double >= 200,
        "observable G singles/doubles under-covered"
    );
    assert!(
        n_pure_n >= 200,
        "pure-N (no G) observable under-covered: {n_pure_n}"
    );
    assert!(
        n_pure_g >= 200,
        "pure-G (no N) observable under-covered: {n_pure_g}"
    );
    assert!(
        n_both >= 200,
        "mixed G+N observable under-covered: {n_both}"
    );
}

/// Random `GnString` with disjoint `g_lower`/`g_upper`/`n` over `n_so` spin-orbitals.
fn rand_op(rng: &mut Rng, n_so: usize) -> GnString<1> {
    let mut pool: Vec<i64> = (0..n_so as i64).collect();
    shuffle(&mut pool, rng);
    let mut cur = 0usize;
    let ng = rng.below(3);
    let g_lower = take_n(&pool, &mut cur, ng);
    let g_upper = take_n(&pool, &mut cur, ng);
    let n = take_n(&pool, &mut cur, rng.below(n_so - 2 * ng + 1));
    GnString {
        g_lower: SpinOrbitalBitString::from_indices(&g_lower),
        g_upper: SpinOrbitalBitString::from_indices(&g_upper),
        // N^{n}
        n: NString(SpinOrbitalBitString::from_indices(&n)),
        g_sign: if g_lower.is_empty() {
            1
        } else if rng.coin() {
            1
        } else {
            -1
        },
    }
}

/// `majorana_weight` is `|g| + 2|s|`, and it really is the LONGEST monomial in the expansion: `N^s`
/// contributes substrings `w ⊆ s` of every size, the largest being `w = s` at popcount `2|s|`, on
/// top of the `|g|` unpaired Majoranas.
#[test]
fn gn_majorana_weight_is_g_plus_two_n() {
    let mut rng = Rng::new(0x5EED_0010);
    for _ in 0..2000 {
        let op = rand_op(&mut rng, 12);
        assert_eq!(op.majorana_weight(), op.g_weight() + 2 * op.n_weight());
        assert!(op.majorana_weight() >= op.g_weight());
    }
}

/// The G-less exception must change the verdict on exactly the G-less terms above the threshold and on nothing
/// else, using the same G and N weights as the corresponding weight-only mode.
#[test]
fn gn_majorana_weight_paired_g_less_exception() {
    let mut rng = Rng::new(0x5EED_0011);
    let occ = SpinOrbitalBitString::<1>::empty(); // unused by these modes
    let mut n_excepted = 0usize;
    let mut n_agree_with_g = 0usize;
    for _ in 0..8000 {
        let op = rand_op(&mut rng, 12);
        let m = rng.below(9) as u32;

        let plain = TruncationModeGn::MajoranaWeight(m).is_term_truncated(&op, occ);
        let paired = TruncationModeGn::MajoranaWeightPaired(m).is_term_truncated(&op, occ);
        assert_eq!(plain, op.majorana_weight() > m);
        assert!(!(paired && !plain), "paired dropped a term plain kept");
        assert_eq!(plain != paired, !op.has_g() && op.majorana_weight() > m);
        if plain != paired {
            n_excepted += 1;
        }
        let permissive = op.has_g() && op.g_weight() > m;
        assert_eq!(
            permissive,
            TruncationModeGn::GWeight(m).is_term_truncated(&op, occ)
        );
        n_agree_with_g += 1;
    }
    assert!(
        n_excepted > 100,
        "the G-less exception never applied, so the test proves nothing"
    );
    assert_eq!(n_agree_with_g, 8000);
}

/// Check every combination of weight truncation and coefficient truncation against a reference that
/// truncates each propagation branch with independently computed thresholds.
/// The reference thresholds are `tol` for `Flat`, `tol * 2^(g_weight - 1)` or `tol` without a G operator
/// for `GWeightScaled`, and `tol * 2^(g_weight - 1 + n_weight)` for `TotalWeightScaled`.
#[test]
fn gn_coeff_modes_match_per_branch_reference() {
    use std::collections::HashMap;
    let n_so = 6usize;
    let (exc_lower, exc_upper) = ([0i64], [4i64]);
    let exc_a = SpinOrbitalBitString::<1>::from_indices(&exc_lower);
    let exc_b = SpinOrbitalBitString::<1>::from_indices(&exc_upper);
    let pv = 0.7f64;
    let occ = SpinOrbitalBitString::<1>::empty();
    let trig = |k: TrigKind| match k {
        TrigKind::C1 => pv.cos() - 1.0,
        TrigKind::C2 => (2.0 * pv).cos() - 1.0,
        TrigKind::S1 => pv.sin(),
        TrigKind::S2 => (2.0 * pv).sin(),
    };
    let reference_threshold = |mode: CoefficientTruncationMode, op: &GnString<1>| -> f64 {
        let (g, n) = (op.g_weight() as i32, op.n_weight() as i32);
        match mode {
            CoefficientTruncationMode::Flat(tol) => tol,
            CoefficientTruncationMode::GWeightScaled(tol) if g > 0 => tol * 2f64.powi(g - 1),
            CoefficientTruncationMode::GWeightScaled(tol) => tol,
            CoefficientTruncationMode::TotalWeightScaled(tol) => tol * 2f64.powi(g - 1 + n),
        }
    };
    let mut rng = Rng::new(0x5EED_0021);
    let mut n_bound = 0usize;
    for round in 0..30 {
        let mut src: Vec<(GnString<1>, f64)> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for _ in 0..25 {
            let op = rand_op(&mut rng, n_so);
            if seen.insert(op) {
                src.push((op, (rng.below(2001) as f64 - 1000.0) / 1000.0));
            }
        }
        let threshold = 3 + (round % 3) as u32;
        for trunc in [
            TruncationModeGn::NoTruncation,
            TruncationModeGn::GWeight(threshold),
            TruncationModeGn::TotalWeight(threshold),
            TruncationModeGn::MajoranaWeightPaired(threshold + 2),
        ] {
            for tol in [0.0f64, 0.02, 0.1] {
                for coeff_truncation in [
                    CoefficientTruncationMode::Flat(tol),
                    CoefficientTruncationMode::GWeightScaled(tol),
                    CoefficientTruncationMode::TotalWeightScaled(tol),
                ] {
                    let reference = |use_tol: bool| {
                        let mut acc: HashMap<GnString<1>, f64> = src.iter().cloned().collect();
                        for (op, c) in &src {
                            propagate_operator_string_gn(
                                op,
                                // G(1)_{exc_a}^{exc_b}
                                GOperator {
                                    sign: 1,
                                    lower: exc_a,
                                    upper: exc_b,
                                },
                                crate::trig::EvolutionMode::Unitary,
                                &mut |kind, coeff, out| {
                                    if trunc.is_term_truncated(&out, occ) {
                                        return;
                                    }
                                    let v = c * coeff.re * trig(kind);
                                    let is_identity = !out.has_g() && out.n.0.is_empty();
                                    let t = reference_threshold(coeff_truncation, &out);
                                    if use_tol && !is_identity && v.abs() <= t {
                                        return;
                                    }
                                    *acc.entry(out).or_insert(0.0) += v;
                                },
                            );
                        }
                        acc
                    };
                    let mut t = NumericTermsGn::<f64, 1>::empty(n_so);
                    for (op, c) in &src {
                        t.insert_or_add(*op, *c);
                    }
                    let t = propagate_terms_through_exc(
                        t,
                        (crate::operator::Operator::new(
                            true,
                            1,
                            (&exc_lower).to_vec(),
                            (&exc_upper).to_vec(),
                        ))
                        .to_g_operator(),
                        pv,
                        coeff_truncation,
                        None,
                        None,
                        None.or(None),
                        DoomMode::Off,
                        trunc,
                        crate::trig::EvolutionMode::Unitary,
                    );
                    let got: HashMap<_, _> = t.iter().map(|(o, c)| (*o, *c)).collect();
                    let want = reference(true);
                    let get = |m: &HashMap<GnString<1>, f64>, k: &GnString<1>| {
                        m.get(k).copied().unwrap_or(0.0)
                    };
                    for k in got.keys().chain(want.keys()) {
                        assert!(
                            (get(&got, k) - get(&want, k)).abs() < 1e-12,
                            "{trunc:?} {coeff_truncation:?}: key {k:?} got {} want {}",
                            get(&got, k),
                            get(&want, k)
                        );
                    }
                    if tol > 0.0 && want.len() < reference(false).len() {
                        n_bound += 1;
                    }
                }
            }
        }
    }
    assert!(
        n_bound > 100,
        "coefficient threshold never bound, so the test proves nothing ({n_bound})"
    );
}

/// Check n weight virtual splits n weight.
#[test]
fn n_weight_virtual_splits_n_weight() {
    let mut rng = Rng::new(0x5EED_0001);
    let n_so = 12;
    let mut saw_partial = 0usize;
    for _ in 0..2000 {
        let op = rand_op(&mut rng, n_so);
        let occ_idx: Vec<i64> = (0..n_so as i64).filter(|_| rng.coin()).collect();
        let occ = SpinOrbitalBitString::<1>::from_indices(&occ_idx);

        let virt = op.n_weight_virtual(occ);
        let occupied = op.n.0.and(occ).count();
        assert_eq!(virt + occupied, op.n_weight());
        if virt > 0 && occupied > 0 {
            saw_partial += 1;
        }
    }
    assert!(
        saw_partial > 100,
        "test never produced a mixed occ/virt N operator"
    );
}

/// Check n weight virtual boundary cases.
#[test]
fn n_weight_virtual_boundary_cases() {
    let mut rng = Rng::new(0x5EED_0002);
    let n_so = 12;
    let all: Vec<i64> = (0..n_so as i64).collect();
    let occ_all = SpinOrbitalBitString::<1>::from_indices(&all);
    let occ_none = SpinOrbitalBitString::<1>::empty();
    for _ in 0..500 {
        let op = rand_op(&mut rng, n_so);
        assert_eq!(op.n_weight_virtual(occ_none), op.n_weight());
        assert_eq!(op.n_weight_virtual(occ_all), 0);
    }
}

/// Check gn truncation virtual modes.
#[test]
fn gn_truncation_virtual_modes() {
    let mut rng = Rng::new(0x5EED_0003);
    let n_so = 12;
    let mut n_dropped_by_n_only = 0usize;
    let mut n_dropped_by_g_only = 0usize;
    for _ in 0..4000 {
        let op = rand_op(&mut rng, n_so);
        let occ_idx: Vec<i64> = (0..n_so as i64).filter(|_| rng.coin()).collect();
        let occ = SpinOrbitalBitString::<1>::from_indices(&occ_idx);
        let (g, k) = (rng.below(5) as u32, rng.below(4) as u32);

        let by_g = TruncationModeGn::GWeight(g).is_term_truncated(&op, occ);
        let by_n = TruncationModeGn::NWeightVirtual(k).is_term_truncated(&op, occ);
        let joint = TruncationModeGn::GWeightNWeightVirtual(g, k).is_term_truncated(&op, occ);
        assert_eq!(joint, by_g || by_n);
        assert_eq!(by_n, op.n_weight_virtual(occ) > k);
        if by_n && !by_g {
            n_dropped_by_n_only += 1;
        }
        if by_g && !by_n {
            n_dropped_by_g_only += 1;
        }
    }
    assert!(
        n_dropped_by_n_only > 50,
        "N weight threshold never bound independently"
    );
    assert!(
        n_dropped_by_g_only > 50,
        "G weight threshold never bound independently"
    );
}

/// Check gn truncation virtual noop at large threshold.
#[test]
fn gn_truncation_virtual_noop_at_large_threshold() {
    let mut rng = Rng::new(0x5EED_0004);
    let n_so = 12;
    for _ in 0..1000 {
        let op = rand_op(&mut rng, n_so);
        let occ_idx: Vec<i64> = (0..n_so as i64).filter(|_| rng.coin()).collect();
        let occ = SpinOrbitalBitString::<1>::from_indices(&occ_idx);
        let big = n_so as u32;
        assert!(!TruncationModeGn::NWeightVirtual(big).is_term_truncated(&op, occ));
        for g in 0..5u32 {
            assert_eq!(
                TruncationModeGn::GWeightNWeightVirtual(g, big).is_term_truncated(&op, occ),
                TruncationModeGn::GWeight(g).is_term_truncated(&op, occ),
            );
        }
    }
}
#[test]
fn gn_dooming_drops_number_projectors_on_frozen_empty_orbitals() {
    let dooming_index_sets = DoomingIndexSets {
        all_future_indices: SpinOrbitalBitString::<1>::from_indices(&[1]),
    };
    let occupied_indices = SpinOrbitalBitString::from_indices(&[0]);
    let allowed_n_indices = occupied_indices.or(dooming_index_sets.all_future_indices);

    for (index, should_drop) in [(0, false), (1, false), (2, true)] {
        let operator_string = GnString {
            g_lower: SpinOrbitalBitString::empty(),
            g_upper: SpinOrbitalBitString::empty(),
            // N^{i} = n_i
            n: NString(SpinOrbitalBitString::from_indices(&[index])),
            g_sign: 1,
        };
        assert_eq!(
            term_is_doomed_gn(
                &operator_string,
                &dooming_index_sets,
                Some(allowed_n_indices)
            ),
            should_drop,
        );
        assert!(!term_is_doomed_gn(
            &operator_string,
            &dooming_index_sets,
            None
        ));
    }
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
    fn oracle_doomed(op: &GnString<1>, proj: &Mat, n_so: usize) -> bool {
        let dim = 1usize << n_so;
        let m = gn_matrix(op, n_so);
        let pmp = matmul(&matmul(proj, &m, dim), proj, dim);
        let norm = pmp.iter().map(|c| c.norm()).fold(0.0, f64::max);
        norm < 1e-9
    }

    /// After each Schrödinger propagation step count `k` in a short excitation sequence, `term_is_doomed_ci_gn` must agree EXACTLY
    /// with the dense-matrix projector reference over a randomized sweep of `GnString`s. This pins the
    /// exact truncate boundary, not just energy agreement.
    #[test]
    fn term_is_doomed_ci_gn_matches_dense_oracle() {
        let n_so = 7usize;
        let occ: Vec<i64> = vec![0, 1, 2];
        let gens = vec![
            // G(-1)_{{0}}^{{3}}
            GOperator {
                sign: -1,
                lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    0,
                ]),
                upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    3,
                ]),
            },
            // G(-1)_{{1}}^{{4}}
            GOperator {
                sign: -1,
                lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    1,
                ]),
                upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    4,
                ]),
            },
            // G(-1)_{{2}}^{{5}}
            GOperator {
                sign: -1,
                lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    2,
                ]),
                upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    5,
                ]),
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
        let mut rng = Rng::new(0xC1_D00E_1234);
        let mut checked = 0usize;
        let mut n_doomed = 0usize;
        let mut n_kept = 0usize;
        for k in 0..=gens.len() {
            cs.check_propagation_step(k).unwrap();
            let v = cs.view(k);
            let proj = proj_matrix(&v.determinants.iter().collect::<Vec<_>>(), n_so);
            let mut memo = CiDoomingCacheGn::<1>::default();
            for _ in 0..400 {
                let op = rand_op(&mut rng, n_so);
                let doomed = term_is_doomed_ci_gn(&op, &v, &mut memo);
                let want = oracle_doomed(&op, &proj, n_so);
                assert_eq!(
                    doomed,
                    want,
                    "Schrödinger propagation steps k={k}: term_is_doomed_ci_gn={doomed} oracle={want} op={op:?} \
                     |V_k|={}",
                    v.determinants.len()
                );
                if doomed {
                    n_doomed += 1;
                } else {
                    n_kept += 1;
                }
                checked += 1;
                let uncached = term_is_doomed_ci_from_saved_results_gn(&op, &v, &memo);
                assert_eq!(doomed, uncached);
            }
        }
        assert_eq!(checked, 400 * (gens.len() + 1));
        assert!(n_doomed > 100, "doom branch under-covered: {n_doomed}");
        assert!(n_kept > 100, "keep branch under-covered: {n_kept}");
    }

    /// Check ci doom gn tier1 catches joint unreachable hop.
    #[test]
    fn ci_doom_gn_tier1_catches_joint_unreachable_hop() {
        let n_so = 8usize;
        let occ: Vec<i64> = vec![0, 1, 2, 3];
        let gens = vec![
            // G(-1)_{{0, 1}}^{{4, 5}}
            GOperator {
                sign: -1,
                lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    0, 1,
                ]),
                upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    4, 5,
                ]),
            },
            // G(-1)_{{2, 3}}^{{6, 7}}
            GOperator {
                sign: -1,
                lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    2, 3,
                ]),
                upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    6, 7,
                ]),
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

        let op = GnString::<1> {
            g_lower: SpinOrbitalBitString::from_indices(&[0]),
            g_upper: SpinOrbitalBitString::from_indices(&[4]),
            // N^{∅} = I
            n: NString(SpinOrbitalBitString::empty()),
            g_sign: 1,
        };
        let dm = DoomingIndexSets {
            all_future_indices: SpinOrbitalBitString::<1>::from_indices(&[0, 1, 2, 3, 4, 5, 6, 7]),
        };
        assert!(
            !term_is_doomed_gn(&op, &dm, None),
            "sanity: the frozen-G check alone must NOT catch this term"
        );

        let mut memo = CiDoomingCacheGn::<1>::default();
        assert!(
            term_is_doomed_ci_gn(&op, &v, &mut memo),
            "CIDooming's determinant scan must catch what the frozen-G check misses"
        );
        let proj = proj_matrix(&v.determinants.iter().collect::<Vec<_>>(), n_so);
        assert!(oracle_doomed(&op, &proj, n_so));
    }

    /// The identity operator (`<HF|HF>`) is never doomed after any number of Schrödinger propagation steps: HF is always in `V_k`.
    #[test]
    fn ci_doom_gn_identity_never_doomed() {
        let occ: Vec<i64> = vec![0, 1];
        // G(-1)_{{0}}^{{2}}
        let gens = vec![GOperator {
            sign: -1,
            lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[0]),
            upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[2]),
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
        for k in 0..=1 {
            cs.check_propagation_step(k).unwrap();
            let v = cs.view(k);
            let mut memo = CiDoomingCacheGn::<1>::default();
            let identity = GnString::<1>::identity();
            assert!(!term_is_doomed_ci_gn(&identity, &v, &mut memo));
        }
    }
    /// Check term is doomed ci gn coeff matches dense reference at zero tol.
    #[test]
    fn term_is_doomed_ci_gn_coeff_matches_dense_oracle_at_zero_tol() {
        let n_so = 7usize;
        let occ: Vec<i64> = vec![0, 1, 2];
        let gens = vec![
            // G(-1)_{{0}}^{{3}}
            GOperator {
                sign: -1,
                lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    0,
                ]),
                upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    3,
                ]),
            },
            // G(-1)_{{1}}^{{4}}
            GOperator {
                sign: -1,
                lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    1,
                ]),
                upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    4,
                ]),
            },
            // G(-1)_{{2}}^{{5}}
            GOperator {
                sign: -1,
                lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    2,
                ]),
                upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<1>::from_indices(&[
                    5,
                ]),
            },
        ];
        let params = vec![0.61, 1.27, 0.43];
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
        let ccs = CiSpace::from_excitations_with_parameters(
            &gens,
            &params,
            &(&occ)
                .iter()
                .map(|&index| i64::from(index))
                .collect::<Vec<_>>(),
            0.0,
            None,
        )
        .unwrap();
        let mut rng = Rng::new(0xC1_D00E_1234);
        let mut n_doomed = 0usize;
        let mut n_kept = 0usize;
        for k in 0..=gens.len() {
            cs.check_propagation_step(k).unwrap();
            ccs.check_propagation_step(k).unwrap();
            let v_exact = cs.view(k);
            let v = ccs.view(k);
            let mut saved_determinants: Vec<
                crate::spin_orbital_bit_string::SpinOrbitalBitString<1>,
            > = v.determinants.iter().collect();
            saved_determinants.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            let mut expected_determinants: Vec<
                crate::spin_orbital_bit_string::SpinOrbitalBitString<1>,
            > = v_exact.determinants.iter().collect();
            expected_determinants.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            assert_eq!(
                saved_determinants, expected_determinants,
                "Schrödinger propagation steps k={k}: tol=0 saved determinants != reachable set"
            );
            let proj = proj_matrix(&saved_determinants, n_so);
            let mut memo = CiDoomingCacheGn::<1>::default();
            for _ in 0..400 {
                let op = rand_op(&mut rng, n_so);
                let doomed = term_is_doomed_ci_gn(&op, &v, &mut memo);
                let want = oracle_doomed(&op, &proj, n_so);
                assert_eq!(
                    doomed, want,
                    "Schrödinger propagation steps k={k}: term_is_doomed_ci_gn={doomed} oracle={want} op={op:?}"
                );
                let uncached = term_is_doomed_ci_from_saved_results_gn(&op, &v, &memo);
                assert_eq!(doomed, uncached);
                if doomed { n_doomed += 1 } else { n_kept += 1 }
            }
        }
        assert!(n_doomed > 100, "doom branch under-covered: {n_doomed}");
        assert!(n_kept > 100, "keep branch under-covered: {n_kept}");
    }
}
