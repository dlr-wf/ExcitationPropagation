use super::*;
use crate::basis::gn::string::oracle::Mat;
use crate::basis::gz::string::oracle::gz_matrix;
use crate::basis::gz::truncation::TruncationModeGz;
use crate::operator::{GOperator, ZString};
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::truncation::CoefficientTruncationMode;
use crate::truncation::DoomMode;

const NSO: usize = 8;
const DIM: usize = 1 << NSO;

/// Build a parity-basis operator from G and Z indices, normalizing the identity sign.
fn mk(gl: &[i64], gu: &[i64], z: &[i64], sign: i8) -> GzString<1> {
    let no_g = gl.is_empty() && gu.is_empty();
    GzString {
        g_lower: SpinOrbitalBitString::from_indices(gl),
        g_upper: SpinOrbitalBitString::from_indices(gu),
        // Z_{z}
        z: ZString(SpinOrbitalBitString::from_indices(z)),
        g_sign: if no_g { 1 } else { sign },
    }
}

/// Return the normalized matrix trace `Tr(A†B)/2^L` for the 2 dense operators.
fn hs_inner(a: &Mat, b: &Mat) -> Complexish {
    let mut re = 0.0;
    let mut im = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        let p = x.conj() * y;
        re += p.re;
        im += p.im;
    }
    Complexish {
        re: re / DIM as f64,
        im: im / DIM as f64,
    }
}

struct Complexish {
    re: f64,
    im: f64,
}

/// Sum dense operator matrices weighted by the stored coefficients.
fn dense_of(terms: &NumericTermsGz<f64, 1>) -> Mat {
    let mut m = vec![num_complex::Complex::new(0.0, 0.0); DIM * DIM];
    for (op, c) in terms.iter() {
        let om = gz_matrix(op, NSO);
        for k in 0..DIM * DIM {
            m[k] += om[k] * *c;
        }
    }
    m
}

/// Build a small parity-basis terms with Z-only, G-only, and mixed operator strings.
fn sample_terms() -> NumericTermsGz<f64, 1> {
    let mut t = NumericTermsGz::<f64, 1>::empty(NSO);
    t.insert_or_add(mk(&[], &[], &[], 1), 0.75); // identity
    t.insert_or_add(mk(&[], &[], &[1], 1), -1.25); // Z^{1}
    t.insert_or_add(mk(&[], &[], &[0, 3], 1), 0.5); // Z^{0,3}
    t.insert_or_add(mk(&[0], &[4], &[2], 1), 0.9); // G(+1)_0^4 Z^{2}
    t.insert_or_add(mk(&[1], &[5], &[], -1), -0.4); // G(-1)_1^5
    t.insert_or_add(mk(&[0, 1], &[4, 5], &[7], 1), 0.3); // rank-2 G
    t.insert_or_add(mk(&[0], &[4], &[2], -1), 0.2);
    t
}

/// Check hs norm matches the dense matrix.
#[test]
fn hs_norm_matches_the_dense_matrix() {
    let t = sample_terms();
    let m = dense_of(&t);
    let dense = hs_inner(&m, &m);
    let st = terms_stats_gz(&t, true);
    assert!(
        dense.im.abs() < 1e-12,
        "‖M‖² must be real, got im = {}",
        dense.im
    );
    assert!(
        (dense.re - st.hs_norm2).abs() < 1e-10 * dense.re.max(1.0),
        "hs_norm2 {} != dense {}",
        st.hs_norm2,
        dense.re
    );
}

/// Check pairwise that distinct basis elements are orthogonal.
#[test]
fn distinct_basis_elements_are_orthogonal() {
    let ops = [
        mk(&[], &[], &[1], 1),
        mk(&[], &[], &[0, 3], 1),
        mk(&[0], &[4], &[2], 1),
        mk(&[0], &[4], &[], 1),
        mk(&[1], &[5], &[], -1),
        mk(&[0, 1], &[4, 5], &[7], 1),
    ];
    for (i, a) in ops.iter().enumerate() {
        let ma = gz_matrix(a, NSO);
        let self_norm = hs_inner(&ma, &ma).re;
        assert!(
            (self_norm - norm_weight_gz(a)).abs() < 1e-12,
            "op {i}: ‖·‖² {self_norm} != w {}",
            norm_weight_gz(a)
        );
        for (j, b) in ops.iter().enumerate().skip(i + 1) {
            let mb = gz_matrix(b, NSO);
            let ip = hs_inner(&ma, &mb);
            assert!(
                ip.re.abs() < 1e-12 && ip.im.abs() < 1e-12,
                "ops {i},{j} not orthogonal"
            );
        }
    }
}

/// THE GATE for every downstream number: untruncated conjugation preserves `hs_norm2`.
#[test]
fn norm_is_conserved_under_untruncated_propagation() {
    for &theta in &[0.3f64, 1.1, -0.7, 2.4] {
        let mut t = sample_terms();
        let n0 = terms_stats_gz(&t, false).hs_norm2;
        for (lower, upper) in [
            (vec![0i64, 1], vec![4i64, 5]),
            (vec![2i64, 3], vec![6i64, 7]),
            (vec![0i64, 3], vec![5i64, 6]),
        ] {
            let next = crate::basis::gz::numeric::propagate_terms_through_exc(
                t,
                (crate::operator::Operator::new(true, -1, (&lower).to_vec(), (&upper).to_vec()))
                    .to_g_operator(),
                theta,
                CoefficientTruncationMode::Flat(0.0),
                None,
                None,
                None,
                DoomMode::Off,
                TruncationModeGz::NoTruncation,
                crate::trig::EvolutionMode::Unitary,
            );
            t = next;
            let n = terms_stats_gz(&t, false).hs_norm2;
            assert!(
                (n - n0).abs() < 1e-10 * n0,
                "theta={theta}: norm drifted {n0} -> {n}"
            );
        }
    }
}

/// Check dooming across all terms and the coefficients after truncation.
#[test]
fn dooming_sweeps_existing_terms() {
    let (lower, upper) = (vec![0i64, 1], vec![4i64, 5]);
    // G(-1)_{{0}}^{{4}}
    let fut = [GOperator {
        sign: -1,
        lower: SpinOrbitalBitString::<1>::from_indices(&[0]),
        upper: SpinOrbitalBitString::<1>::from_indices(&[4]),
    }];

    let t_new = crate::basis::gz::numeric::propagate_terms_through_exc(
        sample_terms(),
        (crate::operator::Operator::new(true, -1, (&lower).to_vec(), (&upper).to_vec()))
            .to_g_operator(),
        0.6,
        CoefficientTruncationMode::Flat(0.0),
        Some(&fut),
        None,
        None,
        DoomMode::Off,
        TruncationModeGz::NoTruncation,
        crate::trig::EvolutionMode::Unitary,
    );
    let t_all = crate::basis::gz::numeric::propagate_terms_through_exc(
        sample_terms(),
        (crate::operator::Operator::new(true, -1, (&lower).to_vec(), (&upper).to_vec()))
            .to_g_operator(),
        0.6,
        CoefficientTruncationMode::Flat(0.0),
        Some(&fut),
        None,
        None,
        DoomMode::Dooming,
        TruncationModeGz::NoTruncation,
        crate::trig::EvolutionMode::Unitary,
    );
    let mut all = SpinOrbitalBitString::<1>::empty();
    for g in &fut {
        all = all.or(g.lower.resized()).or(g.upper.resized());
    }
    let doomed = |op: &GzString<1>| op.has_g() && !op.g_lower.or(op.g_upper).andnot(all).is_empty();

    let mut expect: Vec<(GzString<1>, f64)> = t_new
        .iter()
        .filter(|(op, _)| !doomed(op))
        .map(|(o, c)| (*o, *c))
        .collect();
    let mut got: Vec<(GzString<1>, f64)> = t_all.iter().map(|(o, c)| (*o, *c)).collect();
    let key = |x: &(GzString<1>, f64)| (x.0.g_lower.0, x.0.g_upper.0, x.0.z.0.0, x.0.g_sign);
    expect.sort_by_key(key);
    got.sort_by_key(key);

    assert!(
        t_all.n_ops() < t_new.n_ops(),
        "the sweep must remove standing doomed terms that Dooming keeps \
             (all={} new={})",
        t_all.n_ops(),
        t_new.n_ops()
    );
    assert_eq!(
        expect.len(),
        got.len(),
        "Dooming term count must be Dooming minus doomed"
    );
    for (e, g) in expect.iter().zip(got.iter()) {
        assert_eq!(
            e.0, g.0,
            "Dooming must keep exactly the undoomed Dooming operators"
        );
        assert!(
            (e.1 - g.1).abs() < 1e-12,
            "the sweep must not touch coefficients"
        );
    }
}

/// Check dooming preserves the hf energy.
#[test]
fn dooming_preserves_the_hf_energy() {
    let mo_occ = vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let steps: [(Vec<i64>, Vec<i64>); 2] = [(vec![0, 1], vec![4, 5]), (vec![2], vec![6])];
    let futures: [Vec<GOperator<SpinOrbitalBitString<1>>>; 2] = [
        // G(-1)_{{2}}^{{6}}
        vec![GOperator {
            sign: -1,
            lower: SpinOrbitalBitString::<1>::from_indices(&[2]),
            upper: SpinOrbitalBitString::<1>::from_indices(&[6]),
        }],
        vec![],
    ];

    let mut e = Vec::new();
    for doom in [DoomMode::Off, DoomMode::Dooming, DoomMode::Dooming] {
        let mut t = sample_terms();
        for (i, (lo, up)) in steps.iter().enumerate() {
            let fgr: Option<&[GOperator<SpinOrbitalBitString<1>>]> = Some(&futures[i]);
            t = crate::basis::gz::numeric::propagate_terms_through_exc(
                t,
                (crate::operator::Operator::new(true, -1, (lo).to_vec(), (up).to_vec()))
                    .to_g_operator(),
                0.37 + 0.11 * i as f64,
                CoefficientTruncationMode::Flat(0.0),
                fgr,
                None,
                None,
                doom,
                TruncationModeGz::NoTruncation,
                crate::trig::EvolutionMode::Unitary,
            );
        }
        e.push((
            crate::basis::gz::energy::numeric_hf_energy_gz(&t, &mo_occ, 0.0),
            t.n_ops(),
        ));
    }
    let (never, all) = (e[0], e[1]);
    assert!(
        all.1 < never.1,
        "the post-step sweep must remove terms Dooming keeps (n_ops {} vs {})",
        all.1,
        never.1
    );

    for (name, got) in [("Dooming", all.0)] {
        assert!(
            (never.0 - got).abs() < 1e-12,
            "doom must be energy-neutral: Off={} {name}={got}",
            never.0
        );
    }
}

/// Check joint collapses onto the majorana histogram.
#[test]
fn joint_collapses_onto_the_majorana_histogram() {
    let t = sample_terms();
    let st = terms_stats_gz(&t, false);
    let j = weight_joint_gz(&t);
    assert_eq!(j.n_g, NSO + 1);
    assert_eq!(j.n_z, NSO + 1);

    let mut c = vec![0u64; st.w_count.len()];
    let mut s = vec![0.0f64; st.w_sq.len()];
    let mut a = vec![0.0f64; st.w_abs.len()];
    for g in 0..j.n_g {
        for z in 0..j.n_z {
            let i = g * j.n_z + z;
            if j.count[i] == 0 {
                continue;
            }
            let b = g + 2 * z;
            c[b] += j.count[i];
            s[b] += j.sq[i];
            a[b] += j.abs[i];
        }
    }
    assert_eq!(c, st.w_count, "collapsed joint counts must equal w_count");
    for b in 0..s.len() {
        assert!(
            (s[b] - st.w_sq[b]).abs() < 1e-12,
            "w_sq mismatch in bucket {b}"
        );
        assert!(
            (a[b] - st.w_abs[b]).abs() < 1e-12,
            "w_abs mismatch in bucket {b}"
        );
    }
    assert_eq!(j.count.iter().sum::<u64>() as usize, st.n_terms);
    assert!((j.sq.iter().sum::<f64>() - st.hs_norm2).abs() < 1e-12);
}

/// Check joint marginals land on the expected cells.
#[test]
fn joint_marginals_land_on_the_expected_cells() {
    let t = sample_terms();
    let j = weight_joint_gz(&t);
    let at = |g: usize, z: usize| j.count[g * j.n_z + z];
    assert_eq!(at(0, 0), 1, "identity");
    assert_eq!(at(0, 1), 1, "Z^{{1}}");
    assert_eq!(at(0, 2), 1, "Z^{{0,3}}");
    assert_eq!(at(2, 0), 1, "G(-1)_1^5");
    assert_eq!(at(2, 1), 2, "both signs of G_0^4 Z^{{2}} share this cell");
    assert_eq!(at(4, 1), 1, "rank-2 G");
    let n: u64 = j.count.iter().sum();
    let g_marg: Vec<u64> = (0..j.n_g)
        .map(|g| (0..j.n_z).map(|z| at(g, z)).sum())
        .collect();
    let z_marg: Vec<u64> = (0..j.n_z)
        .map(|z| (0..j.n_g).map(|g| at(g, z)).sum())
        .collect();
    assert_eq!(g_marg.iter().sum::<u64>(), n);
    assert_eq!(z_marg.iter().sum::<u64>(), n);
    assert_eq!(g_marg[0], 3, "three G-less terms");
    assert_eq!(z_marg[0], 2, "two z-less terms");
}

/// Pins the histogram bound at its boundary rather than trusting the derivation. A pure `Z^r` over
/// every spin orbital has `majorana_weight = 2*n_so`, the largest value reachable.
#[test]
fn max_weight_lands_in_the_last_bucket() {
    let all: Vec<i64> = (0..NSO as i64).collect();
    let mut t = NumericTermsGz::<f64, 1>::empty(NSO);
    t.insert_or_add(mk(&[], &[], &all, 1), 1.0);
    let st = terms_stats_gz(&t, false);
    assert_eq!(st.w_count.len(), 2 * NSO + 1);
    assert_eq!(
        st.w_count[2 * NSO],
        1,
        "top bucket must hold the all-z term"
    );
    assert!((st.hs_norm2 - 1.0).abs() < 1e-15, "a unit Z^r has norm 1");
}

/// Every other test runs on `f64` coefficients. `norm_sqr` and `mul_prefactor` differ meaningfully
/// for the complex variant, so conservation is pinned there too.
#[test]
fn norm_is_conserved_for_complex_coefficients() {
    use num_complex::Complex;
    let mut t = NumericTermsGz::<Complex<f64>, 1>::empty(NSO);
    t.insert_or_add(mk(&[], &[], &[1], 1), Complex::new(0.75, -0.4));
    t.insert_or_add(mk(&[0], &[4], &[2], 1), Complex::new(-0.3, 0.9));
    t.insert_or_add(mk(&[1], &[5], &[], -1), Complex::new(0.55, 0.15));
    let n0 = terms_stats_gz(&t, false).hs_norm2;
    for (lower, upper) in [
        (vec![0i64, 1], vec![4i64, 5]),
        (vec![2i64, 3], vec![6i64, 7]),
    ] {
        let next = crate::basis::gz::numeric::propagate_terms_through_exc(
            t,
            (crate::operator::Operator::new(true, -1, (&lower).to_vec(), (&upper).to_vec()))
                .to_g_operator(),
            0.9,
            CoefficientTruncationMode::Flat(0.0),
            None,
            None,
            None,
            DoomMode::Off,
            TruncationModeGz::NoTruncation,
            crate::trig::EvolutionMode::Unitary,
        );
        t = next;
        let n = terms_stats_gz(&t, false).hs_norm2;
        assert!(
            (n - n0).abs() < 1e-10 * n0,
            "complex norm drifted {n0} -> {n}"
        );
    }
}

/// Check counts are consistent.
#[test]
fn counts_are_consistent() {
    let t = sample_terms();
    let st = terms_stats_gz(&t, true);
    assert_eq!(st.n_terms, t.n_ops());
    assert!(st.n_distinct_g >= 1 && st.n_distinct_g <= st.n_terms);
    assert!(st.n_distinct_z >= 1 && st.n_distinct_z <= st.n_terms);
    assert_eq!(st.n_distinct_g, 5);
    assert_eq!(st.n_distinct_z, 5);
    let total: u64 = st.w_count.iter().sum();
    assert_eq!(total as usize, st.n_terms);
    for (op, _) in t.iter() {
        assert!(st.w_count[op.majorana_weight() as usize] > 0);
    }
}

/// End to end: the paired G-less exception keeps a strict superset of what plain weight truncation keeps, the extras
/// are *exactly* the G-less terms above the threshold, and the terms both modes keep carry identical
/// coefficients.
#[test]
fn paired_exception_adds_exactly_the_g_less_terms() {
    use std::collections::HashMap;
    let base = sample_terms();
    let (lower, upper) = (vec![0i64, 1], vec![4i64, 5]);
    let run = |t: TruncationModeGz| {
        let out = crate::basis::gz::numeric::propagate_terms_through_exc(
            base.clone(),
            (crate::operator::Operator::new(true, -1, (&lower).to_vec(), (&upper).to_vec()))
                .to_g_operator(),
            0.6,
            CoefficientTruncationMode::Flat(0.0),
            None,
            None,
            None,
            DoomMode::Off,
            t,
            crate::trig::EvolutionMode::Unitary,
        );
        out.iter()
            .map(|(op, c)| (*op, *c))
            .collect::<HashMap<_, _>>()
    };
    const WEIGHT_THRESHOLD: u32 = 4;
    let plain = run(TruncationModeGz::MajoranaWeight(WEIGHT_THRESHOLD));
    let paired = run(TruncationModeGz::MajoranaWeightPaired(WEIGHT_THRESHOLD));

    assert!(
        paired.len() > plain.len(),
        "the G-less exception must change the result on these terms: {} vs {}",
        paired.len(),
        plain.len()
    );
    for (op, c) in &plain {
        let p = paired.get(op).unwrap_or_else(|| {
            panic!("paired truncated a term that plain weight truncation kept: {op:?}")
        });
        assert!(
            (p - c).abs() < 1e-12,
            "coefficient drifted for {op:?}: {c} vs {p}"
        );
    }
    for op in paired.keys() {
        if plain.contains_key(op) {
            continue;
        }
        assert!(!op.has_g(), "extra term is not G-less: {op:?}");
        assert!(
            op.majorana_weight() > WEIGHT_THRESHOLD,
            "extra term is at or below the weight threshold, so the plain mode should have kept it: {op:?}"
        );
    }
}
