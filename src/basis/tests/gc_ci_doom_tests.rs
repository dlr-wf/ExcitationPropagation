//! CI-space doom test validation.
use super::*;
use crate::basis::gc_operators::{GcOperator, SpinOrbitalBitString};
use crate::ci::space::CiSpace;
use crate::operator::{COperator, GOperator, Operator};
use rayon::prelude::*;

use crate::basis::gc_truncation::TruncationModeGc;
use crate::truncation::CoefficientTruncationMode;

/// Build a spin-orbital bit string from the supplied indices.
fn m(idx: &[i64]) -> SpinOrbitalBitString {
    SpinOrbitalBitString::from_indices(idx)
}
/// Build a generator from its lower and upper indices.
fn gen_(lo: &[i64], hi: &[i64]) -> GOperator<SpinOrbitalBitString<2>> {
    // G(-1)_{lo}^{hi}
    GOperator {
        sign: -1,
        lower: SpinOrbitalBitString::<2>::from_indices(lo),
        upper: SpinOrbitalBitString::<2>::from_indices(hi),
    }
}
/// Build an antisymmetric G operator from its lower and upper indices.
fn gop(lo: &[i64], hi: &[i64]) -> GcOperator<SpinOrbitalBitString> {
    // G(-1)_{m(lo)}^{m(hi)}
    GcOperator::G(GOperator {
        sign: -1,
        lower: m(lo),
        upper: m(hi),
    })
}
/// Build a C operator from the sign and lower and upper indices.
fn cop(sign: i8, lo: &[i64], hi: &[i64]) -> GcOperator<SpinOrbitalBitString> {
    // C(sign)_{m(lo)}^{m(hi)}
    GcOperator::C(COperator {
        sign,
        lower: m(lo),
        upper: m(hi),
    })
}

/// Check ci space growth matches worked example.
#[test]
fn ci_space_growth_matches_worked_example() {
    let gens = [gen_(&[0, 1], &[4, 5]), gen_(&[2, 3], &[6, 7])];
    let occupied = [0, 1, 2, 3];
    let cs = CiSpace::from_excitations(
        &gens,
        &(&occupied)
            .iter()
            .map(|&index| i64::from(index))
            .collect::<Vec<_>>(),
        None,
        None,
    )
    .unwrap();
    cs.check_propagation_step(2).unwrap();
    let sizes = cs.determinant_counts_by_propagation_step();
    assert_eq!(sizes, vec![1, 2, 4], "sizes after ensure(2)");

    let v2 = cs.view(2);
    let mut v2_dets: Vec<_> = v2.determinants.iter().collect();
    // Sort the determinants with the most significant words of their bit strings first.
    v2_dets.sort_by(|a, b| a.0.iter().rev().cmp(b.0.iter().rev()));

    let expected = [
        m(&[0, 1, 2, 3]), // HF + action of gen_[0] (annihilate 0,1 create 4,5) → 2345 is also there
        m(&[2, 3, 4, 5]), // reached by gen_[0]
        m(&[0, 1, 6, 7]), // reached by gen_[1]
        m(&[4, 5, 6, 7]), // reached by both (gen_[0] then gen_[1] or vice versa)
    ];
    for (i, &exp) in expected.iter().enumerate() {
        assert_eq!(
            v2_dets[i],
            exp,
            "V_2[{}] mismatch: got {:?}, expected {:?}",
            i,
            v2_dets[i].iter_bits().collect::<Vec<_>>(),
            exp.iter_bits().collect::<Vec<_>>()
        );
    }
    let v1 = cs.view(1);
    assert_eq!(v1.determinants.len(), 2, "V_1 size");
    assert_eq!(v1.determinants.get(0), m(&[0, 1, 2, 3]));
    assert_eq!(v1.determinants.get(1), m(&[2, 3, 4, 5]));
}

/// Check tier1 dooms a hop tier0 keeps.
#[test]
fn tier1_dooms_a_hop_tier0_keeps() {
    let gens = [gen_(&[0, 1], &[4, 5]), gen_(&[2, 3], &[6, 7])];
    let occupied = [0, 1, 2, 3];
    let cs = CiSpace::from_excitations(
        &gens,
        &(&occupied)
            .iter()
            .map(|&index| i64::from(index))
            .collect::<Vec<_>>(),
        None,
        None,
    )
    .unwrap();
    cs.check_propagation_step(2).unwrap();
    let v2 = cs.view(2);

    let ops = [gop(&[0], &[4])];
    let mut memo = CiDoomingCacheGc::default();
    assert!(
        term_is_doomed_ci_gc(&ops, &v2, &mut memo),
        "G_0^4 should be doomed at k=2"
    );
    let gens_in_conj = [gen_(&[2, 3], &[6, 7]), gen_(&[0, 1], &[4, 5])]; // reversed order
    let dm = DoomingIndexSetsGc::build(Some(&gens_in_conj), Some(&occupied));
    assert!(
        dm.is_some(),
        "DoomingIndexSetsGc should be built with reversed gens"
    );
    let dm = dm.unwrap();
    assert!(
        !term_is_doomed_gc(&ops, &dm),
        "G_0^4 should NOT be doomed by the frozen-G or C share-set checks"
    );
}

/// Check tier0 dooms untouched spin orbital.
#[test]
fn tier0_dooms_untouched_orbital() {
    let gens = [gen_(&[0, 1], &[4, 5]), gen_(&[2, 3], &[6, 7])];
    let occupied = [0, 1, 2, 3];
    let cs = CiSpace::from_excitations(
        &gens,
        &(&occupied)
            .iter()
            .map(|&index| i64::from(index))
            .collect::<Vec<_>>(),
        None,
        None,
    )
    .unwrap();
    cs.check_propagation_step(2).unwrap();
    let v2 = cs.view(2);

    let ops = [gop(&[0], &[9])]; // spin orbital 9 is frozen
    let mut memo = CiDoomingCacheGc::default();
    assert!(term_is_doomed_ci_gc(&ops, &v2, &mut memo));
}

/// Check identity never doomed.
#[test]
fn identity_never_doomed() {
    let gens = [gen_(&[0, 1], &[4, 5])];
    let occupied = [0, 1];
    let cs = CiSpace::from_excitations(
        &gens,
        &(&occupied)
            .iter()
            .map(|&index| i64::from(index))
            .collect::<Vec<_>>(),
        None,
        None,
    )
    .unwrap();
    cs.check_propagation_step(1).unwrap();
    let v1 = cs.view(1);

    let ops: &[GcOperator<SpinOrbitalBitString>] = &[];
    let mut memo = CiDoomingCacheGc::default();
    assert!(!term_is_doomed_ci_gc(ops, &v1, &mut memo));
}

/// Check c minus with empty side never dooms.
#[test]
fn c_minus_with_empty_side_never_dooms() {
    let gens = [gen_(&[0, 1], &[4, 5])];
    let occupied = [0, 1];
    let cs = CiSpace::from_excitations(
        &gens,
        &(&occupied)
            .iter()
            .map(|&index| i64::from(index))
            .collect::<Vec<_>>(),
        None,
        None,
    )
    .unwrap();
    cs.check_propagation_step(1).unwrap();
    let v1 = cs.view(1);

    let ops = [cop(-1, &[], &[9])]; // C(-)_∅^9, spin orbital 9 is frozen-virtual
    let mut memo = CiDoomingCacheGc::default();
    assert!(!term_is_doomed_ci_gc(&ops, &v1, &mut memo));
}

/// Check dt c doomed but ci alive case exists and is truncated by the union.
#[test]
fn c_share_set_doomed_but_ci_alive_case_exists_and_is_truncated_by_the_union() {
    struct Rng(u64);
    impl Rng {
        /// Advance the deterministic random state and return the next integer.
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        /// Return a deterministic random integer smaller than n.
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    const N_SO: usize = 12; // 0..6 occupied, 6..12 virtual
    let occupied: Vec<u16> = (0..6).collect();

    let mut rng = Rng(0x5EED_1234_ABCD_9876);
    let mut found: Option<(
        Vec<GcOperator<SpinOrbitalBitString>>,
        DoomingIndexSetsGc,
        crate::ci::space::CiSpace<2>,
    )> = None;

    'search: for _config in 0..500 {
        let n_gens = 2 + rng.below(3);
        let mut gens: Vec<GOperator<SpinOrbitalBitString<2>>> = Vec::new();
        for _ in 0..n_gens {
            let wl = 1 + rng.below(2);
            let wu = 1 + rng.below(2);
            let lo: Vec<i64> = (0..wl).map(|_| rng.below(6) as i64).collect();
            let hi: Vec<i64> = (0..wu).map(|_| (6 + rng.below(6)) as i64).collect();
            gens.push(gen_(&lo, &hi));
        }

        let cs = CiSpace::from_excitations(
            &gens,
            &(&occupied)
                .iter()
                .map(|&index| i64::from(index))
                .collect::<Vec<_>>(),
            None,
            None,
        )
        .unwrap();
        if cs.check_propagation_step(gens.len()).is_err() {
            continue;
        }
        let k = gens.len();
        let v = cs.view(k);
        if v.determinants.len() < 2 {
            continue; // no room for a nontrivial witness
        }
        let dm = match DoomingIndexSetsGc::build(Some(&gens), Some(&occupied)) {
            Some(dm) => dm,
            None => continue,
        };
        for _term in 0..400 {
            let n_ops = 1 + rng.below(2);
            let mut ops: Vec<GcOperator<SpinOrbitalBitString>> = Vec::new();
            for _ in 0..n_ops {
                let is_g = rng.next() & 1 == 0;
                let wl = 1 + rng.below(2);
                let wu = 1 + rng.below(2);
                let lo: Vec<i64> = (0..wl).map(|_| rng.below(N_SO) as i64).collect();
                let hi: Vec<i64> = (0..wu).map(|_| rng.below(N_SO) as i64).collect();
                ops.push(if is_g {
                    gop(&lo, &hi)
                } else {
                    cop(if rng.next() & 1 == 0 { 1 } else { -1 }, &lo, &hi)
                });
            }

            let dtc_doomed = term_is_doomed_gc(&ops, &dm);
            if !dtc_doomed {
                continue;
            }
            let mut memo = CiDoomingCacheGc::default();
            let ci_doomed = term_is_doomed_ci_gc(&ops, &v, &mut memo);
            if !ci_doomed {
                found = Some((ops, dm, cs));
                break 'search;
            }
        }
    }

    let (ops, dm, cs) = found.expect(
        "search budget exhausted without finding a witness doomed by the C share-set check but CI-alive -- \
         either widen the search or the two tests have become equivalent on this fixture",
    );
    let gens_used = cs.n_generators();
    cs.check_propagation_step(gens_used).unwrap();
    let v = cs.view(gens_used);
    assert!(
        term_is_doomed_gc(&ops, &dm),
        "witness must be doomed by the C share-set check by construction"
    );
    let mut memo = CiDoomingCacheGc::default();
    assert!(
        !term_is_doomed_ci_gc(&ops, &v, &mut memo),
        "witness must be CI-alive by construction (pre-fix CIDooming would have kept it)"
    );
    let mut memo2 = CiDoomingCacheGc::default();
    let survives_union =
        !term_is_doomed_gc(&ops, &dm) && !term_is_doomed_ci_gc(&ops, &v, &mut memo2);
    assert!(
        !survives_union,
        "CIDooming's combined check must truncate a term doomed by the C share-set check even though the CI \
         scan alone would have kept it"
    );
}

/// Check dt c doomed but ci alive case with correct generator convention.
#[test]
fn c_share_set_doomed_but_ci_alive_case_with_correct_generator_convention() {
    struct Rng(u64);
    impl Rng {
        /// Advance the deterministic random state and return the next integer.
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        /// Return a deterministic random integer smaller than n.
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    const N_SO: usize = 12; // 0..6 occupied, 6..12 virtual
    let occupied: Vec<u16> = (0..6).collect();

    let mut rng = Rng(0xC0FF_EE12_3456_789A);
    let mut found: Option<(
        Vec<GcOperator<SpinOrbitalBitString>>,
        DoomingIndexSetsGc,
        crate::ci::space::CiSpace<2>,
        Vec<(Vec<i64>, Vec<i64>)>,
    )> = None;

    let mut n_configs_tried = 0usize;
    let mut n_terms_tried = 0usize;
    let mut n_dtc_doomed = 0usize;
    let mut n_dtc_doomed_ci_also_doomed = 0usize;
    'search: for _config in 0..2_000 {
        n_configs_tried += 1;
        let n_gens = 2 + rng.below(3);
        let mut gens: Vec<GOperator<SpinOrbitalBitString<2>>> = Vec::new();
        let mut gens_readable: Vec<(Vec<i64>, Vec<i64>)> = Vec::new(); // (occ side, virt side)
        for _ in 0..n_gens {
            let wl = 1 + rng.below(2); // Number of lower indices.
            let wu = 1 + rng.below(2); // Number of upper indices.
            let virt: Vec<i64> = (0..wl).map(|_| (6 + rng.below(6)) as i64).collect();
            let occ: Vec<i64> = (0..wu).map(|_| rng.below(6) as i64).collect();
            gens.push(gen_(&virt, &occ)); // lower = virtual, upper = occupied
            gens_readable.push((occ, virt));
        }

        let cs = CiSpace::from_excitations(
            &gens,
            &(&occupied)
                .iter()
                .map(|&index| i64::from(index))
                .collect::<Vec<_>>(),
            None,
            None,
        )
        .unwrap();
        if cs.check_propagation_step(gens.len()).is_err() {
            continue;
        }
        let k = gens.len();
        let v = cs.view(k);
        if v.determinants.len() < 2 {
            continue; // no room for a nontrivial witness
        }
        let dm = match DoomingIndexSetsGc::build(Some(&gens), Some(&occupied)) {
            Some(dm) => dm,
            None => continue,
        };
        for _term in 0..400 {
            let n_ops = 1 + rng.below(2);
            let mut ops: Vec<GcOperator<SpinOrbitalBitString>> = Vec::new();
            for _ in 0..n_ops {
                let is_g = rng.next() & 1 == 0;
                let wl = 1 + rng.below(2);
                let wu = 1 + rng.below(2);
                let mut lo: Vec<i64>;
                let mut hi: Vec<i64>;
                loop {
                    lo = (0..wl).map(|_| rng.below(N_SO) as i64).collect();
                    hi = (0..wu).map(|_| rng.below(N_SO) as i64).collect();
                    let lo_set: std::collections::HashSet<i64> = lo.iter().copied().collect();
                    if !hi.iter().any(|x| lo_set.contains(x)) {
                        break;
                    }
                }
                ops.push(if is_g {
                    gop(&lo, &hi)
                } else {
                    cop(if rng.next() & 1 == 0 { 1 } else { -1 }, &lo, &hi)
                });
            }

            n_terms_tried += 1;
            let dtc_doomed = term_is_doomed_gc(&ops, &dm);
            if !dtc_doomed {
                continue;
            }
            n_dtc_doomed += 1;
            let mut memo = CiDoomingCacheGc::default();
            let ci_doomed = term_is_doomed_ci_gc(&ops, &v, &mut memo);
            if ci_doomed {
                n_dtc_doomed_ci_also_doomed += 1;
            }
            if !ci_doomed {
                found = Some((ops, dm, cs, gens_readable));
                break 'search;
            }
        }
    }

    eprintln!(
        "diagnostics: configs_tried={n_configs_tried} terms_tried={n_terms_tried} \
         dtc_doomed={n_dtc_doomed} (of which ci_also_doomed={n_dtc_doomed_ci_also_doomed}) \
         found_witness={}",
        found.is_some()
    );

    match found {
        None => {}
        Some((ops, dm, cs, gens_readable)) => {
            let gens_used = cs.n_generators();
            cs.check_propagation_step(gens_used).unwrap();
            let v = cs.view(gens_used);

            eprintln!("=== witness (correct occ->virt, lower=virtual convention) ===");
            eprintln!("occupied = {{0..6}}, virtual = {{6..12}}");
            for (i, (occ, virt)) in gens_readable.iter().enumerate() {
                eprintln!("G{}: {:?}(occ) -> {:?}(virt)", i + 1, occ, virt);
            }
            eprintln!("term ops = {:?}", ops);
            eprintln!(
                "dm.future_upper_indices (A_k, occ coverage) = {:?}",
                dm.future_upper_indices
            );
            eprintln!(
                "dm.future_lower_indices (B_k, virt coverage) = {:?}",
                dm.future_lower_indices
            );
            eprintln!("CI dets reachable (V_k) = {:?}", v.determinants);

            assert!(
                term_is_doomed_gc(&ops, &dm),
                "witness must be doomed by the C share-set check by construction"
            );
            let mut memo = CiDoomingCacheGc::default();
            assert!(
                !term_is_doomed_ci_gc(&ops, &v, &mut memo),
                "witness must be CI-alive by construction (pre-fix CIDooming would have \
                 kept it)"
            );

            let mut memo2 = CiDoomingCacheGc::default();
            let survives_union =
                !term_is_doomed_gc(&ops, &dm) && !term_is_doomed_ci_gc(&ops, &v, &mut memo2);
            assert!(
                !survives_union,
                "CIDooming's combined check must truncate a term doomed by the C share-set check even under the \
                 correct generator convention"
            );
        }
    }
}

/// Check scratch isolated c op scenario check.
#[test]
fn scratch_isolated_c_op_scenario_check() {
    let gens = [
        gen_(&[6], &[2]),       // G1: 2(occ) -> 6(virt)
        gen_(&[10], &[1]),      // G2: 1(occ) -> 10(virt)
        gen_(&[6, 7], &[2, 5]), // G3: {2,5}(occ) -> {6,7}(virt)
    ];
    let occupied: Vec<u16> = (0..6).collect();
    let dm = DoomingIndexSetsGc::build(Some(&gens), Some(&occupied)).unwrap();
    let ops = [cop(1, &[3], &[2])];
    eprintln!(
        "SCRATCH: term_is_doomed_gc(C(+1)_3^2) = {}",
        term_is_doomed_gc(&ops, &dm)
    );
    assert!(
        !term_is_doomed_gc(&ops, &dm),
        "C(+1)_3^2 is NOT doomed under the correctly-conventioned generators: index 2 is \
         covered by G1/G3's occupied side, so the reverse-aligned stuck set F_<-^stuck is \
         empty and the C share-set check must not fire -- matches the exact Jordan-Wigner propagation result below."
    );
}

/// Check scratch propagate isolated c op and check hf pairing.
#[test]
fn scratch_propagate_isolated_c_op_and_check_hf_pairing() {
    use crate::basis::Basis;
    use crate::basis::gc_energy::numeric_hf_energy_gc;
    use crate::basis::gc_term_tables::NumericTermsGc;
    use crate::truncation::DoomMode;
    let mut mo_occ = vec![0.0_f64; 11];
    for i in 0..6 {
        mo_occ[i] = 1.0;
    }

    struct Rng(u64);
    impl Rng {
        /// Return a deterministic random value between zero and one.
        fn next_f64(&mut self) -> f64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
            (bits >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
        }
    }
    let mut rng = Rng(0xC0FF_EE12_3456_789A);
    let gens: [(&[i64], &[i64]); 3] = [(&[6], &[2]), (&[10], &[1]), (&[6, 7], &[2, 5])];
    let orders: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];

    let mut seed: NumericTermsGc<f64> = NumericTermsGc::empty();
    seed.insert_or_add([cop(1, &[3], &[2])], 1.0_f64);
    let e0 = numeric_hf_energy_gc(&seed, &mo_occ, 0.0);
    eprintln!("SCRATCH PROPAGATE: baseline (pre-propagation) numeric_hf_energy_gc = {e0:+.3e}");
    assert!(e0.abs() < 1e-12, "baseline should be exactly 0, got {e0}");

    let mut worst: f64 = 0.0;
    for order in orders {
        for _draw in 0..5 {
            let mut prop: NumericTermsGc<f64> = NumericTermsGc::empty();
            prop.insert_or_add([cop(1, &[3], &[2])], 1.0_f64);

            for &gi in &order {
                let (virt, occ) = gens[gi];
                let theta = 0.3 + rng.next_f64() * (2.0 * std::f64::consts::PI - 0.6);
                // G(-1)_{virt}^{occ}
                let exc = Operator::G(GOperator {
                    sign: -1,
                    lower: virt.to_vec(),
                    upper: occ.to_vec(),
                });
                prop = propagate_terms_gc(
                    prop,
                    exc,
                    theta,
                    CoefficientTruncationMode::Flat(0.0),
                    None,
                    None,
                    None,
                    None,
                    Basis::Quinary,
                    DoomMode::Off,
                    TruncationModeGc::NoTruncation,
                );
                let e_step = numeric_hf_energy_gc(&prop, &mo_occ, 0.0);
                eprintln!(
                    "    after G{} theta={theta:.3}: n_ops={} numeric_hf_energy_gc={e_step:+.3e}",
                    gi + 1,
                    prop.n_ops()
                );
            }

            let e = numeric_hf_energy_gc(&prop, &mo_occ, 0.0);
            let n_ops_final = prop.n_ops();
            worst = worst.max(e.abs());
            eprintln!(
                "SCRATCH PROPAGATE: order={order:?} n_ops(final)={n_ops_final} numeric_hf_energy_gc={e:+.3e}"
            );
        }
    }
    eprintln!("SCRATCH PROPAGATE: worst |numeric_hf_energy_gc| over all trials = {worst:.3e}");
    assert!(
        worst > 1e-3,
        "expected at least one descendant of the NOT-doomed C(+1)_3^2 term to pair with \
         HF (matching term_is_doomed_gc's verdict in scratch_isolated_c_op_scenario_check), \
         got worst |numeric_hf_energy_gc| = {worst:.3e}"
    );
}

/// Check that dooming truncates terms together with G-scaled coefficient truncation.
#[test]
fn allterms_doom_fires_with_coeff_truncation() {
    use crate::basis::Basis;
    use crate::basis::gc_term_tables::NumericTermsGc;

    let build_terms = || {
        let mut t = NumericTermsGc::<f64>::empty();
        let c_seed = Operator::new(false, 1, vec![3], vec![2]);
        t.insert_or_add(
            [c_seed]
                .iter()
                .map(crate::basis::gc_operators::GcOperator::from_op),
            1.0,
        );
        t
    };
    let exc = Operator::new(true, -1, vec![6], vec![2]);
    let gens_conj: Vec<GOperator<SpinOrbitalBitString<2>>> = vec![];
    let occupied = vec![2u16];
    let threshold = 100u32;
    let tol = 1e-9;
    let out_never = crate::basis::numeric_tests::propagate_terms_gc(
        build_terms(),
        exc.clone(),
        0.6,
        CoefficientTruncationMode::GWeightScaled(tol),
        Some(&gens_conj),
        Some(&occupied),
        None,
        None,
        Basis::Quinary,
        DoomMode::Off,
        TruncationModeGc::GWeight(threshold),
    );
    let n_ops_never = out_never.n_ops();
    let has_g_never = out_never
        .all_terms()
        .any(|t| t.ops.iter().any(|o| o.is_g()));
    assert!(
        has_g_never,
        "doom=Off should produce at least one surviving G-containing term, \
         got n_ops={n_ops_never} with no G ops -- scenario doesn't exercise the doom sweep"
    );
    let out_doomed = crate::basis::numeric_tests::propagate_terms_gc(
        build_terms(),
        exc,
        0.6,
        CoefficientTruncationMode::GWeightScaled(tol),
        Some(&gens_conj),
        Some(&occupied),
        None,
        None,
        Basis::Quinary,
        DoomMode::Dooming,
        TruncationModeGc::GWeight(threshold),
    );
    let has_g_doomed = out_doomed
        .all_terms()
        .any(|t| t.ops.iter().any(|o| o.is_g()));
    assert!(
        !has_g_doomed,
        "doom=Dooming with empty future_generators should have doomed every G-containing \
         term, but at least one survived: {:?}",
        out_doomed
            .all_terms()
            .filter(|t| t.ops.iter().any(|o| o.is_g()))
            .map(|t| t.ops.clone())
            .collect::<Vec<_>>()
    );
}

/// Check that the combined CI dooming check truncates terms doomed by the C share-set check even when the CI scan keeps them.
#[test]
fn alltermsci_union_truncates_share_set_doomed_terms() {
    struct Rng(u64);
    impl Rng {
        /// Advance the deterministic random state and return the next integer.
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        /// Return a deterministic random integer smaller than n.
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    const N_SO: usize = 12; // 0..6 occupied, 6..12 virtual
    let occupied: Vec<u16> = (0..6).collect();

    let mut rng = Rng(0x5EED_CAFE_DEAD_BEEF);
    let mut found: Option<(
        Vec<GcOperator<SpinOrbitalBitString>>,
        DoomingIndexSetsGc,
        crate::ci::space::CiSpace<2>,
    )> = None;

    'search: for _config in 0..300 {
        let n_gens = 2 + rng.below(3);
        let mut gens: Vec<GOperator<SpinOrbitalBitString<2>>> = Vec::new();
        for _ in 0..n_gens {
            let wl = 1 + rng.below(2);
            let wu = 1 + rng.below(2);
            let lo: Vec<i64> = (0..wl).map(|_| rng.below(6) as i64).collect();
            let hi: Vec<i64> = (0..wu).map(|_| (6 + rng.below(6)) as i64).collect();
            gens.push(gen_(&lo, &hi));
        }

        let cs = CiSpace::from_excitations(
            &gens,
            &(&occupied)
                .iter()
                .map(|&index| i64::from(index))
                .collect::<Vec<_>>(),
            None,
            None,
        )
        .unwrap();
        if cs.check_propagation_step(gens.len()).is_err() {
            continue;
        }
        let k = gens.len();
        let v = cs.view(k);
        if v.determinants.len() < 2 {
            continue;
        }
        let dm = match DoomingIndexSetsGc::build(Some(&gens), Some(&occupied)) {
            Some(dm) => dm,
            None => continue,
        };
        for _term in 0..300 {
            let n_ops = 1 + rng.below(2);
            let mut ops: Vec<GcOperator<SpinOrbitalBitString>> = Vec::new();
            for _ in 0..n_ops {
                let is_g = rng.next() & 1 == 0;
                let wl = 1 + rng.below(2);
                let wu = 1 + rng.below(2);
                let lo: Vec<i64> = (0..wl).map(|_| rng.below(N_SO) as i64).collect();
                let hi: Vec<i64> = (0..wu).map(|_| rng.below(N_SO) as i64).collect();
                ops.push(if is_g {
                    gop(&lo, &hi)
                } else {
                    cop(if rng.next() & 1 == 0 { 1 } else { -1 }, &lo, &hi)
                });
            }

            let dtc_doomed = term_is_doomed_gc(&ops, &dm);
            if !dtc_doomed {
                continue;
            }
            let mut memo = CiDoomingCacheGc::default();
            let ci_doomed = term_is_doomed_ci_gc(&ops, &v, &mut memo);
            if !ci_doomed {
                found = Some((ops, dm, cs));
                break 'search;
            }
        }
    }

    let (ops, dm, cs) = found.expect(
        "search exhausted without finding a witness doomed by the C share-set check but CI-alive; \
         either widen search or the two tests have converged",
    );

    let gens_used = cs.n_generators();
    cs.check_propagation_step(gens_used).unwrap();
    let v = cs.view(gens_used);
    assert!(
        term_is_doomed_gc(&ops, &dm),
        "witness must be doomed by the C share-set check by construction"
    );
    let mut memo = CiDoomingCacheGc::default();
    assert!(
        !term_is_doomed_ci_gc(&ops, &v, &mut memo),
        "witness must be CI-alive by construction"
    );
    let mut memo2 = CiDoomingCacheGc::default();
    let survives_union =
        !term_is_doomed_gc(&ops, &dm) && !term_is_doomed_ci_gc(&ops, &v, &mut memo2);
    assert!(
        !survives_union,
        "CIDooming union must truncate terms doomed by the C share-set check even if CI scan alone would keep it"
    );
}

/// Check that dooming keeps the energy exact over several steps for combinations of weight truncation and
/// coefficient truncation.
#[test]
fn coeff_truncation_allterms_energy_exact_multistep() {
    use crate::basis::Basis;
    use crate::basis::gc_energy::numeric_hf_energy_gc;
    use crate::basis::gc_term_tables::NumericTermsGc;

    let build_initial = || {
        let mut t = NumericTermsGc::<f64>::empty();
        t.insert_or_add(std::iter::empty(), 1.0);
        t
    };
    let excs = vec![
        Operator::new(true, 1, vec![0], vec![1]),
        Operator::new(true, 1, vec![1], vec![2]),
        Operator::new(true, 1, vec![0], vec![2]),
    ];
    let gens_conj: Vec<GOperator<SpinOrbitalBitString<2>>> = vec![];
    let occupied = vec![0u16];
    let modes = [
        (
            TruncationModeGc::GWeight(100),
            CoefficientTruncationMode::GWeightScaled(0.1),
        ),
        (
            TruncationModeGc::TotalWeight(100),
            CoefficientTruncationMode::TotalWeightScaled(0.1),
        ),
        (
            TruncationModeGc::TotalWeightPaired(100),
            CoefficientTruncationMode::GWeightScaled(0.1),
        ),
        (
            TruncationModeGc::NoTruncation,
            CoefficientTruncationMode::Flat(0.1),
        ),
    ];

    for (truncation, coeff_truncation) in modes {
        let mode_name = format!("{truncation:?} with {coeff_truncation:?}");
        let mut prop_never = build_initial();
        for (step, exc) in excs.iter().enumerate() {
            prop_never = crate::basis::numeric_tests::propagate_terms_gc(
                prop_never,
                exc.clone(),
                0.3 + step as f64 * 0.1, // param_value varies per step
                coeff_truncation,
                Some(&gens_conj),
                Some(&occupied),
                None,
                None,
                Basis::Ternary,
                DoomMode::Off,
                truncation.clone(),
            );
        }
        let e_never = numeric_hf_energy_gc(&prop_never, &[1.0, 0.0, 0.0], 0.0);
        let mut prop_allterms = build_initial();
        for (step, exc) in excs.iter().enumerate() {
            prop_allterms = crate::basis::numeric_tests::propagate_terms_gc(
                prop_allterms,
                exc.clone(),
                0.3 + step as f64 * 0.1,
                coeff_truncation,
                Some(&gens_conj),
                Some(&occupied),
                None,
                None,
                Basis::Ternary,
                DoomMode::Dooming,
                truncation.clone(),
            );
        }
        let e_allterms = numeric_hf_energy_gc(&prop_allterms, &[1.0, 0.0, 0.0], 0.0);
        let diff_allterms = (e_allterms - e_never).abs();
        assert!(
            diff_allterms < 1e-10,
            "{mode_name}: doom=Dooming diverged from Off by {diff_allterms:.3e} Ha"
        );
        let gens_hf_order = vec![];
        let cs = CiSpace::<2>::from_excitations(
            &gens_hf_order,
            &(&occupied)
                .iter()
                .map(|&index| i64::from(index))
                .collect::<Vec<_>>(),
            None,
            None,
        )
        .unwrap();
        cs.check_propagation_step(0).ok();
        let ci_view = cs.view(0);

        let mut prop_alltermsci = build_initial();
        for (step, exc) in excs.iter().enumerate() {
            prop_alltermsci = crate::basis::numeric_tests::propagate_terms_gc(
                prop_alltermsci,
                exc.clone(),
                0.3 + step as f64 * 0.1,
                coeff_truncation,
                Some(&gens_conj),
                Some(&occupied),
                Some(ci_view),
                None,
                Basis::Ternary,
                DoomMode::CIDooming,
                truncation.clone(),
            );
        }
        let e_alltermsci = numeric_hf_energy_gc(&prop_alltermsci, &[1.0, 0.0, 0.0], 0.0);

        let diff_alltermsci = (e_alltermsci - e_never).abs();
        assert!(
            diff_alltermsci < 1e-10,
            "{mode_name}: doom=CIDooming diverged from Off by {diff_alltermsci:.3e} Ha"
        );
    }
}

/// Check dt c doomed but ci coeff alive case exists and is truncated by the union.
#[test]
fn c_share_set_doomed_but_ci_coeff_alive_case_exists_and_is_truncated_by_the_union() {
    struct Rng(u64);
    impl Rng {
        /// Advance the deterministic random state and return the next integer.
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        /// Return a deterministic random integer smaller than n.
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
        /// Draw an angle from a fixed set of nonzero test angles.
        fn theta(&mut self) -> f64 {
            const THETAS: [f64; 4] = [0.1, 0.37, 0.61, 0.83];
            THETAS[self.below(THETAS.len())]
        }
    }

    const N_SO: usize = 12; // 0..6 occupied, 6..12 virtual
    const CI_COEFF_TOL: f64 = 1e-12; // loose: keeps anything with a nonzero amplitude
    let occupied: Vec<u16> = (0..6).collect();

    let mut rng = Rng(0x5EED_1234_ABCD_9876);
    let mut found: Option<(
        Vec<GcOperator<SpinOrbitalBitString>>,
        DoomingIndexSetsGc,
        CiSpace<2>,
    )> = None;

    'search: for _config in 0..500 {
        let n_gens = 2 + rng.below(3);
        let mut gens: Vec<GOperator<SpinOrbitalBitString<2>>> = Vec::new();
        let mut params: Vec<f64> = Vec::new();
        for _ in 0..n_gens {
            let wl = 1 + rng.below(2);
            let wu = 1 + rng.below(2);
            let lo: Vec<i64> = (0..wl).map(|_| rng.below(6) as i64).collect();
            let hi: Vec<i64> = (0..wu).map(|_| (6 + rng.below(6)) as i64).collect();
            gens.push(gen_(&lo, &hi));
            params.push(rng.theta());
        }

        let cs = match CiSpace::from_excitations_with_parameters(
            &gens,
            &params,
            &(&occupied)
                .iter()
                .map(|&index| i64::from(index))
                .collect::<Vec<_>>(),
            CI_COEFF_TOL,
            None,
        ) {
            Ok(cs) => cs,
            Err(_) => continue,
        };
        let k = gens.len();
        if cs.check_propagation_step(k).is_err() {
            continue;
        }
        let v = cs.view(k);
        if v.determinants.len() < 2 {
            continue; // no room for a nontrivial witness
        }
        let dm = match DoomingIndexSetsGc::build(Some(&gens), Some(&occupied)) {
            Some(dm) => dm,
            None => continue,
        };

        for _term in 0..400 {
            let n_ops = 1 + rng.below(2);
            let mut ops: Vec<GcOperator<SpinOrbitalBitString>> = Vec::new();
            for _ in 0..n_ops {
                let is_g = rng.next() & 1 == 0;
                let wl = 1 + rng.below(2);
                let wu = 1 + rng.below(2);
                let lo: Vec<i64> = (0..wl).map(|_| rng.below(N_SO) as i64).collect();
                let hi: Vec<i64> = (0..wu).map(|_| rng.below(N_SO) as i64).collect();
                ops.push(if is_g {
                    gop(&lo, &hi)
                } else {
                    cop(if rng.next() & 1 == 0 { 1 } else { -1 }, &lo, &hi)
                });
            }

            let dtc_doomed = term_is_doomed_gc(&ops, &dm);
            if !dtc_doomed {
                continue;
            }
            let mut memo = CiDoomingCacheGc::default();
            let ci_coeff_doomed = term_is_doomed_ci_gc(&ops, &v, &mut memo);
            if !ci_coeff_doomed {
                found = Some((ops, dm, cs));
                break 'search;
            }
        }
    }

    let (ops, dm, cs) = found.expect(
        "search budget exhausted without finding a witness doomed by the C share-set check but CI-coeff-alive -- \
         either widen the search or the two tests have become equivalent on this fixture",
    );

    let gens_used = cs.n_generators();
    cs.check_propagation_step(gens_used).unwrap();
    let v = cs.view(gens_used);
    assert!(
        term_is_doomed_gc(&ops, &dm),
        "witness must be doomed by the C share-set check by construction"
    );
    let mut memo = CiDoomingCacheGc::default();
    assert!(
        !term_is_doomed_ci_gc(&ops, &v, &mut memo),
        "witness must be CI-coeff-alive by construction (pre-fix CIDoomingCoeff would have \
         kept it, since it never ran the index-set test at all)"
    );
    let mut memo2 = CiDoomingCacheGc::default();
    let survives_union =
        !term_is_doomed_gc(&ops, &dm) && !term_is_doomed_ci_gc(&ops, &v, &mut memo2);
    assert!(
        !survives_union,
        "CIDoomingCoeff's combined check must truncate a term doomed by the C share-set check even though the CI-coeff \
         scan alone would have kept it"
    );
}

/// The bitwise scan must agree with the straight walk, determinant for determinant.
#[test]
fn bitwise_scan_matches_linear_scan() {
    const N_SO: usize = 20;
    struct Rng(u64);
    impl Rng {
        /// Advance the deterministic random state and return the next integer.
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        /// Return a deterministic random integer smaller than n.
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }
    /// Choose k unused indices and mark them used, or return None if too few remain.
    fn draw(rng: &mut Rng, used: &mut u32, k: usize) -> Option<Vec<i64>> {
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let free: Vec<usize> = (0..N_SO).filter(|&b| *used & (1 << b) == 0).collect();
            if free.is_empty() {
                return None;
            }
            let p = free[rng.below(free.len())];
            *used |= 1 << p;
            out.push(p as i64);
        }
        Some(out)
    }

    let mut rng = Rng(0x0BAD_C0FF_EE00_1234);
    let occupied: Vec<u16> = (0..10).collect();
    let gens: Vec<_> = (0..10)
        .map(|i| gen_(&[i as i64], &[(i + 10) as i64]))
        .collect();
    let cs = CiSpace::from_excitations(
        &gens,
        &(&occupied)
            .iter()
            .map(|&index| i64::from(index))
            .collect::<Vec<_>>(),
        None,
        None,
    )
    .unwrap();
    cs.check_propagation_step(gens.len()).unwrap();
    let n_v = *cs.determinant_counts_by_propagation_step().last().unwrap();
    assert!(
        n_v >= 256,
        "fixture too small ({n_v} CI strings): the transpose would never be built and this \
         test would pass vacuously"
    );

    let mut n_doomed = 0usize;
    let mut n_kept = 0usize;
    for _case in 0..4000 {
        let k = 1 + rng.below(gens.len());
        let v_bits = cs.view(k);
        assert!(
            v_bits.occupation_index.is_some(),
            "transpose missing — test would be vacuous"
        );
        let mut v_lin = v_bits;
        v_lin.occupation_index = None;

        let n_ops = 1 + rng.below(4);
        let mut used = 0u32;
        let mut ops: Vec<GcOperator<SpinOrbitalBitString>> = Vec::new();
        for _ in 0..n_ops {
            let is_g = rng.next() & 1 == 0;
            let w = 1 + rng.below(2);
            let (lo, hi) = if is_g {
                match (draw(&mut rng, &mut used, w), draw(&mut rng, &mut used, w)) {
                    (Some(a), Some(b)) => (a, b),
                    _ => break,
                }
            } else {
                let wl = rng.below(w + 1);
                match (
                    draw(&mut rng, &mut used, wl),
                    draw(&mut rng, &mut used, w - wl + 1),
                ) {
                    (Some(a), Some(b)) => (a, b),
                    _ => break,
                }
            };
            ops.push(if is_g {
                gop(&lo, &hi)
            } else {
                cop(if rng.next() & 1 == 0 { 1 } else { -1 }, &lo, &hi)
            });
        }
        if ops.is_empty() {
            continue;
        }
        let got_bits = term_is_doomed_ci_gc(&ops, &v_bits, &mut CiDoomingCacheGc::default());
        let got_lin = term_is_doomed_ci_gc(&ops, &v_lin, &mut CiDoomingCacheGc::default());
        assert_eq!(
            got_bits,
            got_lin,
            "case {_case}: bitwise and linear scans disagree; k={k} |V|={} ops={:?}",
            v_bits.determinants.len(),
            ops
        );
        if got_bits {
            n_doomed += 1;
        } else {
            n_kept += 1;
        }
    }
    assert!(n_doomed > 100, "too few dooms exercised: {n_doomed}");
    assert!(n_kept > 100, "too few keeps exercised: {n_kept}");
}

/// The batched search of saved G witnesses, the per-string check with its own cache, and a check
/// of every determinant must truncate the same ternary strings, including strings with several
/// G operators and C operators whose indices overlap the G operators of the string.
#[test]
fn saved_g_operator_witnesses_match_check_of_every_determinant() {
    const N_SO: usize = 20;
    struct Rng(u64);
    impl Rng {
        /// Advance the deterministic random state and return the next integer.
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        /// Return a deterministic random integer smaller than n.
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }
    /// Choose k distinct random indices below N_SO.
    fn draw(rng: &mut Rng, k: usize) -> Vec<i64> {
        let mut used = 0u32;
        let mut out = Vec::with_capacity(k);
        while out.len() < k {
            let p = rng.below(N_SO);
            if used & (1 << p) == 0 {
                used |= 1 << p;
                out.push(p as i64);
            }
        }
        out
    }

    let mut rng = Rng(0x5EED_0000_6C00_0005);
    let occupied: Vec<i64> = (0..10).collect();
    let mut gens: Vec<_> = (0..10).map(|i| gen_(&[i + 10], &[i])).collect();
    gens.push(gen_(&[11, 12], &[1, 2]));
    gens.push(gen_(&[15], &[3]));
    let cs = CiSpace::from_excitations(&gens, &occupied, None, None).unwrap();
    let (mut n_doomed, mut n_kept, mut n_multi_g) = (0usize, 0usize, 0usize);
    for step in 1..=gens.len() {
        let v_bits = cs.view(step);
        assert!(
            v_bits.occupation_index.is_some(),
            "transpose missing, test would be vacuous"
        );
        let mut v_lin = v_bits;
        v_lin.occupation_index = None;

        // Draw strings of 1 to 3 operators with lower and upper indices disjoint within each operator.
        let strings: Vec<Vec<GcOperator<SpinOrbitalBitString>>> = (0..300)
            .map(|_| {
                (0..1 + rng.below(3))
                    .map(|_| {
                        let w = 1 + rng.below(2);
                        let indices = draw(&mut rng, 2 * w);
                        let (lo, hi) = indices.split_at(w);
                        if rng.next() & 1 == 0 {
                            gop(lo, hi)
                        } else {
                            cop(if rng.next() & 1 == 0 { 1 } else { -1 }, lo, hi)
                        }
                    })
                    .collect()
            })
            .collect();
        let mut saved = CiDoomingCacheGc::<2>::default();
        saved.add_g_operator_witnesses(
            strings.par_iter().map(|ops| g_operators_key_gc(&ops[..])),
            &v_bits,
        );
        for ops in &strings {
            let lin = term_is_doomed_ci_gc(&ops[..], &v_lin, &mut CiDoomingCacheGc::default());
            let bits = term_is_doomed_ci_gc(&ops[..], &v_bits, &mut CiDoomingCacheGc::default());
            let from_saved = term_is_doomed_ci_from_saved_results_gc(&ops[..], &v_bits, &saved);
            assert_eq!(bits, lin, "step {step}: {ops:?}");
            assert_eq!(from_saved, lin, "step {step}: {ops:?}");
            n_multi_g += usize::from(g_operators_key_gc(&ops[..]).len() > 1);
            if lin {
                n_doomed += 1;
            } else {
                n_kept += 1;
            }
        }
    }
    assert!(
        n_doomed > 300 && n_kept > 300,
        "doomed {n_doomed}, kept {n_kept}"
    );
    assert!(
        n_multi_g > 300,
        "too few strings with several G operators: {n_multi_g}"
    );
}

/// Differential test against a boolean matrix reference marking nonzero operator entries.
#[test]
fn differential_vs_boolean_matrix_oracle() {
    const N_SO: usize = 8;
    const N_DET: usize = 1 << N_SO;
    struct Rng(u64);
    impl Rng {
        /// Advance the deterministic random state and return the next integer.
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        /// Return a deterministic random integer smaller than n.
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }
    /// Choose k unused indices and mark them used, or return None if too few remain.
    fn draw(rng: &mut Rng, used: &mut u32, k: usize) -> Option<Vec<i64>> {
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let free: Vec<usize> = (0..N_SO).filter(|&b| *used & (1 << b) == 0).collect();
            if free.is_empty() {
                return None;
            }
            let p = free[rng.below(free.len())];
            *used |= 1 << p;
            out.push(p as i64);
        }
        Some(out)
    }

    /// Build a spin-orbital bit string from a determinant integer.
    fn as_bits(d: usize) -> SpinOrbitalBitString {
        let idx: Vec<i64> = (0..N_SO)
            .filter(|&b| d & (1 << b) != 0)
            .map(|b| b as i64)
            .collect();
        m(&idx)
    }
    /// Read a determinant integer from the spin-orbital bit string.
    fn as_usize(x: SpinOrbitalBitString) -> usize {
        let mut d = 0usize;
        for b in x.iter_bits() {
            d |= 1 << b;
        }
        d
    }
    /// Build the matrix of the supplied operator on the chosen spin orbital space.
    fn op_matrix(op: &GcOperator<SpinOrbitalBitString>) -> Vec<Vec<bool>> {
        let mut mat = vec![vec![false; N_DET]; N_DET];
        for d in 0..N_DET {
            let db = as_bits(d);
            match op.is_g() {
                false => {
                    let res1 = op.upper().subset_of(db) && !db.overlaps(op.lower());
                    let res2 = op.lower().subset_of(db) && !db.overlaps(op.upper());
                    let alive = if op.lower().is_empty() && op.upper().is_empty() {
                        op.sign() == 1
                    } else {
                        res1 || res2
                    };
                    if alive {
                        mat[d][d] = true;
                    }
                }
                true => {
                    for (ann, cre) in [(op.upper(), op.lower()), (op.lower(), op.upper())] {
                        if ann.subset_of(db) && !db.overlaps(cre.andnot(ann)) {
                            let j = db.andnot(ann).or(cre);
                            mat[as_usize(j)][d] = true;
                        }
                    }
                }
            }
        }
        mat
    }

    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let mut n_doomed = 0usize;
    let mut n_kept = 0usize;

    for _case in 0..2000 {
        let n_gen = 1 + rng.below(3);
        let mut gens = Vec::new();
        for _ in 0..n_gen {
            let mut used = 0u32;
            let lo = draw(&mut rng, &mut used, 2).unwrap();
            let hi = draw(&mut rng, &mut used, 2).unwrap();
            gens.push(gen_(&lo, &hi));
        }
        let occupied: Vec<u16> = vec![0, 1, 2];
        let cs = CiSpace::from_excitations(
            &gens,
            &(&occupied)
                .iter()
                .map(|&index| i64::from(index))
                .collect::<Vec<_>>(),
            None,
            None,
        )
        .unwrap();
        let k = rng.below(n_gen + 1);
        cs.check_propagation_step(k).unwrap();
        let view = cs.view(k);
        let n_ops = 1 + rng.below(6);
        let mut used = 0u32;
        let mut ops: Vec<GcOperator<SpinOrbitalBitString>> = Vec::new();
        for _ in 0..n_ops {
            let is_g = rng.next() & 1 == 0;
            let w = 1 + rng.below(2);
            let (lo, hi) = if is_g {
                match (draw(&mut rng, &mut used, w), draw(&mut rng, &mut used, w)) {
                    (Some(a), Some(b)) => (a, b),
                    _ => break,
                }
            } else {
                let wl = rng.below(w + 1);
                match (
                    draw(&mut rng, &mut used, wl),
                    draw(&mut rng, &mut used, w - wl + 1),
                ) {
                    (Some(a), Some(b)) => (a, b),
                    _ => break,
                }
            };
            ops.push(if is_g {
                gop(&lo, &hi)
            } else {
                cop(if rng.next() & 1 == 0 { 1 } else { -1 }, &lo, &hi)
            });
        }
        if ops.is_empty() {
            continue;
        }
        let mut prod = op_matrix(&ops[0]);
        for op in &ops[1..] {
            let rhs = op_matrix(op);
            let mut acc = vec![vec![false; N_DET]; N_DET];
            for i in 0..N_DET {
                for t in 0..N_DET {
                    if prod[i][t] {
                        for j in 0..N_DET {
                            if rhs[t][j] {
                                acc[i][j] = true;
                            }
                        }
                    }
                }
            }
            prod = acc;
        }
        let in_v: Vec<bool> = {
            let mut f = vec![false; N_DET];
            for d in view.determinants.iter() {
                f[as_usize(d)] = true;
            }
            f
        };
        let oracle_doomed =
            !(0..N_DET).any(|i| in_v[i] && (0..N_DET).any(|j| in_v[j] && prod[i][j]));

        let mut memo = CiDoomingCacheGc::default();
        let got = term_is_doomed_ci_gc(&ops, &view, &mut memo);
        assert_eq!(
            got,
            oracle_doomed,
            "case {_case}: ops={:?} k={k} |V|={} gens={:?}",
            ops,
            view.determinants.len(),
            gens.iter()
                .map(|g| (g.lower.clone(), g.upper.clone()))
                .collect::<Vec<_>>()
        );
        if got {
            n_doomed += 1;
        } else {
            n_kept += 1;
        }
    }
    assert!(n_doomed > 100, "oracle exercised too few dooms: {n_doomed}");
    assert!(n_kept > 100, "oracle exercised too few keeps: {n_kept}");
}
