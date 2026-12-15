use super::fermionic_sign as jw_phase_hop;
use super::*;
use crate::operator::GOperator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;

const OFF: usize = 60; // dense bit b  <->  spin orbital OFF + b
const N_ORB: usize = 6;

/// Build a spin-orbital bit string from the supplied indices.
fn occupied_indices_of(idx: usize) -> SpinOrbitalBitString<4> {
    SpinOrbitalBitString::<4>::from_indices(
        &(0..N_ORB)
            .filter(|&b| idx & (1 << b) != 0)
            .map(|b| (OFF + b) as i64)
            .collect::<Vec<_>>(),
    )
}

/// Independent, deliberately simple fermionic sign: build the occupation as a sorted Vec of spin orbital
/// indices, apply annihilations then creations in descending index order, and count the number of
/// occupied spin orbitals strictly below each target by linear scan.
fn jw_phase_naive(occ: &[usize], ann: &[usize], cre: &[usize]) -> f64 {
    let mut cur: Vec<usize> = occ.to_vec();
    cur.sort_unstable();
    let mut phase = 1i32;
    for &orb in ann.iter().rev() {
        let below = cur.iter().filter(|&&o| o < orb).count();
        if below % 2 == 1 {
            phase = -phase;
        }
        cur.retain(|&o| o != orb);
    }
    for &orb in cre.iter().rev() {
        let below = cur.iter().filter(|&&o| o < orb).count();
        if below % 2 == 1 {
            phase = -phase;
        }
        cur.push(orb);
        cur.sort_unstable();
    }
    phase as f64
}

/// Check that the fermionic sign from `jw_phase_hop` matches the simple reference across word boundaries.
#[test]
fn jw_phase_hop_matches_naive_across_word_boundaries() {
    let mut s: u64 = 0x243F_6A88_85A3_08D3;
    let mut next = |m: u64| {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) % m
    };
    for _ in 0..2000 {
        let mut occ: Vec<usize> = Vec::new();
        for _ in 0..12 {
            let o = if next(2) == 0 {
                55 + next(20) as usize
            } else {
                next(200) as usize
            };
            if !occ.contains(&o) {
                occ.push(o);
            }
        }
        occ.sort_unstable();
        if occ.len() < 3 {
            continue;
        }
        let ann: Vec<usize> = vec![occ[0], occ[occ.len() / 2]];
        let mut cre: Vec<usize> = Vec::new();
        while cre.len() < 2 {
            let c = if next(2) == 0 {
                55 + next(20) as usize
            } else {
                next(200) as usize
            };
            if !occ.contains(&c) && !cre.contains(&c) {
                cre.push(c);
            }
        }
        cre.sort_unstable();
        let m = SpinOrbitalBitString::<4>::from_indices(
            &occ.iter().map(|&o| o as i64).collect::<Vec<_>>(),
        );
        let got = jw_phase_hop(m, &ann, &cre);
        let want = jw_phase_naive(&occ, &ann, &cre);
        assert_eq!(got, want, "occ={occ:?} ann={ann:?} cre={cre:?}");
    }
}

/// Apply the excitation rotation to the dense determinant amplitudes.
fn dense_evolve(
    civec: &mut [f64; 64],
    ann: SpinOrbitalBitString<4>,
    cre: SpinOrbitalBitString<4>,
    theta: f64,
) {
    let (cos_t, sin_t) = (theta.cos(), theta.sin());
    let ann_bits: Vec<usize> = ann.iter_bits().collect();
    let cre_bits: Vec<usize> = cre.iter_bits().collect();
    let mut new_civec = *civec;
    let mut processed = [false; 64];
    for i in 0..64usize {
        if processed[i] {
            continue;
        }
        let im = occupied_indices_of(i);
        if !ann.subset_of(im) || im.overlaps(cre) {
            continue;
        }
        let jm = im.andnot(ann).or(cre);
        let j = jm.iter_bits().fold(0usize, |acc, b| acc | (1 << (b - OFF)));
        let eps = jw_phase_hop(im, &ann_bits, &cre_bits);
        let (c0, c1) = (civec[i], civec[j]);
        new_civec[i] = cos_t * c0 - eps * sin_t * c1;
        new_civec[j] = eps * sin_t * c0 + cos_t * c1;
        processed[i] = true;
        processed[j] = true;
    }
    *civec = new_civec;
}

/// Check matches dense reference across word boundary.
#[test]
fn matches_dense_reference_across_word_boundary() {
    let gens = vec![
        // G(-1)_{{60, 61}}^{{64, 65}}
        GOperator {
            sign: -1,
            lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[
                60, 61,
            ]),
            upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[
                64, 65,
            ]),
        },
        // G(-1)_{{60}}^{{64}}
        GOperator {
            sign: -1,
            lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[60]),
            upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[64]),
        },
    ];
    let params = vec![0.7, 0.4];
    let occ: Vec<i64> = vec![60, 61];
    let mut space = AmplitudeBuilder::<4>::new(&gens, &params, &occ, 0.0, None).unwrap();

    let mut dense = [0.0f64; 64];
    dense[0b11] = 1.0; // spin orbitals 60,61

    for k in 1..=2 {
        space.propagate_to_step(k).unwrap();
        let (ann, cre, _x) = space.oriented_generators[k - 1];
        dense_evolve(&mut dense, ann, cre, -params[k - 1]);
        let view = space.view(k);
        for idx in 0..64usize {
            let m = occupied_indices_of(idx);
            let sparse_val = view.determinant_amplitudes.get(&m).copied().unwrap_or(0.0);
            assert!(
                (sparse_val - dense[idx]).abs() < 1e-12,
                "after {k} Schrödinger propagation steps, mismatch at det {idx:#08b}: sparse={sparse_val} dense={}",
                dense[idx]
            );
        }
    }
}
