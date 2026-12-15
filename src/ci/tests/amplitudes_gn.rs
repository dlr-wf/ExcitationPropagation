use super::fermionic_sign as jw_phase_hop;
use super::*;
use crate::operator::GOperator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;

const N_ORB: usize = 6; // small enough to enumerate 2^6 = 64 basis states densely

/// Build a spin-orbital bit string from the supplied indices.
fn occupied_indices_of(idx: usize) -> SpinOrbitalBitString<4> {
    SpinOrbitalBitString::<4>::from_indices(
        &(0..N_ORB)
            .filter(|&b| idx & (1 << b) != 0)
            .map(|b| b as i64)
            .collect::<Vec<_>>(),
    )
}

/// Apply the excitation rotation to the dense determinant amplitudes.
fn dense_evolve(
    civec: &mut [f64; 64],
    ann: SpinOrbitalBitString<4>,
    cre: SpinOrbitalBitString<4>,
    x: SpinOrbitalBitString<4>,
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
        if !x.or(ann).subset_of(im) || im.overlaps(cre) {
            continue;
        }
        let jm = im.andnot(ann).or(cre);
        let j = jm.iter_bits().fold(0usize, |acc, b| acc | (1 << b));
        let eps = jw_phase_hop(im, &ann_bits, &cre_bits);
        let (c0, c1) = (civec[i], civec[j]);
        new_civec[i] = cos_t * c0 - eps * sin_t * c1;
        new_civec[j] = eps * sin_t * c0 + cos_t * c1;
        processed[i] = true;
        processed[j] = true;
    }
    *civec = new_civec;
}

/// Check matches dense reference at zero tol.
#[test]
fn matches_dense_reference_at_zero_tol() {
    let gens = vec![
        // G(-1)_{{0}}^{{2}}
        GOperator {
            sign: -1,
            lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[0]),
            upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[2]),
        },
        // G(-1)_{{1}}^{{3}}
        GOperator {
            sign: -1,
            lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[1]),
            upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[3]),
        },
    ];
    let params = vec![0.37, 1.1];
    let occ: Vec<i64> = vec![0, 1];
    let mut space = AmplitudeBuilder::<4>::new(&gens, &params, &occ, 0.0, None).unwrap();

    let hf_bits = 0b0000_0011usize;
    let mut dense = [0.0f64; 64];
    dense[hf_bits] = 1.0;

    for k in 1..=2 {
        space.propagate_to_step(k).unwrap();
        let (ann, cre, x) = space.oriented_generators[k - 1];
        dense_evolve(&mut dense, ann, cre, x, -params[k - 1]);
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

/// Check matches dense reference backward hop case.
#[test]
fn matches_dense_reference_backward_hop_case() {
    let gens = vec![
        // G(-1)_{{0, 1}}^{{4, 5}}
        GOperator {
            sign: -1,
            lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[0, 1]),
            upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[4, 5]),
        },
        // G(-1)_{{0}}^{{4}}
        GOperator {
            sign: -1,
            lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[0]),
            upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[4]),
        },
    ];
    let params = vec![0.7, 0.4];
    let occ: Vec<i64> = vec![0, 1];
    let mut space = AmplitudeBuilder::<4>::new(&gens, &params, &occ, 0.0, None).unwrap();

    let hf_bits = 0b0000_0011usize;
    let mut dense = [0.0f64; 64];
    dense[hf_bits] = 1.0;

    for k in 1..=2 {
        space.propagate_to_step(k).unwrap();
        let (ann, cre, x) = space.oriented_generators[k - 1];
        dense_evolve(&mut dense, ann, cre, x, -params[k - 1]);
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

/// Check coefficient truncation reduces the number of saved determinants.
#[test]
fn threshold_truncates_and_reports_fewer_determinants() {
    let gens = vec![
        // G(-1)_{{0}}^{{2}}
        GOperator {
            sign: -1,
            lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[0]),
            upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[2]),
        },
        // G(-1)_{{1}}^{{3}}
        GOperator {
            sign: -1,
            lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[1]),
            upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[3]),
        },
    ];
    let params = vec![0.05, 0.05];
    let occ: Vec<i64> = vec![0, 1];
    let mut loose = AmplitudeBuilder::<4>::new(&gens, &params, &occ, 0.0, None).unwrap();
    let mut tight = AmplitudeBuilder::<4>::new(&gens, &params, &occ, 0.9, None).unwrap();
    loose.propagate_to_step(2).unwrap();
    tight.propagate_to_step(2).unwrap();
    assert!(loose.sizes()[2] > tight.sizes()[2]);
    assert!(tight.view(2).contains(tight.reference_determinant));
}

/// Check rejects null generator.
#[test]
fn rejects_null_generator() {
    // G(-1)_{∅}^{∅}
    let gens = vec![GOperator {
        sign: -1,
        lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[]),
        upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[]),
    }];
    let params = vec![0.5];
    let occ: Vec<i64> = vec![0, 1];
    let err = match AmplitudeBuilder::<4>::new(&gens, &params, &occ, 0.0, None) {
        Err(e) => e,
        Ok(_) => panic!("expected an error for a null generator"),
    };
    assert!(err.contains("generator 0"), "unexpected error: {err}");
}

/// Check rejects generator with lower equal upper.
#[test]
fn rejects_generator_with_lower_equal_upper() {
    // G(-1)_{{0, 1}}^{{0, 1}}
    let gens = vec![GOperator {
        sign: -1,
        lower: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[0, 1]),
        upper: crate::spin_orbital_bit_string::SpinOrbitalBitString::<4>::from_indices(&[0, 1]),
    }];
    let params = vec![0.5];
    let occ: Vec<i64> = vec![0, 1];
    let err = match AmplitudeBuilder::<4>::new(&gens, &params, &occ, 0.0, None) {
        Err(e) => e,
        Ok(_) => panic!("expected an error for a lower == upper generator"),
    };
    assert!(err.contains("generator 0"), "unexpected error: {err}");
}
