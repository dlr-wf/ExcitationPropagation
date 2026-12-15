//! GN CI dooming with the occupation index and with saved results must decide like a check of every determinant.
use super::*;
use crate::ci::space::CiSpace;
use crate::operator::{GOperator, NString};

/// Deterministic random numbers for reproducible test cases.
struct Rng(u64);

impl Rng {
    /// Advance the random state and return the next integer.
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Return a random integer smaller than `n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// Return `k` distinct random spin-orbital indices below `n_spin_orbitals` that are not in `used`,
    /// adding them to `used`.
    fn draw(&mut self, n_spin_orbitals: usize, used: &mut u64, k: usize) -> Vec<i64> {
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let free: Vec<usize> = (0..n_spin_orbitals)
                .filter(|&b| *used & (1u64 << b) == 0)
                .collect();
            let index = free[self.below(free.len())];
            *used |= 1u64 << index;
            out.push(index as i64);
        }
        out
    }
}

/// Build CI data with single excitations from spin orbital `i` to `i + 12` and some double excitations,
/// for 12 occupied reference spin orbitals.
fn test_ci_space() -> CiSpace<2> {
    let mut generators: Vec<GOperator<SpinOrbitalBitString<2>>> = Vec::new();
    for i in 0..12i64 {
        // G(-1)_{i + 12}^{i}
        generators.push(GOperator {
            sign: -1,
            lower: SpinOrbitalBitString::from_indices(&[i + 12]),
            upper: SpinOrbitalBitString::from_indices(&[i]),
        });
    }
    for i in (0..11i64).step_by(3) {
        // G(-1)_{i + 13, i + 12}^{i, i + 1}
        generators.push(GOperator {
            sign: -1,
            lower: SpinOrbitalBitString::from_indices(&[i + 13, i + 12]),
            upper: SpinOrbitalBitString::from_indices(&[i, i + 1]),
        });
    }
    let occupied: Vec<i64> = (0..12).collect();
    CiSpace::from_excitations(&generators, &occupied, None, None).unwrap()
}

/// Return a random GN string with a G operator of 0, 1, or 2 indices per side and N indices disjoint from them.
fn random_gn_string(rng: &mut Rng, n_spin_orbitals: usize) -> GnString<2> {
    let mut used = 0u64;
    let width = rng.below(3);
    let lower = rng.draw(n_spin_orbitals, &mut used, width);
    let upper = rng.draw(n_spin_orbitals, &mut used, width);
    let n_width = rng.below(3);
    let n = rng.draw(n_spin_orbitals, &mut used, n_width);
    GnString {
        g_lower: SpinOrbitalBitString::from_indices(&lower),
        g_upper: SpinOrbitalBitString::from_indices(&upper),
        // N^{n}
        n: NString(SpinOrbitalBitString::from_indices(&n)),
        g_sign: -1,
    }
}

/// The occupation-index search, the batched search of saved witnesses, and a check of every
/// determinant must truncate the same GN strings, including strings with N operators only.
#[test]
fn gn_ci_dooming_matches_check_of_every_determinant() {
    let mut rng = Rng(0x5EED_0000_6900_0004);
    let ci_space = test_ci_space();
    let (mut n_doomed, mut n_kept) = (0usize, 0usize);
    for step in 1..=ci_space.n_generators() {
        let ci_view = ci_space.view(step);
        assert!(
            ci_view.occupation_index.is_some(),
            "fixture too small for an occupation index"
        );
        let mut ci_view_without_index = ci_view;
        ci_view_without_index.occupation_index = None;
        let strings: Vec<GnString<2>> = (0..200).map(|_| random_gn_string(&mut rng, 24)).collect();
        let mut saved_results = CiDoomingCacheGn::<2>::default();
        saved_results.add_g_operator_witnesses(strings.par_iter(), &ci_view);
        for op in &strings {
            let indexed = term_is_doomed_ci_gn(op, &ci_view, &mut CiDoomingCacheGn::default());
            let iterated =
                term_is_doomed_ci_gn(op, &ci_view_without_index, &mut CiDoomingCacheGn::default());
            let saved = term_is_doomed_ci_from_saved_results_gn(op, &ci_view, &saved_results);
            assert_eq!(indexed, iterated, "step {step}: {op:?}");
            assert_eq!(saved, iterated, "step {step}: {op:?}");
            if iterated {
                n_doomed += 1;
            } else {
                n_kept += 1;
            }
        }
    }
    assert!(
        n_doomed > 200 && n_kept > 200,
        "doomed {n_doomed}, kept {n_kept}"
    );
}
