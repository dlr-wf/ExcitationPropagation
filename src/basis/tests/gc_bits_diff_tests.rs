//! Compare bit-string and vector propagation results on disjoint operator strings.
use super::*;
use crate::basis::gc_operators::GcOperator;
use crate::basis::gc_operators::SpinOrbitalBitString;
use crate::basis::gc_term_tables::NumericTermGc;
use crate::basis::ternary::string::TernaryString;
use crate::operator::GOperator;
use crate::operator::Operator;
use crate::operator::OperatorStringWithCoeff;
use num_complex::Complex;

/// Create an empty operator string with a zero coefficient for an unused propagation branch.
fn zero_branch() -> NumericTermGc<Complex<f64>> {
    NumericTermGc {
        coeff: Complex::new(0.0, 0.0),
        ops: TernaryString::new(),
    }
}

struct Rng(u64);
impl Rng {
    /// Advance the deterministic random state and return the next integer.
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    /// Return a deterministic random integer smaller than n.
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// Return a deterministic random boolean.
    fn coin(&mut self) -> bool {
        self.next() & 1 == 1
    }
}

/// Compare the vector and bit-string forms of one propagation result.
fn cmp_term(a: &OperatorStringWithCoeff, b: &NumericTermGc<Complex<f64>>) -> Result<(), String> {
    let branch_is_zero = b.coeff.norm_sqr() < 1e-10;
    if a.is_zero() && branch_is_zero {
        return Ok(());
    }
    if a.is_zero() != branch_is_zero {
        return Err(format!(
            "zero mismatch: opt.zero={} bits.zero={}",
            a.is_zero(),
            branch_is_zero
        ));
    }
    if (a.coeff - b.coeff).norm() > 1e-9 {
        return Err(format!(
            "coeff mismatch: opt={:?} bits={:?}",
            a.coeff, b.coeff
        ));
    }
    let bdec: Vec<Operator> = b.ops.iter().map(|o| o.to_op()).collect();
    if a.ops != bdec {
        return Err(format!(
            "ops mismatch:\n  opt ={:?}\n  bits={:?}",
            a.ops, bdec
        ));
    }
    Ok(())
}

/// Build a random pairwise-disjoint observable string + an excitation that may overlap it.
/// `force_case1` biases the excitation to satisfy a⊆q ∧ b⊆p.
fn gen_case(rng: &mut Rng, norb: usize, force_case1: bool) -> (Vec<Operator>, Operator) {
    let mut pool: Vec<i64> = (0..norb as i64).collect();
    for i in (1..pool.len()).rev() {
        let j = rng.below(i + 1);
        pool.swap(i, j);
    }
    let mut cur = 0usize;
    let take = |rng: &mut Rng, cur: &mut usize, max: usize| -> Vec<i64> {
        let avail = pool.len() - *cur;
        if avail == 0 {
            return vec![];
        }
        let k = 1 + rng.below(max.min(avail));
        let mut v: Vec<i64> = pool[*cur..*cur + k].to_vec();
        *cur += k;
        v.sort_unstable();
        v
    };
    let n_ops = 1 + rng.below(3);
    let mut obs: Vec<Operator> = Vec::new();
    for _ in 0..n_ops {
        let lower = take(rng, &mut cur, 2);
        let upper = take(rng, &mut cur, 2);
        if lower.is_empty() && upper.is_empty() {
            continue;
        }
        let kind = if rng.coin() { true } else { false };
        let (lower, upper) = if kind == true && lower.len() != upper.len() {
            let n = lower.len().min(upper.len()).max(1);
            (
                lower.into_iter().take(n).collect::<Vec<_>>(),
                upper.into_iter().take(n).collect::<Vec<_>>(),
            )
        } else {
            (lower, upper)
        };
        if lower.is_empty() || upper.is_empty() {
            continue;
        }
        let sign = if rng.coin() { 1i8 } else { -1 };
        obs.push(Operator::new(kind, sign, lower, upper));
    }

    let exc = if force_case1 {
        let g_low: Vec<i64> = obs
            .iter()
            .filter(|o| o.is_g())
            .flat_map(|o| o.lower().to_vec())
            .collect();
        let g_up: Vec<i64> = obs
            .iter()
            .filter(|o| o.is_g())
            .flat_map(|o| o.upper().to_vec())
            .collect();
        if g_low.is_empty() || g_up.is_empty() {
            // G(-1)_{{g_up.first().copied().unwrap_or(0)}}^{{g_low.first().copied().unwrap_or(1)}}
            Operator::G(GOperator {
                sign: -1,
                lower: vec![g_up.first().copied().unwrap_or(0)],
                upper: vec![g_low.first().copied().unwrap_or(1)],
            })
        } else {
            let a: Vec<i64> = {
                let mut v = vec![g_up[rng.below(g_up.len())]];
                v.sort_unstable();
                v.dedup();
                v
            };
            let b: Vec<i64> = {
                let mut v = vec![g_low[rng.below(g_low.len())]];
                v.sort_unstable();
                v.dedup();
                v
            };
            // G(-1)_{a}^{b}
            Operator::G(GOperator {
                sign: -1,
                lower: a,
                upper: b,
            })
        }
    } else {
        let mut all: Vec<i64> = (0..norb as i64).collect();
        for i in (1..all.len()).rev() {
            let j = rng.below(i + 1);
            all.swap(i, j);
        }
        let a = {
            let mut v: Vec<i64> = all[0..1 + rng.below(2)].to_vec();
            v.sort_unstable();
            v
        };
        let rest: Vec<i64> = all.iter().copied().filter(|x| !a.contains(x)).collect();
        // Use equal index counts for the particle-number-preserving generator.
        let b = {
            let mut v = rest[..a.len()].to_vec();
            v.sort_unstable();
            v
        };
        // G(-1)_{a}^{b}
        Operator::G(GOperator {
            sign: -1,
            lower: a,
            upper: b,
        })
    };
    (obs, exc)
}

/// Collect the four angle-dependent outputs for the operator string and excitation.
fn capture_slots(
    obs_bits: &[GcOperator<SpinOrbitalBitString>],
    exc_bits: &GcOperator<SpinOrbitalBitString>,
) -> [NumericTermGc<Complex<f64>>; 4] {
    let mut slots = std::array::from_fn(|_| zero_branch());
    let obs = obs_bits.iter().copied().collect();
    propagate_operator_string_ternary(
        &obs,
        &exc_bits.g().unwrap(),
        crate::trig::EvolutionMode::Unitary,
        &mut |tk, coeff, ops| {
            slots[tk as usize] = NumericTermGc { coeff, ops };
        },
    );
    slots
}

/// Check differential bits vs opt.
#[test]
fn differential_bits_vs_opt() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut cases = [0usize; 3]; // case1, case2 (mostly no overlap), and case3, as a coarse coverage check
    let mut checked = 0usize;
    for trial in 0..20000usize {
        let force_case1 = trial % 3 == 0;
        let norb = 6 + (trial % 3); // 6..8
        let (obs, exc) = gen_case(&mut rng, norb, force_case1);
        if obs.is_empty() {
            continue;
        }
        let res_opt = prop_operator_string(&obs, &exc);
        let obs_bits: Vec<GcOperator<SpinOrbitalBitString>> =
            obs.iter().map(GcOperator::from_op).collect();
        let exc_bits =
            GcOperator::<crate::basis::gc_operators::SpinOrbitalBitString>::from_op(&exc);
        let res_bits = capture_slots(&obs_bits, &exc_bits);
        if !res_opt.c1.is_zero() {
            cases[2] += 1;
        } else if !res_opt.c2.is_zero() {
            cases[0] += 1;
        }
        if exc.lower().iter().all(|a| {
            obs.iter()
                .filter(|o| o.is_g())
                .any(|o| o.upper().contains(a))
        }) {}

        for (name, a, b) in [
            ("c1", &res_opt.c1, &res_bits[0]),
            ("c2", &res_opt.c2, &res_bits[1]),
            ("s1", &res_opt.s1, &res_bits[2]),
            ("s2", &res_opt.s2, &res_bits[3]),
        ] {
            if let Err(e) = cmp_term(a, b) {
                panic!("trial {trial} field {name}: {e}\n obs={obs:?}\n exc={exc:?}");
            }
        }
        checked += 1;
    }
    eprintln!(
        "differential: checked {checked} trials; coverage proxy c3={} c2={}",
        cases[2], cases[0]
    );
    assert!(checked > 1000, "too few non-trivial trials: {checked}");
}

/// Explicit Case-1 (a ⊆ q ∧ b ⊆ p) check: the most sign-intricate branch (per-op G reorder +
/// new_prefactor). Confirms it is reached and exact.
#[test]
fn differential_case1_explicit() {
    for &gs in &[1i8, -1] {
        for &es in &[1i8, -1] {
            // G(gs)_{{2, 3}}^{{0, 1}}
            let obs = vec![Operator::G(GOperator {
                sign: gs,
                lower: vec![2, 3],
                upper: vec![0, 1],
            })];
            // G(es)_{{0}}^{{2}}
            let exc = Operator::G(GOperator {
                sign: es,
                lower: vec![0],
                upper: vec![2],
            });
            let res_opt = prop_operator_string(&obs, &exc);
            let obs_bits: Vec<GcOperator<SpinOrbitalBitString>> =
                obs.iter().map(GcOperator::from_op).collect();
            let res_bits = capture_slots(
                &obs_bits,
                &GcOperator::<crate::basis::gc_operators::SpinOrbitalBitString>::from_op(&exc),
            );
            assert!(
                !res_opt.c2.is_zero(),
                "expected case-1 c2 nonzero (gs={gs} es={es})"
            );
            for (n, a, b) in [
                ("c1", &res_opt.c1, &res_bits[0]),
                ("c2", &res_opt.c2, &res_bits[1]),
                ("s1", &res_opt.s1, &res_bits[2]),
                ("s2", &res_opt.s2, &res_bits[3]),
            ] {
                cmp_term(a, b).unwrap_or_else(|e| panic!("case1 gs={gs} es={es} {n}: {e}"));
            }
        }
    }
}

/// Compare wide indices, long strings, commuting strings, and zero propagation branches with the list reference.
#[test]
fn differential_wide_strings_and_zero_branches() {
    // Build reference operators with indices on both sides of the 64-bit word boundary.
    let g = |sign, lower: &[i64], upper: &[i64]| {
        Operator::new(true, sign, lower.to_vec(), upper.to_vec())
    };
    let c = |sign, lower: &[i64], upper: &[i64]| {
        Operator::new(false, sign, lower.to_vec(), upper.to_vec())
    };
    let cases = [
        (vec![], vec![1], vec![0]),
        (vec![g(-1, &[0], &[65])], vec![2], vec![67]),
        (
            vec![
                g(-1, &[0], &[1]),
                c(-1, &[4], &[5]),
                g(1, &[64], &[65]),
                c(1, &[70], &[71]),
            ],
            vec![1, 65],
            vec![0, 64],
        ),
        (
            vec![g(-1, &[0], &[1]), c(-1, &[4], &[5]), c(1, &[70], &[71])],
            vec![1, 4],
            vec![0, 5],
        ),
        (
            vec![c(-1, &[0], &[1]), c(1, &[4], &[5]), c(-1, &[70], &[71])],
            vec![1, 5],
            vec![0, 4],
        ),
        (vec![g(-1, &[0, 1], &[65, 66])], vec![0], vec![1]),
    ];

    // Check every trig_function branch for both relative signs of the excitation.
    for (operators, lower, upper) in cases {
        for sign in [-1, 1] {
            let excitation = g(sign, &lower, &upper);
            let expected = prop_operator_string(&operators, &excitation);
            let compact: Vec<_> = operators.iter().map(GcOperator::from_op).collect();
            let actual = capture_slots(
                &compact,
                &GcOperator::<crate::basis::gc_operators::SpinOrbitalBitString>::from_op(
                    &excitation,
                ),
            );
            for (name, reference, result) in [
                ("c1", &expected.c1, &actual[0]),
                ("c2", &expected.c2, &actual[1]),
                ("s1", &expected.s1, &actual[2]),
                ("s2", &expected.s2, &actual[3]),
            ] {
                cmp_term(reference, result).unwrap_or_else(|error| {
                    panic!("{name}: {error}\noperators={operators:?}\nexcitation={excitation:?}")
                });
            }
        }
    }
}
