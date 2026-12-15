//! Check disjoint-operator string reduction against independent dense matrices.
use super::*;
use crate::basis::gc_operators::GcOperator;
use crate::basis::gc_operators::SpinOrbitalBitString;
use crate::operator::Operator;
use num_complex::Complex;

type Mat = Vec<Complex<f64>>; // row-major dim×dim, M[r*dim + c] = <r|M|c>

/// Build an identity matrix of the supplied dimension.
fn ident(dim: usize) -> Mat {
    let mut m = vec![Complex::new(0.0, 0.0); dim * dim];
    for i in 0..dim {
        m[i * dim + i] = Complex::new(1.0, 0.0);
    }
    m
}

/// Multiply the two square matrices using the supplied dimension.
fn matmul(a: &Mat, b: &Mat, dim: usize) -> Mat {
    let mut o = vec![Complex::new(0.0, 0.0); dim * dim];
    for r in 0..dim {
        for k in 0..dim {
            let ark = a[r * dim + k];
            if ark == Complex::new(0.0, 0.0) {
                continue;
            }
            for c in 0..dim {
                o[r * dim + c] += ark * b[k * dim + c];
            }
        }
    }
    o
}

/// Return the conjugate transpose of the square matrix.
fn dagger(a: &Mat, dim: usize) -> Mat {
    let mut o = vec![Complex::new(0.0, 0.0); dim * dim];
    for r in 0..dim {
        for c in 0..dim {
            o[c * dim + r] = a[r * dim + c].conj();
        }
    }
    o
}

/// Read spin orbital i from the determinant bits.
#[inline]
fn bit(c: usize, i: usize) -> bool {
    (c >> i) & 1 == 1
}

/// Fermionic sign from modes with index < i that are occupied in state `c`.
#[inline]
fn jw_sign(c: usize, i: usize) -> f64 {
    if (c & ((1usize << i) - 1)).count_ones() % 2 == 1 {
        -1.0
    } else {
        1.0
    }
}

/// Build the annihilation matrix for spin orbital i.
fn a_op(i: usize, dim: usize) -> Mat {
    let mut m = vec![Complex::new(0.0, 0.0); dim * dim];
    for c in 0..dim {
        if bit(c, i) {
            let cp = c & !(1usize << i);
            m[cp * dim + c] = Complex::new(jw_sign(c, i), 0.0);
        }
    }
    m
}

/// Build the creation matrix for spin orbital i.
fn adag_op(i: usize, dim: usize) -> Mat {
    let mut m = vec![Complex::new(0.0, 0.0); dim * dim];
    for c in 0..dim {
        if !bit(c, i) {
            let cp = c | (1usize << i);
            m[cp * dim + c] = Complex::new(jw_sign(c, i), 0.0);
        }
    }
    m
}

/// E_p^q = (∏_{i∈q} a†_i)(∏_{j∈p} a_j), operator strings taken in stored order.
fn e_op(p: &[i64], q: &[i64], n: usize) -> Mat {
    let dim = 1usize << n;
    let mut m = ident(dim);
    for &i in q {
        m = matmul(&m, &adag_op(i as usize, dim), dim);
    }
    for &j in p {
        m = matmul(&m, &a_op(j as usize, dim), dim);
    }
    m
}

/// Build the matrix of the supplied operator on the chosen spin orbital space.
fn op_matrix(op: &Operator, n: usize) -> Mat {
    let dim = 1usize << n;
    match op.is_g() {
        true => {
            let e = e_op(&op.lower(), &op.upper(), n);
            let ed = dagger(&e, dim);
            let mut m = vec![Complex::new(0.0, 0.0); dim * dim];
            if op.sign() == 1 {
                for k in 0..dim * dim {
                    m[k] = e[k] + ed[k];
                }
            } else {
                let i = Complex::new(0.0, 1.0);
                for k in 0..dim * dim {
                    m[k] = i * (e[k] - ed[k]);
                }
            }
            m
        }
        false => {
            let mut m = vec![Complex::new(0.0, 0.0); dim * dim];
            let lam = op.sign() as f64;
            for c in 0..dim {
                let q_occ = op.upper().iter().all(|&x| bit(c, x as usize));
                let p_emp = op.lower().iter().all(|&x| !bit(c, x as usize));
                let q_emp = op.upper().iter().all(|&x| !bit(c, x as usize));
                let p_occ = op.lower().iter().all(|&x| bit(c, x as usize));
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
    }
}

/// Multiply the matrices of the supplied operator string.
fn string_matrix(ops: &[Operator], n: usize) -> Mat {
    let dim = 1usize << n;
    let mut m = ident(dim);
    for op in ops {
        m = matmul(&m, &op_matrix(op, n), dim);
    }
    m
}

/// Sum the matrices of the reduced operator strings with their coefficients.
fn reduced_matrix(reduced: &[(f64, Vec<Operator>)], n: usize) -> Mat {
    let dim = 1usize << n;
    let mut acc = vec![Complex::new(0.0, 0.0); dim * dim];
    for (s, ops) in reduced {
        let m = string_matrix(ops, n);
        let sc = Complex::new(*s, 0.0);
        for k in 0..dim * dim {
            acc[k] += sc * m[k];
        }
    }
    acc
}

/// Build an operator from its kind, sign, and lower and upper indices.
fn op(op_kind: bool, sign: i8, lower: &[i64], upper: &[i64]) -> Operator {
    Operator::new(op_kind, sign, lower.to_vec(), upper.to_vec())
}

/// Assert `reduce_op_string` preserves the operator as a dense matrix.
fn assert_reduces(ops: Vec<Operator>, n: usize) {
    let dim = 1usize << n;
    let lhs = string_matrix(&ops, n);
    let ordered = ops
        .iter()
        .cloned()
        .map(GcOperator::try_from)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let reduced: Vec<_> = reduce_op_string(&ordered)
        .into_iter()
        .map(|(prefactor, ops)| (prefactor, ops.into_iter().map(Into::into).collect()))
        .collect();
    let rhs = reduced_matrix(&reduced, n);
    for k in 0..dim * dim {
        assert!(
            (lhs[k] - rhs[k]).norm() < 1e-9,
            "matrix mismatch at index {k}: lhs={:?} rhs={:?}\nops={:?}\nreduced={:?}",
            lhs[k],
            rhs[k],
            ops,
            reduced
        );
    }
    let ops_bits: Vec<GcOperator<SpinOrbitalBitString>> =
        ops.iter().map(GcOperator::from_op).collect();
    let reduced_bits: Vec<(f64, Vec<Operator>)> = reduce_op_string_bits(&ops_bits)
        .into_iter()
        .map(|(s, v)| (s, v.iter().map(|o| o.to_op()).collect()))
        .collect();
    let rhs_bits = reduced_matrix(&reduced_bits, n);
    for k in 0..dim * dim {
        assert!(
            (lhs[k] - rhs_bits[k]).norm() < 1e-9,
            "BITS matrix mismatch at {k}: lhs={:?} rhs_bits={:?}\nops={:?}\nreduced_bits={:?}",
            lhs[k],
            rhs_bits[k],
            ops,
            reduced_bits
        );
    }
}

/// Harness self-check: canonicalization is sign-consistent with our Jordan-Wigner representation.
#[test]
fn canon_matches_jw_convention() {
    for &sign in &[1i8, -1] {
        let mut o = op(true, sign, &[3], &[0]);
        let before = op_matrix(&o, 4);
        let mut gc = GcOperator::try_from(o).unwrap();
        let flip = canonicalize_operator(&mut gc);
        o = gc.into();
        let after = op_matrix(&o, 4);
        let dim = 1usize << 4;
        for k in 0..dim * dim {
            assert!(
                (before[k] - Complex::new(flip, 0.0) * after[k]).norm() < 1e-9,
                "canon sign mismatch (sign={sign}) at {k}"
            );
        }
    }
}

/// Check that reducing 2 C operators preserves their dense matrix.
#[test]
fn reduce_cc() {
    for &s1 in &[1i8, -1] {
        for &s2 in &[1i8, -1] {
            assert_reduces(
                vec![op(false, s1, &[0], &[1]), op(false, s2, &[2], &[3])],
                4,
            );
        }
    }
}

/// Check that reducing 2 G operators preserves their dense matrix.
#[test]
fn reduce_gg() {
    for &s1 in &[1i8, -1] {
        for &s2 in &[1i8, -1] {
            assert_reduces(vec![op(true, s1, &[0], &[1]), op(true, s2, &[2], &[3])], 4);
        }
    }
}

/// Check reduce gg multi index.
#[test]
fn reduce_gg_multi_index() {
    for &s2 in &[1i8, -1] {
        assert_reduces(
            vec![op(true, 1, &[0, 1], &[2, 3]), op(true, s2, &[4], &[5])],
            6,
        );
    }
}

/// Check that reducing a mixed C/G string preserves its dense matrix.
#[test]
fn reduce_cg() {
    for &sc in &[1i8, -1] {
        for &sg in &[1i8, -1] {
            assert_reduces(vec![op(false, sc, &[0], &[1]), op(true, sg, &[2], &[3])], 4);
            assert_reduces(vec![op(true, sg, &[2], &[3]), op(false, sc, &[0], &[1])], 4);
        }
    }
}

/// Check reduce len3 mixed.
#[test]
fn reduce_len3_mixed() {
    for &sg1 in &[1i8, -1] {
        for &sg2 in &[1i8, -1] {
            assert_reduces(
                vec![
                    op(true, sg1, &[0], &[1]),
                    op(false, -1, &[2], &[3]),
                    op(true, sg2, &[4], &[5]),
                ],
                6,
            );
        }
    }
}

/// Check reduce len3 ccg.
#[test]
fn reduce_len3_ccg() {
    assert_reduces(
        vec![
            op(false, 1, &[0], &[1]),
            op(false, -1, &[2], &[3]),
            op(true, -1, &[4], &[5]),
        ],
        6,
    );
}

/// Check reduce singletons.
#[test]
fn reduce_singletons() {
    assert_reduces(vec![op(false, -1, &[1], &[0])], 2);
    assert_reduces(vec![op(true, -1, &[3], &[0])], 4);
}

/// Check elementwise matrix agreement within the supplied tolerance.
fn assert_mat_eq(lhs: &Mat, rhs: &Mat, what: &str) {
    for k in 0..lhs.len() {
        assert!(
            (lhs[k] - rhs[k]).norm() < 1e-12,
            "{what}: mismatch at {k}: lhs={:?} rhs={:?}",
            lhs[k],
            rhs[k]
        );
    }
}

/// `canonicalize_op_string` keeps the operator and yields the form the symbolic engine assumes
/// (every lower set non-empty, indices sorted).
#[test]
fn canonicalize_op_string_preserves_matrix() {
    let strings = vec![
        vec![op(false, 1, &[], &[0, 2]), op(true, 1, &[1], &[3])],
        vec![op(false, -1, &[], &[3, 1]), op(true, -1, &[2], &[0])],
        vec![op(true, 1, &[1, 0], &[3, 2]), op(false, -1, &[5], &[])],
        vec![op(true, -1, &[4, 1], &[0, 5]), op(false, 1, &[3], &[2])],
        vec![op(false, -1, &[2, 0], &[]), op(false, 1, &[], &[1])],
    ];
    for ops in strings {
        let lhs = string_matrix(&ops, 6);
        let (prefactor, canon) = crate::basis::gc_canonical::canonicalize_op_string(
            ops.iter()
                .cloned()
                .map(GcOperator::try_from)
                .collect::<Result<Vec<_>, _>>()
                .unwrap(),
        )
        .unwrap();
        for o in &canon {
            assert!(
                !o.lower().is_empty(),
                "lower set empty after canonicalization: {canon:?}"
            );
            assert!(
                o.lower().windows(2).all(|w| w[0] < w[1])
                    && o.upper().windows(2).all(|w| w[0] < w[1])
            );
        }
        assert_mat_eq(
            &lhs,
            &reduced_matrix(
                &[(prefactor, canon.into_iter().map(Into::into).collect())],
                6,
            ),
            &format!("{ops:?}"),
        );
    }
    let (f, c) = crate::basis::gc_canonical::canonicalize_op_string(vec![
        GcOperator::try_from(op(false, 1, &[], &[])).unwrap(),
        GcOperator::try_from(op(true, 1, &[0], &[1])).unwrap(),
    ])
    .unwrap();
    assert_eq!((f, c.len()), (2.0, 1));
    assert!(
        crate::basis::gc_canonical::canonicalize_op_string(vec![
            GcOperator::try_from(op(true, -1, &[], &[])).unwrap()
        ])
        .is_none()
    );
}

/// exp(-iθ G) by Taylor series (‖θG‖ ≤ 2·0.7 here, so 40 terms are exact to ~1e-30).
fn exp_minus_i_theta(g: &Mat, theta: f64, dim: usize) -> Mat {
    let x: Mat = g.iter().map(|v| *v * Complex::new(0.0, -theta)).collect();
    let mut out = ident(dim);
    let mut term = ident(dim);
    for k in 1..40 {
        term = matmul(&term, &x, dim);
        let inv = 1.0 / k as f64;
        term.iter_mut().for_each(|v| *v *= inv);
        for i in 0..dim * dim {
            out[i] += term[i];
        }
    }
    out
}

/// Check symbolic propagation of noncanonical string matches dense.
#[test]
fn symbolic_propagation_of_noncanonical_string_matches_dense() {
    use crate::basis::gc_conversion::propagate_terms_gc;

    let n = 4;
    let dim = 1usize << n;
    let obs = vec![op(false, 1, &[], &[0, 2]), op(true, 1, &[1], &[3])];
    let gates = [
        op(true, -1, &[0, 1], &[2, 3]),
        op(true, -1, &[2], &[3]),
        op(true, -1, &[1], &[3]),
        op(true, -1, &[1], &[2]),
    ];
    let thetas = [0.3, 0.7, -0.45, 0.6];

    let mut expected = string_matrix(&obs, n);
    for (g, &t) in gates.iter().zip(thetas.iter()) {
        let u = exp_minus_i_theta(&op_matrix(g, n), t, dim);
        expected = matmul(&matmul(&dagger(&u, dim), &expected, dim), &u, dim);
    }

    let trig_values: Vec<crate::trig::TrigFunctionValues> = thetas
        .iter()
        .map(|&t| crate::trig::TrigFunctionValues::new(t))
        .collect();
    let raw_terms = || {
        let mut t = SymbolicTermsGc::<Complex<f64>>::empty();
        t.add(obs.clone(), crate::trig::TRIG_ROOT, Complex::new(1.0, 0.0));
        t
    };
    for (mode, raw) in [
        (Basis::Ternary, false),
        (Basis::Quinary, false),
        (Basis::Ternary, true),
        (Basis::Quinary, true),
    ] {
        let mut terms = if raw {
            raw_terms()
        } else {
            crate::basis::gc_conversion::prop_terms_from_op_strings([(
                obs.clone(),
                Complex::new(1.0, 0.0),
            )])
        };
        for (k, g) in gates.iter().enumerate() {
            terms = propagate_terms_gc(
                terms,
                g.clone(),
                k as u16,
                crate::truncation::CoefficientTruncationMode::Flat(0.0),
                mode,
            );
        }
        let mut got = vec![Complex::new(0.0, 0.0); dim * dim];
        for term in terms.iter() {
            let m = string_matrix(
                &term
                    .operators
                    .iter()
                    .map(crate::basis::gc_operators::GcOperator::to_op)
                    .collect::<Vec<_>>(),
                n,
            );
            let mut c = Complex::new(0.0, 0.0);
            for (coeff, &leaf) in term.coeffs.iter().zip(term.trig_leaves.iter()) {
                c += *coeff
                    * terms
                        .trig()
                        .evaluate_expression_with_trig_values(leaf, &trig_values);
            }
            for i in 0..dim * dim {
                got[i] += c * m[i];
            }
        }
        assert_mat_eq(&got, &expected, &format!("basis={mode:?} raw={raw}"));
    }
}
