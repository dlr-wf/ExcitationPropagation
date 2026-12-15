use crate::operator::NString;
use num_complex::Complex;

pub(crate) type Mat = Vec<Complex<f64>>; // row-major dim×dim, M[r*dim + c] = <r|M|c>

/// Build an identity matrix of the supplied dimension.
pub(crate) fn ident(dim: usize) -> Mat {
    let mut m = vec![Complex::new(0.0, 0.0); dim * dim];
    for i in 0..dim {
        m[i * dim + i] = Complex::new(1.0, 0.0);
    }
    m
}

/// Multiply the two square matrices using the supplied dimension.
pub(crate) fn matmul(a: &Mat, b: &Mat, dim: usize) -> Mat {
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
pub(crate) fn dagger(a: &Mat, dim: usize) -> Mat {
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
pub(crate) fn bit(c: usize, i: usize) -> bool {
    (c >> i) & 1 == 1
}

/// Fermionic sign from modes with index < i that are occupied in state `c`.
#[inline]
pub(crate) fn jw_sign(c: usize, i: usize) -> f64 {
    if (c & ((1usize << i) - 1)).count_ones() % 2 == 1 {
        -1.0
    } else {
        1.0
    }
}

/// Build the annihilation matrix for spin orbital i.
pub(crate) fn a_op(i: usize, dim: usize) -> Mat {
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
pub(crate) fn adag_op(i: usize, dim: usize) -> Mat {
    let mut m = vec![Complex::new(0.0, 0.0); dim * dim];
    for c in 0..dim {
        if !bit(c, i) {
            let cp = c | (1usize << i);
            m[cp * dim + c] = Complex::new(jw_sign(c, i), 0.0);
        }
    }
    m
}

/// `E_p^q = (∏_{i∈q} a†_i)(∏_{j∈p} a_j)`, operator strings taken in stored (increasing) index order.
pub(crate) fn e_op(p: &[i64], q: &[i64], n: usize) -> Mat {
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

/// Diagonal matrix that is 1 on basis states where every index in `s` is occupied, 0 elsewhere
/// (`N^s = ∏_{i∈s} n̂_i`).
pub(crate) fn n_matrix(s: &[usize], n: usize) -> Mat {
    let dim = 1usize << n;
    let mut m = vec![Complex::new(0.0, 0.0); dim * dim];
    for c in 0..dim {
        if s.iter().all(|&i| bit(c, i)) {
            m[c * dim + c] = Complex::new(1.0, 0.0);
        }
    }
    m
}

/// The matrix of one [`super::GnString`]: its G part (`E+E†` for `g_sign=+1`, `i(E-E†)` for
/// `g_sign=-1`, identity when there is no G) times `N^n`.
pub(crate) fn gn_matrix<const W: usize>(op: &super::GnString<W>, n_so: usize) -> Mat {
    let dim = 1usize << n_so;
    let g_part = if op.has_g() {
        let lower: Vec<i64> = op.g_lower.iter_bits().map(|i| i as i64).collect();
        let upper: Vec<i64> = op.g_upper.iter_bits().map(|i| i as i64).collect();
        let e = e_op(&lower, &upper, n_so);
        let ed = dagger(&e, dim);
        let mut m = vec![Complex::new(0.0, 0.0); dim * dim];
        if op.g_sign == 1 {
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
    } else {
        ident(dim)
    };
    let n_idx: Vec<usize> = op.n.0.iter_bits().collect();
    let n_part = n_matrix(&n_idx, n_so);
    matmul(&g_part, &n_part, dim)
}

impl<const W: usize> crate::basis::gn::string::GnString<W> {
    /// The identity operator (no G, no N).
    #[inline]
    pub fn identity() -> Self {
        use crate::spin_orbital_bit_string::SpinOrbitalBitString;
        Self {
            g_lower: SpinOrbitalBitString::empty(),
            g_upper: SpinOrbitalBitString::empty(),
            // N^{∅} = I
            n: NString(SpinOrbitalBitString::empty()),
            g_sign: 1,
        }
    }
}
