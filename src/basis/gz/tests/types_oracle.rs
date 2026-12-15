//! Dense GZ matrices using the Jordan-Wigner helpers in [`crate::basis::gn::string::oracle`].
use crate::basis::gn::string::oracle::{Mat, bit, dagger, e_op, ident, matmul};
use crate::operator::ZString;
use num_complex::Complex;

/// Diagonal matrix of `Z^r = ∏_{i∈r}(1 − 2n̂_i)`: `±1` on every basis state, never zero (contrast
/// `n_matrix`, which is a projector).
pub(crate) fn z_matrix(r: &[usize], n: usize) -> Mat {
    let dim = 1usize << n;
    let mut m = vec![Complex::new(0.0, 0.0); dim * dim];
    for c in 0..dim {
        let odd = r.iter().filter(|&&i| bit(c, i)).count() % 2 == 1;
        m[c * dim + c] = Complex::new(if odd { -1.0 } else { 1.0 }, 0.0);
    }
    m
}

/// The matrix of one [`super::GzString`]: its G part (`E+E†` for `g_sign=+1`, `i(E−E†)` for
/// `g_sign=−1`, identity when there is no G) times `Z^z`.
pub(crate) fn gz_matrix<const W: usize>(op: &super::GzString<W>, n_so: usize) -> Mat {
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
    let z_idx: Vec<usize> = op.z.0.iter_bits().collect();
    let z_part = z_matrix(&z_idx, n_so);
    matmul(&g_part, &z_part, dim)
}

impl<const W: usize> crate::basis::gz::string::GzString<W> {
    /// The identity operator (no G, no Z).
    #[inline]
    pub fn identity() -> Self {
        use crate::spin_orbital_bit_string::SpinOrbitalBitString;
        Self {
            g_lower: SpinOrbitalBitString::empty(),
            g_upper: SpinOrbitalBitString::empty(),
            // Z_{∅} = I
            z: ZString(SpinOrbitalBitString::empty()),
            g_sign: 1,
        }
    }
}
