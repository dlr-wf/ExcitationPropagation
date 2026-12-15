use num_complex::Complex;
/// Stored coefficient type, while operator algebra computes prefactors in `Complex<f64>`.
pub(crate) trait Coeff:
    Copy + Clone + Send + Sync + Default + std::fmt::Debug + PartialEq + 'static
{
    /// Whether coefficients contain only real values.
    const IS_REAL: bool;
    /// Convert `z` to the stored coefficient type, taking its real part for real types.
    fn from_complex(z: Complex<f64>) -> Self;
    /// Check that `z` has a negligible imaginary part for real coefficients, even in release builds.
    /// Accept any prefactor for complex coefficients.
    fn validate_prefactor(z: Complex<f64>);
    /// Multiply the stored coefficient by a (validated) prefactor `z`. Real variants use only
    /// `z.re`, and the complex variant does the full multiply.
    fn mul_prefactor(self, z: Complex<f64>) -> Self;
    /// Multiply by a real scalar.
    fn mul_real(self, x: f64) -> Self;
    /// Sum two coefficients.
    fn add(self, rhs: Self) -> Self;
    /// Squared magnitude for coefficient truncation, always in `f64`.
    fn norm_sqr(self) -> f64;
    /// Return the real part as `f64` for energy evaluation.
    fn re(self) -> f64;
    /// Widen to `Complex<f64>` for the Python boundary (real variants set im = 0).
    fn to_complex(self) -> Complex<f64>;
}

/// Check that a prefactor's imaginary part is negligible compared with its real part.
/// Panics unless `|Im(z)| <= 1e-9 * (|Re(z)| + 1e-300)`.
#[inline]
fn assert_real(z: Complex<f64>) {
    // Allow a tiny absolute tolerance when the real part is zero.
    assert!(
        z.im.abs() <= 1e-9 * (z.re.abs() + 1e-300),
        "propagation prefactor has a non-negligible imaginary part ({z:?}). \
         Construct the terms with coeff_dtype=\"c64\" to use complex coefficients."
    );
}

impl Coeff for Complex<f64> {
    const IS_REAL: bool = false;
    /// Return the complex value unchanged.
    #[inline]
    fn from_complex(z: Complex<f64>) -> Self {
        z
    }
    /// Accept any prefactor because complex coefficients preserve its imaginary part.
    #[inline]
    fn validate_prefactor(_z: Complex<f64>) {}
    /// Multiply this coefficient by the supplied complex prefactor.
    #[inline]
    fn mul_prefactor(self, z: Complex<f64>) -> Self {
        self * z
    }
    /// Multiply this coefficient by the supplied real prefactor.
    #[inline]
    fn mul_real(self, x: f64) -> Self {
        self * x
    }
    /// Add the other value to this value and return the sum.
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    /// Return the squared magnitude of this coefficient.
    #[inline]
    fn norm_sqr(self) -> f64 {
        Complex::norm_sqr(&self)
    }
    /// Return the real part of this coefficient as f64.
    #[inline]
    fn re(self) -> f64 {
        self.re
    }
    /// Return this coefficient as a complex value with f64 parts.
    #[inline]
    fn to_complex(self) -> Complex<f64> {
        self
    }
}

impl Coeff for f64 {
    const IS_REAL: bool = true;
    /// Store the complex value, taking its real part for real coefficient types.
    #[inline]
    fn from_complex(z: Complex<f64>) -> Self {
        z.re
    }
    /// Check that the complex prefactor is valid for the stored coefficient type.
    #[inline]
    fn validate_prefactor(z: Complex<f64>) {
        assert_real(z);
    }
    /// Multiply this coefficient by the supplied complex prefactor.
    #[inline]
    fn mul_prefactor(self, z: Complex<f64>) -> Self {
        self * z.re
    }
    /// Multiply this coefficient by the supplied real prefactor.
    #[inline]
    fn mul_real(self, x: f64) -> Self {
        self * x
    }
    /// Add the other value to this value and return the sum.
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    /// Return the squared magnitude of this coefficient.
    #[inline]
    fn norm_sqr(self) -> f64 {
        self * self
    }
    /// Return the real part of this coefficient as f64.
    #[inline]
    fn re(self) -> f64 {
        self
    }
    /// Return this coefficient as a complex value with f64 parts.
    #[inline]
    fn to_complex(self) -> Complex<f64> {
        Complex::new(self, 0.0)
    }
}

impl Coeff for f32 {
    const IS_REAL: bool = true;
    /// Store the complex value, taking its real part for real coefficient types.
    #[inline]
    fn from_complex(z: Complex<f64>) -> Self {
        z.re as f32
    }
    /// Check that the complex prefactor is valid for the stored coefficient type.
    #[inline]
    fn validate_prefactor(z: Complex<f64>) {
        assert_real(z);
    }
    /// Multiply this coefficient by the supplied complex prefactor.
    #[inline]
    fn mul_prefactor(self, z: Complex<f64>) -> Self {
        self * (z.re as f32)
    }
    /// Multiply this coefficient by the supplied real prefactor.
    #[inline]
    fn mul_real(self, x: f64) -> Self {
        self * (x as f32)
    }
    /// Add the other value to this value and return the sum.
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    /// Return the squared magnitude of this coefficient.
    #[inline]
    fn norm_sqr(self) -> f64 {
        // Widen before squaring to avoid losing small magnitudes to f32 underflow.
        let v = self as f64;
        v * v
    }
    /// Return the real part of this coefficient as f64.
    #[inline]
    fn re(self) -> f64 {
        self as f64
    }
    /// Return this coefficient as a complex value with f64 parts.
    #[inline]
    fn to_complex(self) -> Complex<f64> {
        Complex::new(self as f64, 0.0)
    }
}
