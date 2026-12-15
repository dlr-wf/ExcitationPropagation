//! Read-only diagnostics over [`NumericTermsGz`] terms.

use crate::basis::gz::string::GzString;

use crate::basis::gz::numeric::NumericTermsGz;
use crate::coefficient::Coeff;
use rayon::prelude::*;

use crate::basis::statistics_hashing::{hash_spin_orbital_bits, mix64};

/// Return the dimension-normalized squared Hilbert-Schmidt norm of one GZ basis string.
/// The value is 1.0 without G, or `2^(1 - g_weight)` with G.
#[inline]
pub(crate) fn norm_weight_gz<const W: usize>(op: &GzString<W>) -> f64 {
    if op.has_g() {
        (2.0f64).powi(1 - op.g_weight() as i32)
    } else {
        1.0
    }
}

/// Term counts, coefficient sums, and Majorana-weight histograms for numeric GZ terms.
#[derive(Clone, Debug, Default)]
pub(crate) struct TermsStatsGz {
    pub n_terms: usize,
    /// Distinct `(g_sign, g_lower, g_upper)` triples.
    pub n_distinct_g: usize,
    /// Distinct Z index sets. Under a `MajoranaWeight(M)` threshold this is bounded by `Σ_{k ≤ M/2} C(n_so,
    /// k)`, so it stays small for small `M`.
    pub n_distinct_z: usize,
    /// `Σ |c|² · w(op)`, the dimension-normalized squared Hilbert-Schmidt norm.
    /// Exact unitary propagation conserves this value before truncation and rounding.
    pub hs_norm2: f64,
    /// `Σ |c|`, over all terms rather than the G-less subset that
    /// `numeric_hf_energy_with_cancellation_gz` reports.
    pub abs_sum: f64,
    /// Number of terms in each Majorana-weight bucket.
    pub w_count: Vec<u64>,
    /// Sum of coefficient magnitudes for each Majorana weight.
    pub w_abs: Vec<f64>,
    /// `Σ |c|² · w(op)` per bucket, so `Σ_b w_sq[b] ≈ hs_norm2`. Note the `w` prefactor: this is a
    /// norm contribution rather than an unweighted coefficient-square sum.
    pub w_sq: Vec<f64>,
}

/// Partial results for one hash partition, combined in partition order for thread-independent results.
#[derive(Clone)]
struct HashPartitionPartial {
    n_terms: usize,
    sum: f64,
    comp: f64,
    abs: f64,
    abs_comp: f64,
    w_count: Vec<u64>,
    w_abs: Vec<f64>,
    w_sq: Vec<f64>,
}

/// Inspect finished terms with one parallel pass over hash partitions.
pub(crate) fn terms_stats_gz<C: Coeff, const W: usize>(
    terms: &NumericTermsGz<C, W>,
    count_distinct: bool,
) -> TermsStatsGz {
    // Allow every Majorana weight from 0 through twice the spin-orbital count.
    let n_buckets = 2 * terms.n_spin_orbitals + 1;

    // Compute per-partition weight histograms and compensated coefficient sums.
    let partials: Vec<HashPartitionPartial> = terms
        .hash_partitions
        .par_iter()
        .map(|hash_partition| {
            let mut p = HashPartitionPartial {
                n_terms: hash_partition.len(),
                sum: 0.0,
                comp: 0.0,
                abs: 0.0,
                abs_comp: 0.0,
                w_count: vec![0u64; n_buckets],
                w_abs: vec![0.0f64; n_buckets],
                w_sq: vec![0.0f64; n_buckets],
            };
            for (op, coeff) in hash_partition.iter() {
                let n2 = coeff.norm_sqr();
                let a = n2.sqrt();
                let x = n2 * norm_weight_gz(op);
                let b = op.majorana_weight() as usize;
                debug_assert!(
                    b < n_buckets,
                    "majorana_weight {b} exceeds {n_buckets} buckets"
                );

                p.w_count[b] += 1;
                p.w_abs[b] += a;
                p.w_sq[b] += x;
                let t = p.sum + x;
                // Save rounding errors so small norm contributions are not lost in the sum.
                p.comp += if p.sum.abs() >= x.abs() {
                    (p.sum - t) + x
                } else {
                    (x - t) + p.sum
                };
                p.sum = t;

                let t = p.abs + a;
                p.abs_comp += if p.abs.abs() >= a.abs() {
                    (p.abs - t) + a
                } else {
                    (a - t) + p.abs
                };
                p.abs = t;
            }
            p
        })
        .collect();

    // Merge partition statistics in a fixed order for reproducible sums.
    let mut st = TermsStatsGz {
        w_count: vec![0u64; n_buckets],
        w_abs: vec![0.0f64; n_buckets],
        w_sq: vec![0.0f64; n_buckets],
        ..Default::default()
    };
    let (mut sum, mut comp, mut abs, mut abs_comp) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for p in &partials {
        st.n_terms += p.n_terms;
        sum += p.sum;
        comp += p.comp;
        abs += p.abs;
        abs_comp += p.abs_comp;
        for b in 0..n_buckets {
            st.w_count[b] += p.w_count[b];
            st.w_abs[b] += p.w_abs[b];
            st.w_sq[b] += p.w_sq[b];
        }
    }
    st.hs_norm2 = sum + comp;
    st.abs_sum = abs + abs_comp;

    // Compute distinct G and Z counts only when requested.
    if count_distinct {
        let (ng, nz) = distinct_g_and_z(terms);
        st.n_distinct_g = ng;
        st.n_distinct_z = nz;
    }
    st
}

/// Estimate distinct G and Z counts by sorting their hashes, which can collide.
fn distinct_g_and_z<C: Coeff, const W: usize>(terms: &NumericTermsGz<C, W>) -> (usize, usize) {
    let mut gh: Vec<u64> = Vec::with_capacity(terms.n_ops());
    let mut zh: Vec<u64> = Vec::with_capacity(terms.n_ops());
    for hash_partition in &terms.hash_partitions {
        for (op, _) in hash_partition.iter() {
            gh.push(mix64(
                hash_spin_orbital_bits(&op.g_lower.0, 0x1234_5678)
                    ^ hash_spin_orbital_bits(&op.g_upper.0, 0x9abc_def0)
                    ^ mix64(op.g_sign as u64),
            ));
            zh.push(hash_spin_orbital_bits(&op.z.0.0, 0x0f0f_0f0f));
        }
    }
    gh.par_sort_unstable();
    zh.par_sort_unstable();
    let count_runs = |v: &[u64]| -> usize {
        if v.is_empty() {
            return 0;
        }
        1 + v.windows(2).filter(|w| w[0] != w[1]).count()
    };
    (count_runs(&gh), count_runs(&zh))
}

/// Term counts, coefficient magnitude sums, and squared norm contributions grouped by G weight and Z weight.
#[derive(Clone, Debug, Default)]
pub(crate) struct JointHistGz {
    pub n_g: usize,
    pub n_z: usize,
    /// Term count per `(g_weight, z_weight)` cell. Integer, so this one is exactly reproducible.
    pub count: Vec<u64>,
    /// `Σ |c|` per cell. Divide by `count` for the mean coefficient magnitude.
    pub abs: Vec<f64>,
    /// `Σ |c|² · w(op)` per cell. These norm contributions sum to `hs_norm2`.
    pub sq: Vec<f64>,
}

impl JointHistGz {
    /// Create empty G and Z weight histograms of the requested sizes.
    fn zeros(n_g: usize, n_z: usize) -> Self {
        JointHistGz {
            n_g,
            n_z,
            count: vec![0u64; n_g * n_z],
            abs: vec![0.0f64; n_g * n_z],
            sq: vec![0.0f64; n_g * n_z],
        }
    }

    /// Add the supplied counts and histograms to this result.
    fn merge(mut self, o: JointHistGz) -> Self {
        for i in 0..self.count.len() {
            self.count[i] += o.count[i];
            self.abs[i] += o.abs[i];
            self.sq[i] += o.sq[i];
        }
        self
    }
}

/// One parallel pass building the joint weight histogram.
pub(crate) fn weight_joint_gz<C: Coeff, const W: usize>(
    terms: &NumericTermsGz<C, W>,
) -> JointHistGz {
    let n_g = terms.n_spin_orbitals + 1;
    let n_z = terms.n_spin_orbitals + 1;

    terms
        .hash_partitions
        .par_iter()
        .fold(
            || JointHistGz::zeros(n_g, n_z),
            |mut h, hash_partition| {
                for (op, coeff) in hash_partition.iter() {
                    let n2 = coeff.norm_sqr();
                    let (g, z) = (op.g_weight() as usize, op.z_weight() as usize);
                    debug_assert!(
                        g < n_g && z < n_z,
                        "weights ({g},{z}) exceed the {n_g}×{n_z} grid"
                    );
                    let i = g * n_z + z;
                    h.count[i] += 1;
                    h.abs[i] += n2.sqrt();
                    h.sq[i] += n2 * norm_weight_gz(op);
                }
                h
            },
        )
        .reduce(|| JointHistGz::zeros(n_g, n_z), JointHistGz::merge)
}

#[cfg(test)]
#[path = "tests/diagnostics.rs"]
mod tests;
