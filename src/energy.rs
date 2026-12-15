/// Compensated energy sum and absolute contribution sum.
#[derive(Default)]
pub(crate) struct Accumulator {
    sum: f64,
    correction: f64,
    absolute: f64,
}
impl Accumulator {
    /// Add one operator's energy contribution.
    pub(crate) fn add(&mut self, value: f64) {
        self.absolute += value.abs();
        let next = self.sum + value;
        // Recover the rounding error using the larger addend to avoid losing small contributions.
        self.correction += if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;
    }
    /// Return the compensated sum and sum of magnitudes.
    pub(crate) fn finish(self) -> (f64, f64) {
        (self.sum + self.correction, self.absolute)
    }
}

/// Sum the reference contributions of all hash partitions in parallel and add `core_constant`.
/// `add_partition` adds the contributions of one hash partition to a fresh [`Accumulator`].
/// Return the energy and the sum of absolute contributions, which excludes `core_constant`.
pub(crate) fn sum_hash_partitions<T: Sync>(
    hash_partitions: &[T],
    core_constant: f64,
    add_partition: impl Fn(&T, &mut Accumulator) + Sync,
) -> (f64, f64) {
    use rayon::prelude::*;

    // Sum each hash partition independently before combining the partial sums.
    let (partial, abs_sum): (f64, f64) = hash_partitions
        .par_iter()
        .map(|hash_partition| {
            let mut accumulator = Accumulator::default();
            add_partition(hash_partition, &mut accumulator);
            accumulator.finish()
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));

    // Add the core constant to the energy while keeping its value out of the absolute sum.
    (core_constant + partial, abs_sum)
}
