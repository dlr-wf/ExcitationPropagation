use rayon::prelude::*;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Number of source terms that one worker claims at a time.
pub(crate) const BATCH: usize = 4096;

/// Return the number of source terms propagated per chunk.
/// Read a positive value from `EP_PROPAGATION_CHUNK_SIZE`, or use 20000000 when it is unset or invalid.
pub(crate) fn propagation_chunk_size() -> usize {
    std::env::var("EP_PROPAGATION_CHUNK_SIZE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(20_000_000)
}

/// Process `start..end` in batches, returning the state accumulated by each worker.
/// Each worker calls `initialize` once and receives disjoint ranges through `process`.
/// The caller must provide `start <= end` and `batch > 0`.
pub(crate) fn run_workers<State: Send>(
    start: usize,
    end: usize,
    batch: usize,
    initialize: impl Fn() -> State + Sync,
    process: impl Fn(&mut State, Range<usize>) + Sync,
) -> Vec<State> {
    // Share only the next unclaimed source position across the bounded set of workers.
    let cursor = AtomicUsize::new(start);
    let workers = rayon::current_num_threads().min((end - start).div_ceil(batch).max(1));
    // Keep each worker's state local while it claims and processes disjoint batches.
    (0..workers)
        .into_par_iter()
        .map(|_| {
            let mut state = initialize();
            loop {
                // Only unique batch positions are shared, so no state synchronization is needed.
                let start = cursor.fetch_add(batch, Ordering::Relaxed);
                if start >= end {
                    break;
                }
                process(&mut state, start..(start + batch).min(end));
            }
            state
        })
        .collect()
}

#[cfg(test)]
#[path = "tests/execution.rs"]
mod tests;
