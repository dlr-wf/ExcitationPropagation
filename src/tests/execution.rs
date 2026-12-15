use super::*;

/// Check every source is claimed once across workers.
#[test]
fn every_source_is_claimed_once_across_workers() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let workers = pool.install(|| {
        run_workers(7, 30_007, 127, Vec::<usize>::new, |visited, range| {
            visited.extend(range)
        })
    });
    assert_eq!(workers.len(), 4);
    let mut visited: Vec<_> = workers.into_iter().flatten().collect();
    visited.sort_unstable();
    assert_eq!(visited, (7..30_007).collect::<Vec<_>>());
}

/// Check short chunks do not allocate idle worker terms.
#[test]
fn short_chunks_do_not_allocate_idle_worker_terms() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let workers = pool.install(|| {
        run_workers(5, 8, 4096, Vec::<usize>::new, |visited, range| {
            visited.extend(range)
        })
    });
    assert_eq!(workers, vec![vec![5, 6, 7]]);
}
