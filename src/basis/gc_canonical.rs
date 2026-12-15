use crate::basis::gc_operators::{GcOperator, SpinOrbitalBitString};

/// Sort the indices in place and return the number of index swaps.
fn insertion_sort_count_swaps(arr: &mut [i64]) -> usize {
    let mut swaps = 0;
    for i in 1..arr.len() {
        let mut j = i;
        while j > 0 && arr[j - 1] > arr[j] {
            arr.swap(j - 1, j);
            swaps += 1;
            j -= 1;
        }
    }
    swaps
}

/// Sort and orient each operator in `ops` with [`sort_op_and_check_sign_flip`].
/// Return whether their combined coefficient sign changes, without reordering the operators.
pub fn sort_and_return_sign_flip_needed(ops: &mut [GcOperator<Vec<i64>>]) -> bool {
    ops.iter_mut()
        .fold(false, |flip, op| flip ^ sort_op_and_check_sign_flip(op))
}

/// Sort the lower and upper indices of `op` and orient its smallest index into lower.
/// Return whether sorting G indices or swapping a sign -1 operator changes its coefficient sign.
/// Leave the operator's relative sign unchanged.
pub fn sort_op_and_check_sign_flip(op: &mut GcOperator<Vec<i64>>) -> bool {
    // Borrow the ordered G/C indices before sorting and orienting them.
    let (sign, lower, upper, is_g) = match op {
        GcOperator::G(g) => (g.sign, &mut g.lower, &mut g.upper, true),
        GcOperator::C(c) => (c.sign, &mut c.lower, &mut c.upper, false),
    };

    // Orient the 2 index sets by their smallest indices before sorting within each set.
    let swap = lower.is_empty() || (!upper.is_empty() && upper.iter().min() < lower.iter().min());
    if swap {
        std::mem::swap(lower, upper);
    }

    // Count fermionic reorderings for G and only orientation changes for C.
    let odd = if is_g {
        (insertion_sort_count_swaps(lower) + insertion_sort_count_swaps(upper)) % 2 == 1
    } else {
        lower.sort();
        upper.sort();
        false
    };
    odd ^ (swap && sign == -1)
}

/// Orient the lower set to contain the smallest index, swapping it with upper if needed.
/// Return whether swapping a minus operator changes the coefficient sign.
pub(crate) fn canon_orient<const W: usize>(op: &mut GcOperator<SpinOrbitalBitString<W>>) -> bool {
    match op {
        GcOperator::G(g) => {
            crate::basis::g::canon_orient_indices(g.sign, &mut g.lower, &mut g.upper)
        }
        GcOperator::C(c) => {
            crate::basis::g::canon_orient_indices(c.sign, &mut c.lower, &mut c.upper)
        }
    }
}

/// Insert one `GcOperator` so the string stays ordered by each operator's smallest lower index (an
/// operator with an empty lower set has key `usize::MAX`, so it goes last). This is the `GcOperator`
/// version of [`insert_in_sorted`].
pub(crate) fn insert_in_sorted_bits<
    A: smallvec::Array<Item = GcOperator<SpinOrbitalBitString<W>>>,
    const W: usize,
>(
    sorted_vec: &mut smallvec::SmallVec<A>,
    value: GcOperator<SpinOrbitalBitString<W>>,
) {
    let key = value.lower().min();
    let pos = sorted_vec.partition_point(|o| o.lower().min() < key);
    sorted_vec.insert(pos, value);
}

/// Insert the operator by its first lower index into a sorted list.
/// Require nonempty lower lists on the inserted operator and all existing operators.
pub fn insert_in_sorted(
    sorted_vec: &mut Vec<GcOperator<Vec<i64>>>,
    sorted_value: GcOperator<Vec<i64>>,
) {
    let pos = match sorted_vec.binary_search_by(|probe| {
        probe
            .lower()
            .first()
            .unwrap()
            .cmp(sorted_value.lower().first().unwrap())
    }) {
        Ok(i) => i,
        Err(i) => i,
    };
    sorted_vec.insert(pos, sorted_value);
}

/// Check that every lower list is nonempty and both index lists are strictly increasing.
/// The first lower index must be smaller than the first upper index when upper is nonempty.
/// Operators must appear in nondecreasing first-lower-index order, and the empty operator string passes.
pub(crate) fn is_canonical_op_string(ops: &[GcOperator<Vec<i64>>]) -> bool {
    let increasing = |v: &[i64]| v.windows(2).all(|w| w[0] < w[1]);
    ops.iter().all(|o| {
        !o.lower().is_empty()
            && increasing(&o.lower())
            && increasing(&o.upper())
            && o.upper().first().map_or(true, |u| o.lower()[0] < *u)
    }) && ops.windows(2).all(|w| w[0].lower()[0] <= w[1].lower()[0])
}

/// Consume the G/C operator string `ops` and return its prefactor and canonical operator string.
/// Apply [`sort_op_and_check_sign_flip`] to each nonempty operator and order the resulting
/// operators with [`insert_in_sorted`], including coefficient sign changes in the prefactor.
/// Remove operators whose lower and upper index sets are both empty, multiplying the
/// prefactor by 2 for sign +1 or returning `None` for sign -1.
/// An empty input returns `Some((1.0, Vec::new()))`.
/// Expects operator signs +1 or -1.
pub(crate) fn canonicalize_op_string(
    ops: Vec<GcOperator<Vec<i64>>>,
) -> Option<(f64, Vec<GcOperator<Vec<i64>>>)> {
    // Include empty-operator contributions and orientation signs in the returned prefactor.
    let mut prefactor = 1.0;
    let mut out: Vec<GcOperator<Vec<i64>>> = Vec::with_capacity(ops.len());
    for mut op in ops {
        if op.lower().is_empty() && op.upper().is_empty() {
            if op.sign() == 1 {
                prefactor *= 2.0;
                continue;
            }
            return None;
        }
        if crate::basis::gc_canonical::sort_op_and_check_sign_flip(&mut op) {
            prefactor = -prefactor;
        }
        insert_in_sorted(&mut out, op);
    }

    // Check the resulting index ordering and operator ordering with is_canonical_op_string.
    debug_assert!(is_canonical_op_string(&out));
    Some((prefactor, out))
}
