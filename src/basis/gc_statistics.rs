//! Read-only diagnostics over [`NumericTermsGc`] terms, the C/G basis counterpart of
//! [`crate::basis::gz::statistics`].

use crate::basis::gc_operator_strings::OperatorStringStorage;
use crate::basis::gc_operators::SpinOrbitalBitString;
use crate::basis::quinary::numeric::NumericTermsQuinary;
use crate::basis::quinary::string::QuinaryString;
use crate::basis::ternary::numeric::{NumericTermTernary, NumericTermsTernary};

use rayon::prelude::*;

use crate::basis::gc_operators::GcOperator;

use crate::coefficient::Coeff;

use crate::basis::gc_term_tables::NumericTermsGc;

use crate::basis::gc_term_tables::SymbolicTermsGc;
use crate::basis::statistics_hashing::{hash_spin_orbital_bits, mix64};
use crate::trig::TrigKind;
use std::collections::HashMap;

/// Hash an operator's kind, sign, and index sets for approximate distinct counts.
/// Distinct operators can share a 64-bit hash.
#[inline]
fn mixed_hash_bitop<const W: usize>(op: &GcOperator<SpinOrbitalBitString<W>>) -> u64 {
    let tag = mix64((((!op.is_g()) as u64) << 8) ^ ((op.sign() as i64 + 1) as u64));
    mix64(
        hash_spin_orbital_bits(&op.lower().0, 0x1234_5678)
            ^ hash_spin_orbital_bits(&op.upper().0, 0x9abc_def0)
            ^ tag,
    )
}

/// Commutative hash of an operator collection.
#[inline]
fn hash_set<I: Iterator<Item = GcOperator<SpinOrbitalBitString<W>>>, const W: usize>(it: I) -> u64 {
    let mut acc: u64 = 0;
    let mut n: u64 = 0;
    for op in it {
        acc = acc.wrapping_add(mix64(mixed_hash_bitop(&op)));
        n += 1;
    }
    mix64(acc ^ mix64(n).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

/// Combine the C and G collection hashes, keeping their operator kinds distinct.
#[inline]
fn hash_pair(c_key: u64, g_key: u64) -> u64 {
    mix64(mix64(c_key ^ 0xa5a5_a5a5_a5a5_a5a5) ^ mix64(g_key ^ 0x5a5a_5a5a_5a5a_5a5a))
}

/// Counts and memory sizes for C/G terms and their shared operators.
#[derive(Clone, Debug, Default)]
pub(crate) struct TermsStatsGc {
    /// Stored operator strings, i.e. `n_ops()`. Each is a distinct string by construction, because the
    /// operator table uses it as a key.
    pub n_terms: usize,
    /// `len_hist[l]` = strings holding exactly `l` operators. Index 0 counts the identity string,
    /// which propagation can produce.
    pub len_hist: Vec<u64>,
    /// C-length and G-length summed over all strings. `n_slots_c + n_slots_g` equals `Σ_l l
    /// · len_hist[l]`.
    pub n_slots_c: usize,
    pub n_slots_g: usize,
    /// Distinct G and C operators appearing anywhere in the terms.
    /// Dividing n_slots_c or n_slots_g by the corresponding distinct count gives the average uses per operator.
    pub n_distinct_c_ops: usize,
    pub n_distinct_g_ops: usize,
    /// Distinct C-projections and G-projections of the stored strings, as unordered collections.
    /// The empty projection (a string with no operator of that kind) counts as one distinct value.
    pub n_distinct_c_proj: usize,
    pub n_distinct_g_proj: usize,
    /// Distinct `(C-projection, G-projection)` pairs, which are distinct operators, counting two orderings
    /// of the same operators as one.
    pub n_distinct_unordered: usize,
    /// Operator slots summed over the *distinct* projections, not over the terms.
    pub n_slots_in_c_proj: usize,
    pub n_slots_in_g_proj: usize,
    /// Strings with no C operator and strings with no G operator.
    /// The identity string increments both counts, so their sum can exceed n_terms.
    pub n_terms_no_c: usize,
    pub n_terms_no_g: usize,
    /// Entries in the operator-string lookup tables.
    pub n_index_entries: usize,
    /// Additional term positions saved for equal complete hashes in ternary lookup tables.
    pub n_overflow_entries: usize,
    /// Real sizes, so the byte model downstream uses the actual layout rather than an assumed one.
    pub bitop_bytes: usize,
    pub opstring_bytes: usize,
    pub term_bytes: usize,
    /// Number of operators or operator IDs stored inline before an operator string allocates heap space.
    pub opstring_inline_cap: usize,
}

/// Per-string sizes and trig_function counts for symbolic GC terms.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct SymbolicTermsStatsGc {
    pub n_pairs_list: Vec<usize>,
    pub op_lengths_list: Vec<usize>,
    pub op_weights_list: Vec<usize>,
    pub op_lens_minus_weights_list: Vec<i64>,
    pub trig_function_counts_by_string_length: HashMap<usize, HashMap<String, usize>>,
    pub trig_function_counts_by_total_weight: HashMap<usize, HashMap<String, usize>>,
    pub trig_function_counts_by_length_minus_weight: HashMap<i64, HashMap<String, usize>>,
}

/// Count symbolic string sizes and trig_functions directly from compact operators.
pub(crate) fn symbolic_terms_stats_gc<C: Coeff, const W: usize>(
    t: &SymbolicTermsGc<C, W>,
) -> SymbolicTermsStatsGc {
    // Read each compact string once for its length and total index count.
    let mut n_pairs_list = Vec::with_capacity(t.n_ops());
    let mut op_lengths_list = Vec::with_capacity(t.n_ops());
    let mut op_weights_list = Vec::with_capacity(t.n_ops());
    let mut op_lens_minus_weights_list = Vec::with_capacity(t.n_ops());
    for term in t.iter() {
        let (length, weight) =
            term.operators
                .iter()
                .copied()
                .fold((0usize, 0usize), |(length, weight), op| {
                    (
                        length + 1,
                        weight + (op.lower().count() + op.upper().count()) as usize,
                    )
                });
        n_pairs_list.push(term.n_pairs());
        op_lengths_list.push(length);
        op_weights_list.push(weight);
        op_lens_minus_weights_list.push(length as i64 - weight as i64);
    }

    // Group trig_function counts using the string sizes already calculated.
    let mut trig_function_counts_by_string_length: HashMap<usize, HashMap<String, usize>> =
        HashMap::new();
    let mut trig_function_counts_by_total_weight: HashMap<usize, HashMap<String, usize>> =
        HashMap::new();
    let mut trig_function_counts_by_length_minus_weight: HashMap<i64, HashMap<String, usize>> =
        HashMap::new();

    for (index, term) in t.iter().enumerate() {
        let l = op_lengths_list[index];
        let w = op_weights_list[index];
        let lmw = op_lens_minus_weights_list[index];

        for &leaf in term.trig_leaves {
            for f in t.trig().materialize(leaf) {
                let kind = match f.kind() {
                    TrigKind::C1 => "C1",
                    TrigKind::C2 => "C2",
                    TrigKind::S1 => "S1",
                    TrigKind::S2 => "S2",
                };
                *trig_function_counts_by_string_length
                    .entry(l)
                    .or_default()
                    .entry(kind.to_string())
                    .or_insert(0) += 1;
                *trig_function_counts_by_total_weight
                    .entry(w)
                    .or_default()
                    .entry(kind.to_string())
                    .or_insert(0) += 1;
                *trig_function_counts_by_length_minus_weight
                    .entry(lmw)
                    .or_default()
                    .entry(kind.to_string())
                    .or_insert(0) += 1;
            }
        }
    }

    // Return per-string sizes and grouped trig_function counts.
    SymbolicTermsStatsGc {
        n_pairs_list,
        op_lengths_list,
        op_weights_list,
        op_lens_minus_weights_list,
        trig_function_counts_by_string_length,
        trig_function_counts_by_total_weight,
        trig_function_counts_by_length_minus_weight,
    }
}

/// One hash partition's contribution. Hashes are collected per hash partition and concatenated, so the parallel pass
/// allocates no shared state.
#[derive(Default)]
struct HashPartitionPartial {
    n_terms: usize,
    len_hist: Vec<u64>,
    n_slots_c: usize,
    n_slots_g: usize,
    n_terms_no_c: usize,
    n_terms_no_g: usize,
    n_index_entries: usize,
    n_overflow_entries: usize,
    c_ops: Vec<u64>,
    g_ops: Vec<u64>,
    /// Hash and string length after selecting only C operators or only G operators.
    /// Save the length here to sum operator counts without reading the terms again.
    c_proj: Vec<(u64, u32)>,
    g_proj: Vec<(u64, u32)>,
    unordered: Vec<u64>,
}

/// Longest operator string the length histogram can hold before it grows. Reduced strings are ≤ 2,
/// and unreduced ones usually stay well under this. The histogram grows on demand, so this is
/// only a starting size.
const LEN_HIST_INIT: usize = 16;

/// Inspect finished numeric terms with one parallel pass over hash partitions.
pub(crate) fn terms_stats_gc<C: Coeff, const W: usize>(
    terms: &NumericTermsGc<C, W>,
    count_distinct: bool,
) -> TermsStatsGc {
    match terms {
        NumericTermsGc::<C, W>::Ternary(t) => terms_stats_ternary(t, count_distinct),
        NumericTermsGc::<C, W>::Quinary(t) => terms_stats_quinary(t, count_distinct),
    }
}

/// Inspect ternary numeric strings through their shared operator table.
fn terms_stats_ternary<C: Coeff, const W: usize>(
    terms: &NumericTermsTernary<C, W>,
    count_distinct: bool,
) -> TermsStatsGc {
    let partials = terms
        .hash_partitions
        .par_iter()
        .map(|partition| {
            summarize_numeric_partition(
                partition
                    .terms
                    .iter()
                    .map(|term| terms.operators.iter(&term.ops)),
                partition.terms.len(),
                partition.op_table.len(),
                partition
                    .op_overflow
                    .values()
                    .map(|bucket| bucket.len())
                    .sum(),
                count_distinct,
            )
        })
        .collect();
    finish_numeric_statistics::<W>(
        partials,
        count_distinct,
        std::mem::size_of::<crate::basis::ternary::operator_table::OperatorStringIds>(),
        std::mem::size_of::<NumericTermTernary<C>>(),
    )
}

/// Inspect complete quinary strings and their position-table entries.
fn terms_stats_quinary<C: Coeff, const W: usize>(
    terms: &NumericTermsQuinary<C, W>,
    count_distinct: bool,
) -> TermsStatsGc {
    let partials = terms
        .hash_partitions
        .par_iter()
        .map(|partition| {
            summarize_numeric_partition(
                partition.iter().map(|(op, _)| op.operators()),
                partition.len(),
                partition.len(),
                0,
                count_distinct,
            )
        })
        .collect();
    finish_numeric_statistics::<W>(
        partials,
        count_distinct,
        std::mem::size_of::<QuinaryString<W>>(),
        std::mem::size_of::<(QuinaryString<W>, C)>(),
    )
}

/// Count the strings, operator occurrences, and lookup entries supplied by 1 numeric partition.
/// Calculate distinct-count hashes only when `count_distinct` is true.
fn summarize_numeric_partition<I, J, const W: usize>(
    strings: I,
    n_terms: usize,
    n_index_entries: usize,
    n_overflow_entries: usize,
    count_distinct: bool,
) -> HashPartitionPartial
where
    I: Iterator<Item = J>,
    J: Iterator<Item = GcOperator<SpinOrbitalBitString<W>>> + Clone,
{
    let mut p = HashPartitionPartial {
        len_hist: vec![0u64; LEN_HIST_INIT],
        ..Default::default()
    };
    p.n_terms = n_terms;
    p.n_index_entries = n_index_entries;
    p.n_overflow_entries = n_overflow_entries;
    for operators in strings {
        let l = operators.clone().count();
        if l >= p.len_hist.len() {
            p.len_hist.resize(l + 1, 0);
        }
        p.len_hist[l] += 1;

        let (mut n_c, mut n_g) = (0usize, 0usize);
        for op in operators.clone() {
            match op.is_g() {
                false => n_c += 1,
                true => n_g += 1,
            }
            if count_distinct {
                let h = mixed_hash_bitop(&op);
                match op.is_g() {
                    false => p.c_ops.push(h),
                    true => p.g_ops.push(h),
                }
            }
        }
        p.n_slots_c += n_c;
        p.n_slots_g += n_g;
        if n_c == 0 {
            p.n_terms_no_c += 1;
        }
        if n_g == 0 {
            p.n_terms_no_g += 1;
        }

        if count_distinct {
            let ck = hash_set(operators.clone().filter(|o| !o.is_g()));
            let gk = hash_set(operators.clone().filter(|o| o.is_g()));
            p.c_proj.push((ck, n_c as u32));
            p.g_proj.push((gk, n_g as u32));
            p.unordered.push(hash_pair(ck, gk));
        }
    }
    p
}

/// Combine `partials` and report the supplied string and term representation sizes.
/// Calculate distinct counts only when `count_distinct` is true.
fn finish_numeric_statistics<const W: usize>(
    mut partials: Vec<HashPartitionPartial>,
    count_distinct: bool,
    opstring_bytes: usize,
    term_bytes: usize,
) -> TermsStatsGc {
    // Combine partition counts and report the sizes of the stored Rust representations.
    let mut st = TermsStatsGc {
        len_hist: vec![0u64; LEN_HIST_INIT],
        bitop_bytes: std::mem::size_of::<GcOperator<SpinOrbitalBitString<W>>>(),
        opstring_bytes,
        term_bytes,
        opstring_inline_cap: 2,
        ..Default::default()
    };
    for p in &partials {
        st.n_terms += p.n_terms;
        st.n_slots_c += p.n_slots_c;
        st.n_slots_g += p.n_slots_g;
        st.n_terms_no_c += p.n_terms_no_c;
        st.n_terms_no_g += p.n_terms_no_g;
        st.n_index_entries += p.n_index_entries;
        st.n_overflow_entries += p.n_overflow_entries;
        if p.len_hist.len() > st.len_hist.len() {
            st.len_hist.resize(p.len_hist.len(), 0);
        }
        for (i, v) in p.len_hist.iter().enumerate() {
            st.len_hist[i] += v;
        }
    }

    // Count distinct operators and C/G parts only when requested.
    if count_distinct {
        /// Count distinct values in the sorted input.
        fn count_runs(v: &[u64]) -> usize {
            if v.is_empty() {
                0
            } else {
                1 + v.windows(2).filter(|w| w[0] != w[1]).count()
            }
        }

        let mut count_of = |pick: fn(&mut HashPartitionPartial) -> &mut Vec<u64>| -> usize {
            let total: usize = partials.iter_mut().map(|p| pick(p).len()).sum();
            let mut v: Vec<u64> = Vec::with_capacity(total);
            for p in partials.iter_mut() {
                v.append(pick(p)); // moves the elements out and leaves the hash_partition's vector empty
                pick(p).shrink_to_fit();
            }
            v.par_sort_unstable();
            count_runs(&v)
        };
        st.n_distinct_c_ops = count_of(|p| &mut p.c_ops);
        st.n_distinct_g_ops = count_of(|p| &mut p.g_ops);
        st.n_distinct_unordered = count_of(|p| &mut p.unordered);
        let mut count_and_cost =
            |pick: fn(&mut HashPartitionPartial) -> &mut Vec<(u64, u32)>| -> (usize, usize) {
                let total: usize = partials.iter_mut().map(|p| pick(p).len()).sum();
                let mut v: Vec<(u64, u32)> = Vec::with_capacity(total);
                for p in partials.iter_mut() {
                    v.append(pick(p));
                    pick(p).shrink_to_fit();
                }
                v.par_sort_unstable();
                if v.is_empty() {
                    return (0, 0);
                }
                let mut n = 1usize;
                let mut slots = v[0].1 as usize;
                for w in v.windows(2) {
                    if w[0].0 != w[1].0 {
                        n += 1;
                        slots += w[1].1 as usize;
                    }
                }
                (n, slots)
            };
        let (nc, sc) = count_and_cost(|p| &mut p.c_proj);
        let (ng, sg) = count_and_cost(|p| &mut p.g_proj);
        st.n_distinct_c_proj = nc;
        st.n_slots_in_c_proj = sc;
        st.n_distinct_g_proj = ng;
        st.n_slots_in_g_proj = sg;
    }

    st
}

/// Print duplicate trig leaves within each term to stderr and report their total count.
/// Limit printed duplicates to `max_groups`, or print all when it is 0.
pub fn debug_duplicate_trig_pairs<C: Coeff, const W: usize>(
    merged: &SymbolicTermsGc<C, W>,
    max_groups: usize,
) {
    let mut total_collisions: usize = 0;
    let mut printed: usize = 0;

    for (slot_idx, term) in merged.iter().enumerate() {
        let n = term.n_pairs();
        let mut seen: HashMap<u32, usize> = HashMap::with_capacity(n);
        for i in 0..n {
            let leaf = term.trig_leaves[i];
            if let Some(&first) = seen.get(&leaf) {
                total_collisions += 1;
                if max_groups == 0 || printed < max_groups {
                    eprintln!(
                        "[slot {slot_idx}] dup leaf {leaf} | pair[{first}] coeff={:?}  pair[{i}] coeff={:?}",
                        term.coeffs[first], term.coeffs[i],
                    );
                    printed += 1;
                }
            } else {
                seen.insert(leaf, i);
            }
        }
    }
    eprintln!("--- duplicate trig pairs: {total_collisions} total ({printed} printed) ---");
}

#[cfg(test)]
#[path = "tests/gc_diagnostics.rs"]
mod tests;
