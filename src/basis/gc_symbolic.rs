//! Shared coefficient and expression operations for G/C operator strings.

use crate::basis::gc_operator_strings::OperatorStringStorage;
use crate::basis::gc_term_tables::{PendingTerm, SymbolicTermGc, SymbolicTermsStorageGc};
use crate::coefficient::Coeff;
use crate::trig::TrigFunction;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

/// Consume `pending`, merging equal operator strings and expression contributions into `merged`.
/// Add matching coefficients and append shared trig-expression nodes for new parent and trig_function pairs.
pub(super) fn merge_pending_contributions<
    C: Coeff,
    P: OperatorStringStorage<W>,
    S: crate::basis::gc_operators::GcOperatorString<W>,
    const W: usize,
>(
    merged: &mut SymbolicTermsStorageGc<C, P, W>,
    pending: Vec<PendingTerm<C, S>>,
) {
    // Group pending contributions by operator string and combine equal expression parents.
    let mut pending_by_operator_string: Vec<(u32, Vec<(u32, TrigFunction, C)>)> = pending
        .into_iter()
        .map(|pending_term| {
            let ops_id = merged.ops.intern_compact(pending_term.ops.operators());
            (ops_id, pending_term.expression_contributions)
        })
        .collect();
    pending_by_operator_string.sort_unstable_by_key(|(id, _)| *id);
    let mut operator_string_ranges: Vec<(usize, usize)> = Vec::new();
    let mut range_start = 0;
    while range_start < pending_by_operator_string.len() {
        let ops_id = pending_by_operator_string[range_start].0;
        let mut range_end = range_start + 1;
        while range_end < pending_by_operator_string.len()
            && pending_by_operator_string[range_end].0 == ops_id
        {
            range_end += 1;
        }
        operator_string_ranges.push((range_start, range_end));
        range_start = range_end;
    }
    let merged_contributions_by_operator_string: Vec<(u32, Vec<(u32, TrigFunction, C)>)> =
        operator_string_ranges
            .par_iter()
            .map(|&(range_start, range_end)| {
                let ops_id = pending_by_operator_string[range_start].0;
                let mut coefficients_by_expression: FxHashMap<(u32, u16), C> = FxHashMap::default();
                let mut expression_order: Vec<(u32, TrigFunction)> = Vec::new();
                for pending_index in range_start..range_end {
                    for &(parent_node_id, trig_function, coefficient) in
                        &pending_by_operator_string[pending_index].1
                    {
                        let key = (parent_node_id, trig_function.bits());
                        if let Some(coefficient_sum) = coefficients_by_expression.get_mut(&key) {
                            *coefficient_sum = coefficient_sum.add(coefficient);
                        } else {
                            coefficients_by_expression.insert(key, coefficient);
                            expression_order.push((parent_node_id, trig_function));
                        }
                    }
                }
                let out: Vec<(u32, TrigFunction, C)> = expression_order
                    .into_iter()
                    .filter_map(|(parent_node_id, trig_function)| {
                        let coefficient =
                            coefficients_by_expression[&(parent_node_id, trig_function.bits())];
                        (coefficient.norm_sqr() != 0.0).then_some((
                            parent_node_id,
                            trig_function,
                            coefficient,
                        ))
                    })
                    .collect();
                (ops_id, out)
            })
            .filter(|(_, out)| !out.is_empty())
            .collect();

    // Release grouped input buffers before allocating the expression lookup tables.
    drop(pending_by_operator_string);
    drop(operator_string_ranges);
    // Use a power-of-2 partition count to select a partition with bit operations.
    const EXPRESSION_HASH_PARTITIONS: usize = 64;
    /// Choose a hash partition from the parent expression parent_node_id and trig_function_bits.
    #[inline]
    fn hash_partition_of(parent_node_id: u32, trig_function_bits: u16) -> usize {
        let expression_hash = (parent_node_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((trig_function_bits as u64) << 17);
        (expression_hash >> 40) as usize & (EXPRESSION_HASH_PARTITIONS - 1)
    }
    let mut term_position_by_operator_string_id: FxHashMap<u32, usize> = FxHashMap::default();
    term_position_by_operator_string_id.reserve(merged.terms.len());
    for (term_position, term) in merged.terms.iter().enumerate() {
        term_position_by_operator_string_id.insert(term.ops_id, term_position);
    }
    let term_positions: Vec<usize> = merged_contributions_by_operator_string
        .iter()
        .map(
            |(ops_id, _)| match term_position_by_operator_string_id.get(ops_id) {
                Some(&term_position) => term_position,
                None => {
                    let term_position = merged.terms.len();
                    merged.terms.push(SymbolicTermGc {
                        ops_id: *ops_id,
                        coeffs: Vec::new(),
                        trig_leaves: Vec::new(),
                    });
                    term_position_by_operator_string_id.insert(*ops_id, term_position);
                    term_position
                }
            },
        )
        .collect();
    let worker_expression_hash_partitions: Vec<Vec<Vec<(u32, u16)>>> =
        merged_contributions_by_operator_string
            .par_iter()
            .fold(
                || {
                    (0..EXPRESSION_HASH_PARTITIONS)
                        .map(|_| Vec::new())
                        .collect::<Vec<Vec<(u32, u16)>>>()
                },
                |mut acc, (_, expression_contributions)| {
                    for &(parent_node_id, trig_function, _) in expression_contributions {
                        acc[hash_partition_of(parent_node_id, trig_function.bits())]
                            .push((parent_node_id, trig_function.bits()));
                    }
                    acc
                },
            )
            .collect();

    // Deduplicate new expression nodes independently in each hash partition.
    let hash_partition_maps: Vec<(FxHashMap<(u32, u16), u32>, Vec<TrigFunction>, Vec<u32>)> = (0
        ..EXPRESSION_HASH_PARTITIONS)
        .into_par_iter()
        .map(|hash_partition_index| {
            let entry_capacity: usize = worker_expression_hash_partitions
                .iter()
                .map(|worker_hash_partitions| worker_hash_partitions[hash_partition_index].len())
                .sum();
            let mut map: FxHashMap<(u32, u16), u32> =
                FxHashMap::with_capacity_and_hasher(entry_capacity, Default::default());
            let mut local_trig_functions: Vec<TrigFunction> = Vec::new();
            let mut local_parent_node_ids: Vec<u32> = Vec::new();
            for worker_hash_partitions in &worker_expression_hash_partitions {
                for &(parent_node_id, trig_function_bits) in
                    &worker_hash_partitions[hash_partition_index]
                {
                    map.entry((parent_node_id, trig_function_bits))
                        .or_insert_with(|| {
                            let local_node_id = local_trig_functions.len() as u32;
                            local_trig_functions.push(TrigFunction::from_bits(trig_function_bits));
                            local_parent_node_ids.push(parent_node_id);
                            local_node_id
                        });
                }
            }
            (map, local_trig_functions, local_parent_node_ids)
        })
        .collect();
    drop(worker_expression_hash_partitions);

    // Append each partition to the shared tree and record its global node offset.
    let mut first_node_id_by_hash_partition = [0u32; EXPRESSION_HASH_PARTITIONS];
    for (hash_partition_index, (_, local_trig_functions, local_parent_node_ids)) in
        hash_partition_maps.iter().enumerate()
    {
        first_node_id_by_hash_partition[hash_partition_index] = merged
            .trig
            .push_nodes(local_trig_functions, local_parent_node_ids);
    }

    // Add each hash partition's first node ID to its local IDs to locate leaves in merged.trig.
    let new_coefficients_and_leaves_by_term: Vec<(usize, Vec<C>, Vec<u32>)> =
        merged_contributions_by_operator_string
            .into_par_iter()
            .enumerate()
            .map(|(group_index, (_ops_id, expression_contributions))| {
                let term_position = term_positions[group_index];
                let mut coefficients = Vec::with_capacity(expression_contributions.len());
                let mut leaves = Vec::with_capacity(expression_contributions.len());
                for (parent_node_id, trig_function, coefficient) in expression_contributions {
                    let hash_partition_index =
                        hash_partition_of(parent_node_id, trig_function.bits());
                    let local_node_id = hash_partition_maps[hash_partition_index].0
                        [&(parent_node_id, trig_function.bits())];
                    leaves.push(
                        first_node_id_by_hash_partition[hash_partition_index] + local_node_id,
                    );
                    coefficients.push(coefficient);
                }
                (term_position, coefficients, leaves)
            })
            .collect();

    // Append new contributions to the existing terms, whose input expressions remain valid.
    for (term_position, mut coefficients, mut leaves) in new_coefficients_and_leaves_by_term {
        if merged.terms[term_position].coeffs.is_empty() {
            merged.terms[term_position].coeffs = std::mem::take(&mut coefficients);
            merged.terms[term_position].trig_leaves = std::mem::take(&mut leaves);
        } else {
            merged.terms[term_position].coeffs.append(&mut coefficients);
            merged.terms[term_position].trig_leaves.append(&mut leaves);
        }
    }
}
