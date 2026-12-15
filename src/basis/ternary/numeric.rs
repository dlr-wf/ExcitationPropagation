//! Numeric propagation in the ternary basis.

use crate::basis::ternary::propagation_core::propagate_operator_string_ternary;
use crate::basis::ternary::string::TernaryString;
use crate::ci::space::CiView;
use crate::coefficient::Coeff;
use crate::operator::GOperator;
use crate::trig::EvolutionMode;
use crate::trig::{TrigFunctionValues, TrigKind};

use crate::basis::gc_ci::*;
use crate::basis::gc_operators::{GcOperator, SpinOrbitalBitString};
use crate::basis::gc_term_tables::NumericTermGc;
use crate::basis::gc_truncation::TruncationModeGc;
use crate::basis::gc_truncation::*;
use crate::basis::ternary::operator_table::OperatorStringIds;
use crate::basis::ternary::operator_table::OperatorTable;
use crate::hash_partition::HASH_PARTITIONS;
use crate::hash_partition::hash_partition_index;
use crate::truncation::CoefficientTruncationMode;
use crate::truncation::DoomMode;
use num_complex::Complex;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

/// A numeric coefficient and its ordered operator string.
#[derive(Clone, Debug)]
pub(crate) struct NumericTermTernary<C: Coeff> {
    pub(crate) ops: OperatorStringIds,
    pub(crate) coeff: C,
}

/// Numeric ternary terms and collision-checked lookups for 1 hash partition.
#[derive(Clone, Debug, Default)]
pub(crate) struct NumericHashPartitionTernary<C: Coeff> {
    pub(crate) terms: Vec<NumericTermTernary<C>>,
    pub(crate) op_table: FxHashMap<u64, u32>,
    pub(crate) op_overflow: FxHashMap<u64, SmallVec<[u32; 1]>>,
}

impl<C: Coeff> NumericHashPartitionTernary<C> {
    /// Add `coeff` to the term matching operator IDs `ops`, checking full contents after a hash match.
    /// Use `h`, the full content hash returned by the owning operator table, to select matching strings.
    /// New term positions must fit in u32.
    #[inline]
    pub(crate) fn insert_or_add_hashed(&mut self, ops: OperatorStringIds, coeff: C, h: u64) {
        // Index ternary strings by complete hashes and check collisions explicitly.
        match self.op_table.get(&h) {
            Some(&idx) => {
                let idx = idx as usize;
                if self.terms[idx].ops == ops {
                    self.terms[idx].coeff = self.terms[idx].coeff.add(coeff);
                    return;
                }
                if let Some(bucket) = self.op_overflow.get(&h) {
                    for &i2 in bucket {
                        if self.terms[i2 as usize].ops == ops {
                            self.terms[i2 as usize].coeff =
                                self.terms[i2 as usize].coeff.add(coeff);
                            return;
                        }
                    }
                }
                // Every term position must fit in its compact ID.
                debug_assert!(
                    self.terms.len() < u32::MAX as usize,
                    "hash partition term count exceeds u32 index"
                );
                let new_idx = self.terms.len() as u32;
                self.op_overflow.entry(h).or_default().push(new_idx);
                self.terms.push(NumericTermTernary { ops, coeff });
            }
            None => {
                // Every term position must fit in its compact ID.
                debug_assert!(
                    self.terms.len() < u32::MAX as usize,
                    "hash partition term count exceeds u32 index"
                );
                let idx = self.terms.len() as u32;
                self.op_table.insert(h, idx);
                self.terms.push(NumericTermTernary { ops, coeff });
            }
        }
    }

    /// Rebuild operator string lookups using the supplied operator table after term indices change.
    pub(crate) fn rebuild<const W: usize>(&mut self, operators: &OperatorTable<W>) {
        // Rebuild content-hash lookups for shared ternary operators.
        let mut table: FxHashMap<u64, u32> = FxHashMap::default();
        let mut overflow: FxHashMap<u64, SmallVec<[u32; 1]>> = FxHashMap::default();
        for (i, t) in self.terms.iter().enumerate() {
            let h = operators.operator_string_hash(&t.ops);
            // Every rebuilt term position must fit in its compact ID.
            debug_assert!(
                i < u32::MAX as usize,
                "hash partition term count exceeds u32 index"
            );
            match table.entry(h) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(i as u32);
                }
                std::collections::hash_map::Entry::Occupied(_) => {
                    overflow.entry(h).or_default().push(i as u32);
                }
            }
        }
        self.op_table = table;
        self.op_overflow = overflow;
    }
}

/// Numeric ternary hash partitions sharing a table of G and C operators.
#[derive(Clone, Debug)]
pub(crate) struct NumericTermsTernary<C: Coeff, const W: usize = 2> {
    pub(crate) hash_partitions: Vec<NumericHashPartitionTernary<C>>,
    pub(crate) operators: OperatorTable<W>,
}

impl<C: Coeff, const W: usize> NumericTermsTernary<C, W> {
    /// Create empty hash partitions and an empty operator string pool.
    pub(crate) fn empty() -> Self {
        Self {
            hash_partitions: (0..HASH_PARTITIONS)
                .map(|_| NumericHashPartitionTernary::default())
                .collect(),
            operators: OperatorTable::<W>::default(),
        }
    }

    /// Intern the G and C operators in `ops` and add `coeff` to its matching operator string.
    pub(crate) fn insert_or_add(
        &mut self,
        ops: impl IntoIterator<Item = GcOperator<SpinOrbitalBitString<W>>>,
        coeff: C,
    ) {
        let (operator_string, hash) = self.operators.intern_operator_string(ops);
        self.hash_partitions[hash_partition_index(hash)].insert_or_add_hashed(
            operator_string,
            coeff,
            hash,
        );
    }

    /// Count distinct stored operator strings.
    pub(crate) fn n_ops(&self) -> usize {
        self.hash_partitions.iter().map(|s| s.terms.len()).sum()
    }

    /// Copy numeric terms with operator IDs resolved in operator string order.
    pub(crate) fn all_terms(&self) -> impl Iterator<Item = NumericTermGc<C, W>> {
        self.hash_partitions
            .iter()
            .flat_map(|s| &s.terms)
            .map(|t| NumericTermGc {
                ops: self.operators.resolve(&t.ops),
                coeff: t.coeff,
            })
    }

    /// Truncate zero coefficients, rebuild affected lookups, and release unused shared operators.
    pub(crate) fn remove_zeros(&mut self) {
        for s in &mut self.hash_partitions {
            s.terms.retain(|t| t.coeff != C::default());
        }
        self.rebuild_op_table();
        self.compact_operators();
    }

    /// Rebuild hash partition lookups after term indices change.
    pub(crate) fn rebuild_op_table(&mut self) {
        use rayon::prelude::*;
        self.hash_partitions
            .par_iter_mut()
            .for_each(|s| s.rebuild(&self.operators));
    }

    /// Release unreferenced shared operators and replace their IDs.
    pub(crate) fn compact_operators(&mut self) {
        use rayon::prelude::*;
        // Mark referenced operators before compacting their shared table.
        let mut live = vec![false; self.operators.len()];
        for hash_partition in &self.hash_partitions {
            for term in &hash_partition.terms {
                OperatorTable::<W>::mark_live(&term.ops, &mut live);
            }
        }
        // Remap every string because compaction can change operator IDs.
        if let Some(ids) = self.operators.compact(&live) {
            self.hash_partitions
                .par_iter_mut()
                .for_each(|hash_partition| {
                    for term in &mut hash_partition.terms {
                        OperatorTable::<W>::remap(&mut term.ops, &ids);
                    }
                });
        }
    }
}

/// Propagate `ops` through `exc` using `trig_values`, passing surviving branches to `insert_branch`.
/// Multiply each branch prefactor and trig_function value by `source_coefficient`.
/// Apply weight, dooming, and coefficient truncation before passing a branch.
fn propagate_single_term_through_exc<C: Coeff, const W: usize>(
    ops: &TernaryString<W>,
    source_coefficient: C,
    exc: &GOperator<crate::basis::gc_operators::SpinOrbitalBitString<W>>,
    trig_values: TrigFunctionValues,
    coeff_truncation: CoefficientTruncationMode,
    dooming_index_sets: Option<&DoomingIndexSetsGc<W>>,
    ci_view: Option<&CiView<'_, W>>,
    ci_dooming_cache: &mut CiDoomingCacheGc<W>,
    truncation: TruncationModeGc,
    insert_branch: &mut impl FnMut(TernaryString<W>, C),
    evolution_mode: EvolutionMode,
) {
    // Check each propagation branch before passing it to the caller.
    let mut process_branch =
        |trig_kind: TrigKind, coeff: Complex<f64>, branch_operator_string: TernaryString<W>| {
            // Apply weight truncation if selected.
            // Operator-only checks run before calculating the branch coefficient.
            if truncation.is_term_truncated(&branch_operator_string) {
                return;
            }

            // Apply dooming when its index sets are provided.
            if let Some(dooming_index_sets) = dooming_index_sets {
                if term_is_doomed_gc(&branch_operator_string, dooming_index_sets) {
                    return;
                }
            }

            // Apply CI-dooming when ci_view is provided.
            if let Some(ci_view) = ci_view {
                if term_is_doomed_ci_gc(&branch_operator_string, &ci_view, ci_dooming_cache) {
                    return;
                }
            }

            // Calculate the branch coefficient from the input coefficient, prefactor, and trig_function.
            let coeff = evolution_mode.branch_prefactor(trig_kind, coeff);
            C::validate_prefactor(coeff);
            let trig_value = trig_values.get(trig_kind);
            let new_coeff = source_coefficient.mul_prefactor(coeff).mul_real(trig_value);

            // Apply coefficient truncation to the calculated branch coefficient.
            if coeff_truncation.is_branch_truncated(&branch_operator_string, new_coeff.norm_sqr()) {
                return;
            }

            // Pass the surviving branch to the caller.
            insert_branch(branch_operator_string, new_coeff);
        };

    // Generate the operator branches and check each one through process_branch.
    propagate_operator_string_ternary(ops, exc, evolution_mode, &mut process_branch);
}

/// Propagate numeric ternary strings through `exc` at `param_value`.
/// Apply coefficient and weight truncation, plus the selected structural or CI dooming rules.
/// Use `evolution_mode` to select the branch formulas and evaluate the corresponding trig_functions.
pub(crate) fn propagate_terms_through_exc<C: Coeff, const W: usize>(
    merged: NumericTermsTernary<C, W>,
    exc: GOperator<crate::basis::gc_operators::SpinOrbitalBitString<W>>,
    param_value: f64,
    coeff_truncation: CoefficientTruncationMode,
    future_generators: Option<&[GOperator<SpinOrbitalBitString<W>>]>,
    occupied_orbitals: Option<&[i64]>,
    ci_view: Option<CiView<'_, W>>,
    doom: DoomMode,
    truncation: TruncationModeGc,
    evolution_mode: EvolutionMode,
) -> NumericTermsTernary<C, W> {
    // Evaluate the trig_functions shared by all propagation branches.
    let trig_values = TrigFunctionValues::for_mode(param_value, evolution_mode);

    // Prepare the input terms and reference data for this propagation step.
    let mut merged = merged;
    let occupied: Option<Vec<u16>> =
        occupied_orbitals.map(|indices| indices.iter().map(|&index| index as u16).collect());

    // Construct dooming index sets only when a dooming mode is selected.
    let dooming_index_sets = if matches!(
        doom,
        DoomMode::Dooming | DoomMode::CIDooming | DoomMode::CIDoomingCoeff
    ) {
        DoomingIndexSetsGc::<W>::build(future_generators, occupied.as_deref())
    } else {
        None
    };

    // Snapshot source term positions and coefficients before merging new branches.
    let source_terms: Vec<(u32, u32)> = merged
        .hash_partitions
        .par_iter()
        .enumerate()
        .flat_map_iter(|(hash_partition_index, hash_partition)| {
            (0..hash_partition.terms.len() as u32)
                .map(move |term_index| (hash_partition_index as u32, term_index))
        })
        .collect();
    let source_count = source_terms.len();
    let source_coefficients: Vec<C> = source_terms
        .par_iter()
        .map(|&(hash_partition_index, term_index)| {
            merged.hash_partitions[hash_partition_index as usize].terms[term_index as usize].coeff
        })
        .collect();

    // Bound each source chunk and distribute its batches to workers.
    let chunk_size = crate::execution::propagation_chunk_size();

    // Propagate chunks with worker-local terms and CI caches.
    // Keep the G witnesses found by all workers for the check of all terms below.
    let mut saved_ci_results = CiDoomingCacheGc::<W>::default();
    for chunk_start in (0..source_count).step_by(chunk_size) {
        let chunk_end = (chunk_start + chunk_size).min(source_count);

        let (locals, ci_dooming_caches): (Vec<_>, Vec<_>) = crate::execution::run_workers(
            chunk_start,
            chunk_end,
            crate::execution::BATCH,
            || {
                (
                    NumericTermsTernary::<C, W>::empty(),
                    CiDoomingCacheGc::<W>::default(),
                )
            },
            |state, range| {
                let (local, ci_dooming_cache) = state;
                for source_index in range {
                    let (hash_partition_index, term_index) = source_terms[source_index];
                    let ops = merged.operators.resolve(
                        &merged.hash_partitions[hash_partition_index as usize].terms
                            [term_index as usize]
                            .ops,
                    );
                    if evolution_mode == EvolutionMode::Unitary && ops.is_empty() {
                        continue;
                    }
                    propagate_single_term_through_exc(
                        &ops,
                        source_coefficients[source_index],
                        &exc,
                        trig_values,
                        coeff_truncation,
                        dooming_index_sets.as_ref(),
                        ci_view.as_ref(),
                        ci_dooming_cache,
                        truncation,
                        &mut |branch_operator_string, branch_coefficient| {
                            local.insert_or_add(branch_operator_string, branch_coefficient)
                        },
                        evolution_mode,
                    );
                }
            },
        )
        .into_iter()
        .unzip();
        for ci_dooming_cache in ci_dooming_caches {
            saved_ci_results.merge_g_operator_witnesses(ci_dooming_cache);
        }

        // Group worker contributions by destination hash partition before merging.
        let mut hash_partition_major: Vec<Vec<NumericHashPartitionTernary<C>>> = (0
            ..HASH_PARTITIONS)
            .map(|_| Vec::with_capacity(locals.len()))
            .collect();
        for mut worker_terms in locals {
            let ids = merged.operators.import(&worker_terms.operators);
            worker_terms
                .hash_partitions
                .par_iter_mut()
                .for_each(|hash_partition| {
                    for term in &mut hash_partition.terms {
                        OperatorTable::<W>::remap(&mut term.ops, &ids);
                    }
                });
            for (hash_partition_index, hash_partition) in
                worker_terms.hash_partitions.into_iter().enumerate()
            {
                hash_partition_major[hash_partition_index].push(hash_partition);
            }
        }
        merged
            .hash_partitions
            .par_iter_mut()
            .zip(hash_partition_major.into_par_iter())
            .for_each(|(hash_partition, worker_hash_partitions)| {
                for worker_hash_partition in worker_hash_partitions {
                    for term in worker_hash_partition.terms {
                        let h = merged.operators.operator_string_hash(&term.ops);
                        hash_partition.insert_or_add_hashed(term.ops, term.coeff, h);
                    }
                }
            });
    }

    // Apply structural dooming to all terms when selected.
    if doom == DoomMode::Dooming {
        if let Some(dooming_index_sets) = dooming_index_sets.as_ref() {
            merged
                .hash_partitions
                .par_iter_mut()
                .for_each(|hash_partition| {
                    hash_partition.terms.retain(|term| {
                        !term_is_doomed_gc(&merged.operators.resolve(&term.ops), dooming_index_sets)
                    })
                });
            merged.rebuild_op_table();
        }
    }

    // Apply CI dooming to all terms when a matching ci_view is provided.
    if matches!(doom, DoomMode::CIDooming | DoomMode::CIDoomingCoeff) {
        if let (Some(ci_view), Some(dooming_index_sets)) =
            (ci_view.as_ref(), dooming_index_sets.as_ref())
        {
            // Search the G operators of each distinct string kept by structural dooming once,
            // then check every term against the saved witnesses.
            saved_ci_results.add_g_operator_witnesses(
                merged
                    .hash_partitions
                    .par_iter()
                    .flat_map_iter(|hash_partition| hash_partition.terms.iter())
                    .filter_map(|term| {
                        let ops = merged.operators.resolve(&term.ops);
                        (!term_is_doomed_gc(&ops, dooming_index_sets))
                            .then(|| g_operators_key_gc(&ops))
                    }),
                ci_view,
            );
            merged
                .hash_partitions
                .par_iter_mut()
                .for_each(|hash_partition| {
                    hash_partition.terms.retain(|term| {
                        let ops = merged.operators.resolve(&term.ops);
                        !term_is_doomed_gc(&ops, dooming_index_sets)
                            && !term_is_doomed_ci_from_saved_results_gc(
                                &ops,
                                ci_view,
                                &saved_ci_results,
                            )
                    });
                });
            merged.rebuild_op_table();
        }
    }

    // Release unreferenced shared operators after dooming truncates terms.
    if doom != DoomMode::Off {
        merged.compact_operators();
    }
    merged
}
