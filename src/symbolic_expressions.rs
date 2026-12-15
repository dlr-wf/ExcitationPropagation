//! Symbolic coefficient and trig-expression operations shared by operator representations.
use crate::coefficient::Coeff;
use crate::trig::TrigFunction;
use crate::trig::TrigTree;
use num_complex::Complex;
use rustc_hash::FxHashMap;

/// Coefficients paired with trig-expression leaf IDs for one operator string.
#[derive(Clone, Debug)]
pub(crate) struct SymbolicCoefficients<C: Coeff> {
    leaves: Vec<u32>,
    coefficients: Vec<C>,
}

impl<C: Coeff> Default for SymbolicCoefficients<C> {
    /// Create an empty list of coefficient and leaf pairs.
    fn default() -> Self {
        Self {
            leaves: Vec::new(),
            coefficients: Vec::new(),
        }
    }
}

impl<C: Coeff> SymbolicCoefficients<C> {
    /// Visit expression leaves with their coefficients in matching order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&u32, &C)> {
        self.leaves.iter().zip(&self.coefficients)
    }

    /// Borrow the expression leaf IDs in coefficient order.
    pub(crate) fn leaves(&self) -> &[u32] {
        &self.leaves
    }

    /// Borrow coefficients in expression leaf order.
    pub(crate) fn coefficients(&self) -> &[C] {
        &self.coefficients
    }

    /// Return the number of coefficient and leaf pairs.
    pub(crate) fn len(&self) -> usize {
        self.leaves.len()
    }

    /// Borrow the coefficients for checks that do not use their leaves.
    #[cfg(test)]
    pub(crate) fn values(&self) -> impl Iterator<Item = &C> {
        self.coefficients.iter()
    }

    /// Borrow coefficients mutably without changing their paired leaves.
    #[cfg(test)]
    pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut C> {
        self.coefficients.iter_mut()
    }

    /// Remove every coefficient and leaf pair.
    pub(crate) fn clear(&mut self) {
        self.leaves.clear();
        self.coefficients.clear();
    }

    /// Add `coefficient` to `leaf`, inserting a pair if the leaf is absent.
    pub(crate) fn add(&mut self, leaf: u32, coefficient: C) {
        if let Some(index) = self.leaves.iter().position(|&id| id == leaf) {
            self.coefficients[index] = self.coefficients[index].add(coefficient);
        } else {
            self.leaves.push(leaf);
            self.coefficients.push(coefficient);
        }
    }

    /// Truncate pairs whose squared coefficient magnitude is at or below `threshold`.
    pub(crate) fn truncate(&mut self, threshold: f64) {
        let mut write = 0;
        for read in 0..self.leaves.len() {
            if self.coefficients[read] != C::default()
                && (threshold == 0.0 || self.coefficients[read].norm_sqr() > threshold)
            {
                self.leaves[write] = self.leaves[read];
                self.coefficients[write] = self.coefficients[read];
                write += 1;
            }
        }
        self.leaves.truncate(write);
        self.coefficients.truncate(write);
    }

    /// Remove pairs whose coefficients are exactly zero.
    fn remove_zeros(&mut self) {
        let mut write = 0;
        for read in 0..self.leaves.len() {
            if self.coefficients[read].norm_sqr() != 0.0 {
                self.leaves[write] = self.leaves[read];
                self.coefficients[write] = self.coefficients[read];
                write += 1;
            }
        }
        self.leaves.truncate(write);
        self.coefficients.truncate(write);
    }
}

impl<C: Coeff> IntoIterator for SymbolicCoefficients<C> {
    type Item = (u32, C);
    type IntoIter = std::iter::Zip<std::vec::IntoIter<u32>, std::vec::IntoIter<C>>;

    /// Consume the paired leaves and coefficients in matching order.
    fn into_iter(self) -> Self::IntoIter {
        self.leaves.into_iter().zip(self.coefficients)
    }
}

/// Coefficients indexed by operators and shared trig-expression leaves.
#[derive(Clone, Debug)]
pub(crate) struct SymbolicTerms<Op: Copy + Eq + std::hash::Hash, C: Coeff = Complex<f64>> {
    pub terms: crate::operator_string_table::DenseStringTable<Op, SymbolicCoefficients<C>>,
    pub trig: TrigTree,
}

impl<Op: Copy + Eq + std::hash::Hash, C: Coeff> SymbolicTerms<Op, C> {
    /// Add a coefficient to the supplied operator and expression, merging equal pairs.
    pub(crate) fn add(&mut self, op: Op, leaf: u32, coeff: C) {
        if coeff.norm_sqr() != 0.0 {
            self.terms.get_or_insert_default(op).add(leaf, coeff);
        }
    }

    /// Merge propagation branches by operator, parent leaf, and trig_function.
    /// Add matching branches to existing expressions and share new trig nodes.
    pub(crate) fn merge_branches(
        &mut self,
        pending: impl IntoIterator<Item = Vec<(Op, u32, TrigFunction, C)>>,
    ) {
        // Combine contributions before extending the expression tree.
        let mut combined = FxHashMap::default();
        for contributions in pending {
            for (op, parent, trig_function, coefficient) in contributions {
                let sum = combined
                    .entry((op, parent, trig_function.bits()))
                    .or_insert_with(C::default);
                *sum = sum.add(coefficient);
            }
        }

        // Use one new node for each distinct parent and trig_function.
        let mut expressions = FxHashMap::default();
        for ((op, parent, bits), coefficient) in combined {
            if coefficient.norm_sqr() == 0.0 {
                continue;
            }
            let leaf = *expressions.entry((parent, bits)).or_insert_with(|| {
                self.trig
                    .push_nodes(&[TrigFunction::from_bits(bits)], &[parent])
            });
            self.add(op, leaf, coefficient);
        }
    }

    /// Truncate zero coefficients and operators with no expressions.
    pub(crate) fn remove_zeros(&mut self) {
        self.terms.filter_entries(|_, pairs| {
            pairs.remove_zeros();
            pairs.len() != 0
        });
    }

    /// Evaluate trig expressions, rejecting missing or nonfinite parameters.
    pub(crate) fn evaluate(&self, parameters: &[f64]) -> Result<Vec<(Op, C)>, &'static str> {
        // Reject nonfinite parameters before evaluating any trig expression.
        if parameters.iter().any(|p| !p.is_finite()) {
            return Err("parameters must be finite");
        }

        // Sum the evaluated expressions for each operator and truncate zero results.
        let trig_values = self.trig.parameter_values(parameters);
        if trig_values.iter().any(|values| !values.is_finite()) {
            return Err("evaluated trig_functions must be finite");
        }
        let mut result = Vec::with_capacity(self.terms.len());
        for (&op, pairs) in &self.terms {
            let mut coeff = C::default();
            for (&leaf, &c) in pairs.iter() {
                let mut value = 1.0;
                for trig_function in self.trig.materialize(leaf) {
                    let values = trig_values
                        .get(trig_function.param() as usize)
                        .ok_or("missing angle parameter")?;
                    value *= values.get(trig_function.kind());
                }
                coeff = coeff.add(c.mul_real(value));
            }
            if coeff.norm_sqr() != 0.0 {
                result.push((op, coeff));
            }
        }
        Ok(result)
    }
}

impl<Op: Copy + Eq + std::hash::Hash, C: Coeff> Default for SymbolicTerms<Op, C> {
    /// Create empty expressions with no allocated trig nodes.
    fn default() -> Self {
        Self {
            terms: Default::default(),
            trig: TrigTree::new(),
        }
    }
}

#[cfg(test)]
#[path = "tests/symbolic_terms.rs"]
mod tests;
