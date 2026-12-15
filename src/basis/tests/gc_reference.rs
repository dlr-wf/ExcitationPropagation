use crate::basis::gc_operators::GcOperator;
use crate::basis::signs::*;
use crate::basis::ternary::symbolic::test_branches::PropagationResultGc;
use crate::operator::*;
use crate::operator::{COperator, GOperator};
use num_complex::Complex;

/// Sort the explicit G/C operator `op` and return its coefficient sign change.
fn sort_op_and_check_sign_flip(op: &mut Operator) -> bool {
    let mut gc = GcOperator::try_from(op.clone()).expect("reference algebra uses G/C operators");
    let flip = crate::basis::gc_canonical::sort_op_and_check_sign_flip(&mut gc);
    *op = gc.into();
    flip
}

/// Insert `value` into `ops` using the G/C canonical operator ordering.
fn insert_in_sorted(ops: &mut Vec<Operator>, value: Operator) {
    let mut gc = std::mem::take(ops)
        .into_iter()
        .map(GcOperator::try_from)
        .collect::<Result<Vec<_>, _>>()
        .expect("reference algebra uses G/C operators");
    crate::basis::gc_canonical::insert_in_sorted(
        &mut gc,
        GcOperator::try_from(value).expect("reference algebra uses G/C operators"),
    );
    *ops = gc.into_iter().map(Into::into).collect();
}

/// Evaluate empty G/C operators in `ops` and multiply their contributions into `coeff`.
/// Return the adjusted coefficient and nonempty operators, or `None` for a zero result.
pub(crate) fn filter_empty_ops(
    mut coeff: Complex<f64>,
    ops: Vec<Operator>,
) -> Option<(Complex<f64>, Vec<Operator>)> {
    let mut result_ops: Vec<Operator> = Vec::new();
    for op in ops {
        if op.lower().is_empty() && op.upper().is_empty() {
            if op.sign() == 1 {
                coeff *= 2.0; // identity acts as prefactor 2
            } else {
                return None; // C- of nothing = 0
            }
        } else {
            result_ops.push(op);
        }
    }
    if coeff.norm_sqr() == 0.0 {
        return None;
    }
    Some((coeff, result_ops))
}

pub(crate) struct ObsEntry<'a> {
    op: &'a Operator,
    flipped: bool,
}

impl<'a> ObsEntry<'a> {
    /// Return this operator's sign.
    #[inline]
    fn sign(&self) -> i8 {
        self.op.sign()
    }
    /// Return this operator's lower index set.
    #[inline]
    fn lower(&self) -> &[i64] {
        if self.flipped {
            &self.op.upper()
        } else {
            &self.op.lower()
        }
    }
    /// Return this operator's upper index set.
    #[inline]
    fn upper(&self) -> &[i64] {
        if self.flipped {
            &self.op.lower()
        } else {
            &self.op.upper()
        }
    }
    /// Copy the borrowed operator into an owned operator.
    fn to_owned_op(&self) -> Operator {
        if self.flipped {
            Operator::new(
                self.op.is_g(),
                self.op.sign(),
                self.op.upper().to_vec(),
                self.op.lower().to_vec(),
            )
        } else {
            self.op.clone()
        }
    }
}

/// Combined propagation result for all four trig terms.
pub(crate) fn prop_operator_string_all(
    obs_overlap: &[ObsEntry<'_>],
    exc: &Operator,
    ops_no_overlap: Vec<Operator>,
    prefactor: Complex<f64>,
) -> PropagationResultGc {
    let exc_lower = &exc.lower();
    let exc_upper = &exc.upper();
    let generator_sign = exc.sign() as i32;
    let mut obs_exc: Vec<&ObsEntry<'_>> = Vec::new();
    let mut obs_ctrl: Vec<&ObsEntry<'_>> = Vec::new();
    let mut p_idc: Vec<i64> = Vec::new();
    let mut q_idc: Vec<i64> = Vec::new();
    let mut r_idc: Vec<i64> = Vec::new();
    let mut s_idc: Vec<i64> = Vec::new();
    let mut alpha: i32 = 1;
    let mut sum_h_alpha: i32 = 0;
    let mut beta: i32 = 1;

    for entry in obs_overlap {
        if entry.op.is_g() == true {
            p_idc.extend_from_slice(entry.lower());
            q_idc.extend_from_slice(entry.upper());
            let sign = entry.sign() as i32;
            alpha *= sign;
            sum_h_alpha += heaviside(-sign);
            obs_exc.push(entry);
        } else {
            r_idc.extend_from_slice(entry.lower());
            s_idc.extend_from_slice(entry.upper());
            beta *= entry.sign() as i32;
            obs_ctrl.push(entry);
        }
    }
    let n_exc_obs = obs_exc.len();
    let case1 =
        exc_lower.iter().all(|a| q_idc.contains(a)) && exc_upper.iter().all(|b| p_idc.contains(b));
    let case2 = n_exc_obs == 0;

    let zero = OperatorStringWithCoeff::zero();

    if case1 || case2 {
        let pre_sin2 = mul_i_pow(
            1 + heaviside(-generator_sign) + sum_h_alpha
                - heaviside(-generator_sign * alpha * (-1)),
            Complex::new(0.5, 0.0),
        );
        let eta_xy = eta_prefactor(exc_lower, exc_upper, &p_idc, &q_idc);
        let pre_cos2 = mul_i_pow(
            sum_h_alpha
                - heaviside(-generator_sign * eta_xy)
                - heaviside(-generator_sign * alpha * (-1)),
            Complex::new(0.5, 0.0),
        );

        let (c2, s2) = if case1 {
            let q_wo_a: Vec<i64> = q_idc
                .iter()
                .filter(|x| !exc_lower.contains(x))
                .copied()
                .collect();
            let p_wo_b: Vec<i64> = p_idc
                .iter()
                .filter(|x| !exc_upper.contains(x))
                .copied()
                .collect();

            let q_wo_a_and_p_wo_b_empty = q_wo_a.is_empty() && p_wo_b.is_empty();

            let reorder_src: Vec<i64> = exc_upper
                .iter()
                .chain(exc_lower.iter())
                .chain(q_idc.iter())
                .chain(p_idc.iter())
                .copied()
                .collect();
            let reorder_dst: Vec<i64> = q_wo_a.iter().chain(p_wo_b.iter()).copied().collect();
            let new_prefactor = if n_pairwise_swaps_w_duplicates(reorder_src, &reorder_dst) % 2 == 0
            {
                1_i32
            } else {
                -1_i32
            };

            let obs_tup1_exc: Vec<&[i64]> = obs_exc.iter().map(|o| o.lower()).collect();
            let obs_tup2_exc: Vec<&[i64]> = obs_exc.iter().map(|o| o.upper()).collect();
            let mu = mu_prefactor_two_idx(&obs_tup1_exc, &obs_tup2_exc);
            let shared_pre = prefactor * Complex::new((mu * new_prefactor) as f64, 0.0);
            let mut c2_coeff = pre_cos2 * shared_pre;
            let mut s2_coeff = pre_sin2 * shared_pre;
            let c2g1_sign = (generator_sign * eta_xy) as i8;
            let c2g2_sign = (generator_sign * alpha * (-1)) as i8;
            // G(σ η_{a,p}^{b,q})_{b}^{a}
            let mut c2_g1_op = Operator::G(GOperator {
                sign: c2g1_sign,
                lower: exc_upper.to_vec(),
                upper: exc_lower.to_vec(),
            });
            if sort_op_and_check_sign_flip(&mut c2_g1_op) {
                c2_coeff *= -1.0;
            }
            // C(η_{a,p}^{b,q})_{a}^{b}
            let mut s2_c_op = Operator::C(COperator {
                sign: eta_xy as i8,
                lower: exc_lower.to_vec(),
                upper: exc_upper.to_vec(),
            });
            if sort_op_and_check_sign_flip(&mut s2_c_op) {
                s2_coeff *= -1.0;
            }

            let (c2_ops, s2_ops) = if !q_wo_a_and_p_wo_b_empty {
                // G(-σα)_{p \ b}^{q \ a}
                let mut c2_g2_op = Operator::G(GOperator {
                    sign: c2g2_sign,
                    lower: p_wo_b.clone(),
                    upper: q_wo_a.clone(),
                });
                if sort_op_and_check_sign_flip(&mut c2_g2_op) {
                    c2_coeff *= -1.0;
                }
                let mut c2_ops = ops_no_overlap.clone();
                insert_in_sorted(&mut c2_ops, c2_g1_op);
                insert_in_sorted(&mut c2_ops, c2_g2_op);
                for &entry in &obs_ctrl {
                    insert_in_sorted(&mut c2_ops, entry.to_owned_op());
                }
                // G(-σα)_{p \ b}^{q \ a}
                let mut s2_g_op = Operator::G(GOperator {
                    sign: c2g2_sign,
                    lower: p_wo_b,
                    upper: q_wo_a,
                });
                if sort_op_and_check_sign_flip(&mut s2_g_op) {
                    s2_coeff *= -1.0;
                }
                let mut s2_ops = ops_no_overlap;
                insert_in_sorted(&mut s2_ops, s2_g_op);
                insert_in_sorted(&mut s2_ops, s2_c_op);

                (c2_ops, s2_ops)
            } else {
                c2_coeff *= if c2g2_sign == 1 { 2.0 } else { 0.0 };
                let mut c2_ops = ops_no_overlap.clone();
                insert_in_sorted(&mut c2_ops, c2_g1_op);
                for &entry in &obs_ctrl {
                    insert_in_sorted(&mut c2_ops, entry.to_owned_op());
                }
                s2_coeff *= if c2g2_sign == 1 { 2.0 } else { 0.0 };
                let mut s2_ops = ops_no_overlap;
                insert_in_sorted(&mut s2_ops, s2_c_op);

                (c2_ops, s2_ops)
            };

            let c2 = filter_empty_ops(c2_coeff, c2_ops)
                .map(|(c, o)| OperatorStringWithCoeff { coeff: c, ops: o })
                .unwrap_or_else(OperatorStringWithCoeff::zero);
            let s2 = filter_empty_ops(s2_coeff, s2_ops)
                .map(|(c, o)| OperatorStringWithCoeff { coeff: c, ops: o })
                .unwrap_or_else(OperatorStringWithCoeff::zero);
            (c2, s2)
        } else {
            let c_lo: Vec<i64> = r_idc
                .iter()
                .filter(|x| !exc_upper.contains(x))
                .copied()
                .collect();
            let c_hi: Vec<i64> = s_idc
                .iter()
                .filter(|x| !exc_lower.contains(x))
                .copied()
                .collect();

            let mut c2_coeff = pre_cos2 * prefactor * Complex::new(generator_sign as f64, 0.0);
            let mut s2_coeff = pre_sin2 * prefactor;
            // C(-1)_{a}^{b}
            let mut c2_c_op = Operator::C(COperator {
                sign: -1,
                lower: exc_lower.to_vec(),
                upper: exc_upper.to_vec(),
            });
            if sort_op_and_check_sign_flip(&mut c2_c_op) {
                c2_coeff *= -1.0;
            }
            // G(-σ)_{a}^{b}
            let mut s2_g_op = Operator::G(GOperator {
                sign: (generator_sign * (-1)) as i8,
                lower: exc_lower.to_vec(),
                upper: exc_upper.to_vec(),
            });
            if sort_op_and_check_sign_flip(&mut s2_g_op) {
                s2_coeff *= -1.0;
            }

            let c_lo_and_c_hi_empty = c_lo.is_empty() && c_hi.is_empty();

            let (c2_ops, s2_ops) = if !c_lo_and_c_hi_empty {
                // C(-β)_{r \ b}^{s \ a}
                let mut c2_c2_op = Operator::C(COperator {
                    sign: (beta * (-1)) as i8,
                    lower: c_lo.clone(),
                    upper: c_hi.clone(),
                });
                if sort_op_and_check_sign_flip(&mut c2_c2_op) {
                    c2_coeff *= -1.0;
                }
                // C(-β)_{r \ b}^{s \ a}
                let mut s2_c_op = Operator::C(COperator {
                    sign: (beta * (-1)) as i8,
                    lower: c_lo,
                    upper: c_hi,
                });
                if sort_op_and_check_sign_flip(&mut s2_c_op) {
                    s2_coeff *= -1.0;
                }
                let mut c2_ops = ops_no_overlap.clone();
                insert_in_sorted(&mut c2_ops, c2_c_op);
                insert_in_sorted(&mut c2_ops, c2_c2_op);
                let mut s2_ops = ops_no_overlap;
                insert_in_sorted(&mut s2_ops, s2_g_op);
                insert_in_sorted(&mut s2_ops, s2_c_op);

                (c2_ops, s2_ops)
            } else {
                let c_sign = (beta * (-1)) as i8;
                c2_coeff *= if c_sign == 1 { 2.0 } else { 0.0 };
                s2_coeff *= if c_sign == 1 { 2.0 } else { 0.0 };
                let mut c2_ops = ops_no_overlap.clone();
                insert_in_sorted(&mut c2_ops, c2_c_op);
                let mut s2_ops = ops_no_overlap;
                insert_in_sorted(&mut s2_ops, s2_g_op);

                (c2_ops, s2_ops)
            };

            let c2 = filter_empty_ops(c2_coeff, c2_ops)
                .map(|(c, o)| OperatorStringWithCoeff { coeff: c, ops: o })
                .unwrap_or_else(OperatorStringWithCoeff::zero);
            let s2 = filter_empty_ops(s2_coeff, s2_ops)
                .map(|(c, o)| OperatorStringWithCoeff { coeff: c, ops: o })
                .unwrap_or_else(OperatorStringWithCoeff::zero);
            (c2, s2)
        };

        PropagationResultGc {
            c1: zero.clone(),
            c2,
            s1: zero,
            s2,
        }
    } else {
        let obs_tup1_exc: Vec<&[i64]> = obs_exc.iter().map(|o| o.lower()).collect();
        let obs_tup2_exc: Vec<&[i64]> = obs_exc.iter().map(|o| o.upper()).collect();
        let mu = mu_prefactor_two_idx(&obs_tup1_exc, &obs_tup2_exc);
        let pre_cos = mul_i_pow(sum_h_alpha - heaviside(-alpha), Complex::new(1.0, 0.0))
            * Complex::new(mu as f64, 0.0);

        let c_lower_c1: Vec<i64> = exc_upper
            .iter()
            .filter(|x| !p_idc.contains(x)) // b \ p
            .chain(r_idc.iter().filter(|x| !exc_upper.contains(x))) // r \ b
            .copied()
            .collect();
        let c_upper_c1: Vec<i64> = exc_lower
            .iter()
            .filter(|x| !q_idc.contains(x)) // a \ q
            .chain(s_idc.iter().filter(|x| !exc_lower.contains(x))) // s \ a
            .copied()
            .collect();

        let cos_g_sign = alpha as i8;
        let cos_c_sign = beta as i8;
        let mut c1_coeff = pre_cos * prefactor;
        // G(α)_{p}^{q}
        let mut c1_g_op = Operator::G(GOperator {
            sign: cos_g_sign,
            lower: p_idc.clone(),
            upper: q_idc.clone(),
        });
        if sort_op_and_check_sign_flip(&mut c1_g_op) {
            c1_coeff *= -1.0;
        }
        // C(β)_{(b \ p) ∪ (r \ b)}^{(a \ q) ∪ (s \ a)}
        let mut c1_c_op = Operator::C(COperator {
            sign: cos_c_sign,
            lower: c_lower_c1,
            upper: c_upper_c1,
        });
        if sort_op_and_check_sign_flip(&mut c1_c_op) {
            c1_coeff *= -1.0;
        }

        let mut c1_ops = ops_no_overlap.clone();
        insert_in_sorted(&mut c1_ops, c1_g_op);
        insert_in_sorted(&mut c1_ops, c1_c_op);
        let eta_pq = eta_prefactor(exc_lower, exc_upper, &p_idc, &q_idc);
        let pre_sin = mul_i_pow(
            1 + heaviside(-generator_sign) + sum_h_alpha
                - heaviside(-generator_sign * alpha * (-1)),
            Complex::new(1.0, 0.0),
        );

        let b_wo_p: Vec<i64> = exc_upper
            .iter()
            .filter(|x| !p_idc.contains(x))
            .copied()
            .collect();
        let q_wo_a: Vec<i64> = q_idc
            .iter()
            .filter(|x| !exc_lower.contains(x))
            .copied()
            .collect();
        let a_wo_q: Vec<i64> = exc_lower
            .iter()
            .filter(|x| !q_idc.contains(x))
            .copied()
            .collect();
        let p_wo_b: Vec<i64> = p_idc
            .iter()
            .filter(|x| !exc_upper.contains(x))
            .copied()
            .collect();

        let reorder_src: Vec<i64> = exc_upper
            .iter()
            .chain(exc_lower.iter())
            .chain(q_idc.iter())
            .chain(p_idc.iter())
            .copied()
            .collect();
        let new_upper: Vec<i64> = b_wo_p.iter().chain(q_wo_a.iter()).copied().collect();
        let new_lower: Vec<i64> = a_wo_q.iter().chain(p_wo_b.iter()).copied().collect();
        let reorder_dst: Vec<i64> = new_upper.iter().chain(new_lower.iter()).copied().collect();
        let new_prefactor = if n_pairwise_swaps_w_duplicates(reorder_src, &reorder_dst) % 2 == 0 {
            1_i32
        } else {
            -1_i32
        };
        let pre_sin = pre_sin * Complex::new((mu * new_prefactor) as f64, 0.0);

        let sin_g_sign = (generator_sign * alpha * (-1)) as i8;
        let sin_c_sign = (beta * eta_pq) as i8;
        let mut s1_coeff = pre_sin * prefactor;

        let c_lower_s1: Vec<i64> = exc_lower
            .iter()
            .filter(|x| q_idc.contains(x)) // a ∩ q
            .chain(r_idc.iter().filter(|x| !exc_upper.contains(x))) // r \ b
            .copied()
            .collect();
        let c_upper_s1: Vec<i64> = exc_upper
            .iter()
            .filter(|x| p_idc.contains(x)) // b ∩ p
            .chain(s_idc.iter().filter(|x| !exc_lower.contains(x))) // s \ a
            .copied()
            .collect();
        // G(-σα)_{(a \ q) ∪ (p \ b)}^{(b \ p) ∪ (q \ a)}
        let mut s1_g_op = Operator::G(GOperator {
            sign: sin_g_sign,
            lower: new_lower,
            upper: new_upper,
        });
        if sort_op_and_check_sign_flip(&mut s1_g_op) {
            s1_coeff *= -1.0;
        }

        let c_lower_s1_and_c_upper_s1_empty = c_lower_s1.is_empty() && c_upper_s1.is_empty();

        let s1_ops = if !c_lower_s1_and_c_upper_s1_empty {
            // C(β η_{a,p}^{b,q})_{(a ∩ q) ∪ (r \ b)}^{(b ∩ p) ∪ (s \ a)}
            let mut s1_c_op = Operator::C(COperator {
                sign: sin_c_sign,
                lower: c_lower_s1,
                upper: c_upper_s1,
            });
            if sort_op_and_check_sign_flip(&mut s1_c_op) {
                s1_coeff *= -1.0;
            }

            let mut s1_ops = ops_no_overlap;
            insert_in_sorted(&mut s1_ops, s1_g_op);
            insert_in_sorted(&mut s1_ops, s1_c_op);
            s1_ops
        } else {
            s1_coeff *= if sin_c_sign == 1 { 2.0 } else { 0.0 };

            let mut s1_ops = ops_no_overlap;
            insert_in_sorted(&mut s1_ops, s1_g_op);
            s1_ops
        };

        let c1 = filter_empty_ops(c1_coeff, c1_ops)
            .map(|(c, o)| OperatorStringWithCoeff { coeff: c, ops: o })
            .unwrap_or_else(OperatorStringWithCoeff::zero);
        let s1 = filter_empty_ops(s1_coeff, s1_ops)
            .map(|(c, o)| OperatorStringWithCoeff { coeff: c, ops: o })
            .unwrap_or_else(OperatorStringWithCoeff::zero);

        PropagationResultGc {
            c1,
            c2: zero.clone(),
            s1,
            s2: zero,
        }
    }
}

/// Propagate an operator string `obs` through excitation `exc`.
pub(crate) fn prop_operator_string(obs: &[Operator], exc: &Operator) -> PropagationResultGc {
    let exc_lower = &exc.lower();
    let exc_upper = &exc.upper();

    let mut prefactor = Complex::new(1.0, 0.0);
    let mut obs_w_overlap: Vec<ObsEntry<'_>> = Vec::new();
    let mut obs_wo_overlap: Vec<Operator> = Vec::new();

    for op in obs {
        let lo_x_lo = op.lower().iter().any(|x| exc_lower.contains(x));
        let lo_x_hi = op.lower().iter().any(|x| exc_upper.contains(x));
        let hi_x_lo = op.upper().iter().any(|x| exc_lower.contains(x));
        let hi_x_hi = op.upper().iter().any(|x| exc_upper.contains(x));
        if (lo_x_lo && lo_x_hi)
            || (lo_x_lo && hi_x_lo)
            || (hi_x_lo && hi_x_hi)
            || (lo_x_hi && hi_x_hi)
        {
            return PropagationResultGc::zero();
        }

        let parallel = lo_x_lo || hi_x_hi;
        let has_overlap = lo_x_lo || lo_x_hi || hi_x_lo || hi_x_hi;

        if parallel {
            prefactor *= op.sign() as f64;
        }

        if has_overlap {
            obs_w_overlap.push(ObsEntry {
                op,
                flipped: parallel,
            });
        } else {
            obs_wo_overlap.push(op.clone());
        }
    }

    prop_operator_string_all(&obs_w_overlap, exc, obs_wo_overlap, prefactor)
}
