use crate::operator::GOperator;
use crate::operator::Operator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
/// Check whether frozen spin orbital occupations rule out any operator in this operator string.
pub(super) fn term_is_doomed_gc(
    ops: &[Operator],
    future_generators: &[GOperator<SpinOrbitalBitString<4>>],
    future_idc_lower: &[i64],
    future_idc_upper: &[i64],
    occupied_orbitals: Option<&[u16]>,
) -> bool {
    let frozen_g = ops.iter().filter(|o| o.is_g()).any(|op| {
        future_generators.iter().all(|generator| {
            let lo_x_lo = op
                .lower()
                .iter()
                .any(|x| generator.lower.to_indices().contains(x));
            let lo_x_hi = op
                .lower()
                .iter()
                .any(|x| generator.upper.to_indices().contains(x));
            let hi_x_lo = op
                .upper()
                .iter()
                .any(|x| generator.lower.to_indices().contains(x));
            let hi_x_hi = op
                .upper()
                .iter()
                .any(|x| generator.upper.to_indices().contains(x));
            let no_overlap = !lo_x_lo && !lo_x_hi && !hi_x_lo && !hi_x_hi;
            let invalid = (lo_x_lo && lo_x_hi)
                || (lo_x_lo && hi_x_lo)
                || (hi_x_lo && hi_x_hi)
                || (lo_x_hi && hi_x_hi);
            no_overlap || invalid
        })
    });
    if frozen_g {
        return true;
    }
    let g_uncovered = ops.iter().filter(|o| o.is_g()).any(|op| {
        op.lower()
            .iter()
            .chain(op.upper().iter())
            .any(|idx| !future_idc_lower.contains(idx) && !future_idc_upper.contains(idx))
    });
    if g_uncovered {
        return true;
    }
    if let Some(occupied_orbitals_inner) = occupied_orbitals {
        let is_o = |i: i64| occupied_orbitals_inner.contains(&(i as u16));
        let c_stuck = ops.iter().filter(|o| !o.is_g()).any(|op| {
            let mut a_k: Vec<i64> = Vec::new(); // 𝓐_k: O-side coverage (generator.upper)
            let mut b_k: Vec<i64> = Vec::new(); // 𝓑_k: V-side coverage (generator.lower)
            for generator in future_generators {
                let lo_x_lo = op
                    .lower()
                    .iter()
                    .any(|x| generator.lower.to_indices().contains(x));
                let lo_x_hi = op
                    .lower()
                    .iter()
                    .any(|x| generator.upper.to_indices().contains(x));
                let hi_x_lo = op
                    .upper()
                    .iter()
                    .any(|x| generator.lower.to_indices().contains(x));
                let hi_x_hi = op
                    .upper()
                    .iter()
                    .any(|x| generator.upper.to_indices().contains(x));
                let no_overlap = !lo_x_lo && !lo_x_hi && !hi_x_lo && !hi_x_hi;
                if no_overlap {
                    continue; // drop no-overlap, KEEP Invalid (do not filter it out)
                }
                a_k.extend(generator.upper.iter_bits().map(|index| index as i64));
                b_k.extend(generator.lower.iter_bits().map(|index| index as i64));
            }
            let fw = op.lower().iter().any(|&i| is_o(i) && !a_k.contains(&i))
                || op.upper().iter().any(|&i| !is_o(i) && !b_k.contains(&i));
            let rv = op.upper().iter().any(|&i| is_o(i) && !a_k.contains(&i))
                || op.lower().iter().any(|&i| !is_o(i) && !b_k.contains(&i));
            fw && rv
        });
        if c_stuck {
            return true;
        }
    }

    false
}
