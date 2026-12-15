//! Test dispatch into the separate concrete symbolic procedures.
use crate::basis::conversion::GnGzString;
use crate::basis::gn::truncation::TruncationModeGn;
use crate::basis::gz::truncation::TruncationModeGz;
use crate::ci::space::CiView;
use crate::coefficient::Coeff;
use crate::operator::GOperator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;
use crate::symbolic_expressions::SymbolicTerms;
use crate::truncation::CoefficientTruncationMode;
use crate::truncation::DoomMode;

pub(super) type SymbolicTermsGnGz<C = num_complex::Complex<f64>> = SymbolicTerms<GnGzString, C>;

pub(super) trait TestPropagation {
    /// Dispatch the excitation and truncation settings to the test terms' selected basis.
    fn propagate(
        &mut self,
        lower: &[i64],
        upper: &[i64],
        sign: i8,
        parameter: u16,
        coefficient: CoefficientTruncationMode,
        real: bool,
        doom: DoomMode,
        future: &[GOperator<SpinOrbitalBitString<4>>],
        occupied: &[i64],
        ci: Option<&CiView<'_, 4>>,
        gn: TruncationModeGn,
        gz: TruncationModeGz,
    ) -> Result<(), &'static str>;
}

impl<C: Coeff> TestPropagation for SymbolicTermsGnGz<C> {
    /// Dispatch test inputs to the matching concrete symbolic implementation.
    fn propagate(
        &mut self,
        lower: &[i64],
        upper: &[i64],
        sign: i8,
        parameter: u16,
        coefficient: CoefficientTruncationMode,
        _real: bool,
        doom: DoomMode,
        future: &[GOperator<SpinOrbitalBitString<4>>],
        occupied: &[i64],
        ci: Option<&CiView<'_, 4>>,
        gn: TruncationModeGn,
        gz: TruncationModeGz,
    ) -> Result<(), &'static str> {
        // G(sign)_{lower}^{upper}
        let excitation = GOperator {
            sign,
            lower: SpinOrbitalBitString::<4>::from_indices(lower),
            upper: SpinOrbitalBitString::<4>::from_indices(upper),
        };
        let parity = matches!(self.terms.keys().next(), Some(GnGzString::Gz(_)));
        if !parity {
            let mut terms = crate::basis::gn::symbolic::SymbolicTermsGn {
                terms: Default::default(),
                trig: self.trig.clone(),
            };
            for (&op, pairs) in &self.terms {
                let GnGzString::Gn(op) = op else {
                    panic!("mixed test basis")
                };
                terms.terms.insert(op, pairs.clone());
            }
            crate::basis::gn::symbolic::propagate_terms_through_exc(
                &mut terms,
                excitation,
                parameter,
                coefficient,
                Some(future),
                Some(occupied),
                ci.copied(),
                doom,
                gn,
                crate::trig::EvolutionMode::Unitary,
            )?;
            self.terms = terms
                .terms
                .into_iter()
                .map(|(op, pairs)| (GnGzString::Gn(op), pairs))
                .collect();
            self.trig = terms.trig;
            return Ok(());
        }
        if parity {
            let mut terms = crate::basis::gz::symbolic::SymbolicTermsGz {
                terms: Default::default(),
                trig: self.trig.clone(),
            };
            for (&op, pairs) in &self.terms {
                let GnGzString::Gz(op) = op else {
                    panic!("mixed test basis")
                };
                terms.terms.insert(op, pairs.clone());
            }
            crate::basis::gz::symbolic::propagate_terms_through_exc(
                &mut terms,
                excitation,
                parameter,
                coefficient,
                Some(future),
                Some(occupied),
                ci.copied(),
                doom,
                gz,
                crate::trig::EvolutionMode::Unitary,
            )?;
            self.terms = terms
                .terms
                .into_iter()
                .map(|(op, pairs)| (GnGzString::Gz(op), pairs))
                .collect();
            self.trig = terms.trig;
            return Ok(());
        }
        unreachable!()
    }
}
