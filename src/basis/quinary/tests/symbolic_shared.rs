use super::reference::{ReferenceSymbolicTermsQuinary, propagate_reference_terms};
use super::{SymbolicTermsQuinary, propagate_terms_through_exc};
use crate::basis::gc_operator_strings::{DirectOperatorStrings, SymbolicOperatorStrings};
use crate::basis::gc_operators::{GcOperator, SpinOrbitalBitString};
use crate::basis::gc_term_tables::{SymbolicTermGc, SymbolicTermsStorageGc};
use crate::basis::gc_truncation::TruncationModeGc;
use crate::basis::quinary::string::QuinaryString;
use crate::operator::{COperator, GOperator};
use crate::trig::{TRIG_ROOT, TrigTree};
use crate::truncation::{CoefficientTruncationMode, DoomMode};
use num_complex::Complex;
use rustc_hash::FxHashMap;

#[test]
fn shared_quinary_matches_existing_symbolic_propagation() {
    for truncation in [
        TruncationModeGc::NoTruncation,
        TruncationModeGc::GWeight(1),
        TruncationModeGc::CWeight(1),
        TruncationModeGc::TotalWeight(2),
        TruncationModeGc::MajoranaWeightPaired(2),
        TruncationModeGc::TotalWeightPaired(2),
    ] {
        for doom in [DoomMode::Off, DoomMode::Dooming, DoomMode::CIDooming] {
            for coefficient in [
                CoefficientTruncationMode::Flat(0.0),
                CoefficientTruncationMode::Flat(0.1),
            ] {
                compare_propagation(truncation, doom, coefficient);
            }
        }
    }
}

/// Compare evaluated quinary coefficients for the selected truncation and dooming settings.
fn compare_propagation(
    truncation: TruncationModeGc,
    doom: DoomMode,
    coefficient: CoefficientTruncationMode,
) {
    // Construct the same identity and C operator in both symbolic representations.
    let indices = SpinOrbitalBitString::from_indices(&[0]);
    // C(+)_{[0]}^{∅}
    let c = GcOperator::C(COperator {
        sign: 1,
        lower: indices,
        upper: SpinOrbitalBitString::empty(),
    });
    let strings = [
        QuinaryString::default(),
        QuinaryString::<2>::from_operators([c]),
    ];
    let mut old = ReferenceSymbolicTermsQuinary(SymbolicTermsStorageGc {
        terms: Vec::new(),
        trig: TrigTree::new(),
        ops: SymbolicOperatorStrings::<DirectOperatorStrings>::default(),
    });
    let mut shared = SymbolicTermsQuinary::<Complex<f64>>::default();
    for (i, string) in strings.into_iter().enumerate() {
        let coefficient = Complex::new((i + 1) as f64 * 0.25, 0.0);
        let ops_id = old.0.ops.intern_compact(string.operators());
        old.0.terms.push(SymbolicTermGc {
            ops_id,
            coeffs: vec![coefficient],
            trig_leaves: vec![TRIG_ROOT],
        });
        shared.add(string, TRIG_ROOT, coefficient);
    }

    // Construct a CI space and future generator for the selected dooming rule.
    use crate::ci::space::CiSpace;
    // G(-)_{[2]}^{[0]}
    let future = [GOperator {
        sign: -1,
        lower: SpinOrbitalBitString::<2>::from_indices(&[2]),
        upper: SpinOrbitalBitString::<2>::from_indices(&[0]),
    }];
    let ci_space = CiSpace::from_excitations(&future, &[0], None, None).unwrap();
    let ci = (doom == DoomMode::CIDooming).then(|| ci_space.view(1));

    // Propagate through 2 excitations with distinct parameter indices.
    for (parameter, (lower, upper)) in [([1], [0]), ([2], [1])].into_iter().enumerate() {
        // G(-)_{lower}^{upper}
        let excitation = GOperator {
            sign: -1,
            lower: SpinOrbitalBitString::from_indices(&lower),
            upper: SpinOrbitalBitString::from_indices(&upper),
        };
        propagate_reference_terms(
            &mut old,
            excitation,
            parameter as u16,
            coefficient,
            Some(&future),
            Some(&[0]),
            ci,
            doom,
            truncation,
        )
        .unwrap();
        propagate_terms_through_exc(
            &mut shared,
            excitation,
            parameter as u16,
            coefficient,
            Some(&future),
            Some(&[0]),
            ci,
            doom,
            truncation,
            crate::trig::EvolutionMode::Unitary,
        )
        .unwrap();
    }

    // Evaluate every string at the same angles and compare individual coefficients.
    let angles = [0.31, -0.47];
    let values: Vec<_> = angles
        .iter()
        .map(|&x| crate::trig::TrigFunctionValues::new(x))
        .collect();
    let mut expected = FxHashMap::default();
    for term in &old.0.terms {
        let coefficient = term
            .coeffs
            .iter()
            .zip(&term.trig_leaves)
            .map(|(coefficient, &leaf)| {
                *coefficient
                    * old
                        .0
                        .trig
                        .evaluate_expression_with_trig_values(leaf, &values)
            })
            .sum::<Complex<f64>>();
        if coefficient.norm_sqr() != 0.0 {
            expected.insert(old.0.ops.get_quinary(term.ops_id), coefficient);
        }
    }
    let actual: FxHashMap<_, _> = shared.evaluate(&angles).unwrap().into_iter().collect();
    assert_eq!(actual.len(), expected.len());
    for (string, coefficient) in expected {
        assert!((actual[&string] - coefficient).norm() < 1e-12);
    }
}
