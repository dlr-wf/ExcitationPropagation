use super::*;
use crate::operator::GOperator;
use crate::spin_orbital_bit_string::SpinOrbitalBitString;

/// Return two equal generators connecting the reference and one excited determinant.
fn repeated_excitation() -> Vec<GOperator<SpinOrbitalBitString<1>>> {
    (0..2)
        // G(-1)_{{2}}^{{0}}
        .map(|_| GOperator {
            sign: -1,
            lower: SpinOrbitalBitString::<1>::from_indices(&[2]),
            upper: SpinOrbitalBitString::<1>::from_indices(&[0]),
        })
        .collect()
}

/// Exact sets share their determinant array across Schrödinger propagation steps.
#[test]
fn exact_prefixes_share_compact_determinants() {
    let space = CiSpace::from_excitations(&repeated_excitation(), &[0], None, None).unwrap();
    assert_eq!(space.determinant_counts_by_propagation_step(), [1, 2, 2]);
    assert_eq!(space.word_count(), 1);
    let first = space.view(0);
    let last = space.view(2);
    assert_eq!(first.determinants.0.as_ptr(), last.determinants.0.as_ptr());
    assert!(!first.contains(SpinOrbitalBitString::from_indices(&[2])));
    assert!(last.contains(SpinOrbitalBitString::from_indices(&[2])));
}

/// Thresholded sets can lose a determinant saved after the preceding step.
#[test]
fn saved_sets_can_shrink_after_combining_amplitudes() {
    let space = CiSpace::from_excitations_with_parameters(
        &repeated_excitation(),
        &[0.7, 0.7],
        &[0],
        0.5,
        None,
    )
    .unwrap();
    assert_eq!(space.determinant_counts_by_propagation_step(), [1, 2, 1]);
    assert!(space.is_thresholded());
    assert!(
        space
            .view(1)
            .contains(SpinOrbitalBitString::from_indices(&[0]))
    );
    assert!(
        !space
            .view(2)
            .contains(SpinOrbitalBitString::from_indices(&[0]))
    );
    assert!(
        space
            .view(2)
            .contains(SpinOrbitalBitString::from_indices(&[2]))
    );
}

/// Exact construction uses occupations even when amplitude construction cannot orient a generator.
#[test]
fn exact_construction_does_not_require_amplitude_inputs() {
    // G(-1)_{{0}}^{{0}}
    let gens = [GOperator {
        sign: -1,
        lower: SpinOrbitalBitString::<1>::from_indices(&[0]),
        upper: SpinOrbitalBitString::<1>::from_indices(&[0]),
    }];
    let exact = CiSpace::from_excitations(&gens, &[0], None, None).unwrap();
    assert_eq!(exact.determinant_counts_by_propagation_step(), [1, 1]);
    assert!(CiSpace::from_excitations_with_parameters(&gens, &[0.3], &[0], 0.0, None).is_err());
}

/// Wide determinant queries preserve spin-orbital indices above the compact word count.
#[test]
fn wide_determinants_preserve_high_indices() {
    // G(-1)_{{190}}^{{130}}
    let gens = [GOperator {
        sign: -1,
        lower: SpinOrbitalBitString::<3>::from_indices(&[190]),
        upper: SpinOrbitalBitString::<3>::from_indices(&[130]),
    }];
    for space in [
        CiSpace::from_excitations(&gens, &[130], None, None).unwrap(),
        CiSpace::from_excitations_with_parameters(&gens, &[0.6], &[130], 0.1, None).unwrap(),
    ] {
        assert_eq!(space.word_count(), 3);
        let view = space.view(1);
        assert!(view.contains(SpinOrbitalBitString::from_indices(&[130])));
        assert!(view.contains(SpinOrbitalBitString::from_indices(&[190])));
        assert!(!view.contains(SpinOrbitalBitString::from_indices(&[2])));
    }
}

/// Construction checks determinant limits and invalid numeric input before returning CI data.
#[test]
fn constructors_check_limits_and_parameters() {
    let gens = repeated_excitation();
    assert!(CiSpace::from_excitations(&gens, &[0], Some(1), None).is_err());
    assert!(
        CiSpace::from_excitations_with_parameters(&gens, &[0.7, 0.7], &[0], 0.0, Some(1)).is_err()
    );
    assert!(CiSpace::from_excitations_with_parameters(&gens, &[0.7], &[0], 0.0, None).is_err());
    assert!(
        CiSpace::from_excitations_with_parameters(&gens, &[0.7, f64::NAN], &[0], 0.0, None)
            .is_err()
    );
    assert!(
        CiSpace::from_excitations_with_parameters(&gens, &[0.7, 0.7], &[0], -0.1, None).is_err()
    );
    assert!(CiSpace::from_excitations(&gens, &[256], None, None).is_err());
}

/// CI constructors preserve every selected word count, including empty inputs.
#[test]
fn preserves_selected_word_counts() {
    /// Check exact, thresholded, and reference-only construction at word count `W` using `highest`.
    fn check<const W: usize>(highest: i64) {
        // G(-1)_{{highest}}^{{0}}
        let generators = [GOperator {
            sign: -1,
            lower: SpinOrbitalBitString::<W>::from_indices(&[highest]),
            upper: SpinOrbitalBitString::<W>::from_indices(&[0]),
        }];
        let exact = CiSpace::from_excitations(&generators, &[0], None, None).unwrap();
        let thresholded =
            CiSpace::from_excitations_with_parameters(&generators, &[0.3], &[0], 0.0, None)
                .unwrap();
        let reference = CiSpace::<W>::from_excitations(&[], &[highest], None, None).unwrap();
        let empty = CiSpace::<W>::from_excitations(&[], &[], None, None).unwrap();
        assert_eq!(exact.word_count(), W);
        assert_eq!(thresholded.word_count(), W);
        assert_eq!(reference.word_count(), W);
        assert_eq!(empty.word_count(), W);
        assert_eq!(exact.determinant_counts_by_propagation_step(), [1, 2]);
        assert_eq!(thresholded.determinant_counts_by_propagation_step(), [1, 2]);
    }

    check::<1>(63);
    check::<2>(64);
    check::<2>(127);
    check::<3>(128);
    check::<3>(191);
    check::<4>(192);
    check::<4>(255);
}
