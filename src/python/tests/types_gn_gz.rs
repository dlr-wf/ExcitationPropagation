use super::*;

/// Check the getters of a single-threshold and a two-threshold GZ truncation mode.
#[test]
fn truncation_mode_getters() {
    let mode = PyTruncationModeGz::MajoranaWeightPaired(6);
    assert_eq!(mode.name(), "MajoranaWeightPaired");
    assert_eq!(mode.value(), 6);
    assert_eq!(mode.values(), (6, 6));
    assert_eq!(mode.to_inner(), TruncationModeGz::MajoranaWeightPaired(6));

    let mode = PyTruncationModeGz::MajoranaWeightPairedZThreshold(6, 2);
    assert_eq!(mode.name(), "MajoranaWeightPairedZThreshold");
    assert_eq!(mode.value(), 6);
    assert_eq!(mode.values(), (6, 2));
    assert_eq!(
        mode.to_inner(),
        TruncationModeGz::MajoranaWeightPairedZThreshold(6, 2)
    );
}
