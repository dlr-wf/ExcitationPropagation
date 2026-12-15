"""Type declarations for the compiled Rust extension."""

from typing import Any, ClassVar, Optional, Sequence, Union

import numpy as np
from numpy.typing import NDArray

class Basis:
    """Operator representation selected when terms are constructed."""

    Ternary: ClassVar[Basis]
    Quinary: ClassVar[Basis]
    GN: ClassVar[Basis]
    GZ: ClassVar[Basis]
    @property
    def name(self) -> str:
        """Return the selected mode name.

        Returns:
            str: Selected basis or mode name.
        """
        ...

class DoomMode:
    """Rule for removing terms that cannot contribute on the reference state."""

    Off: ClassVar[DoomMode]
    Dooming: ClassVar[DoomMode]
    CIDooming: ClassVar[DoomMode]
    CIDoomingCoeff: ClassVar[DoomMode]
    @property
    def name(self) -> str:
        """Return the selected mode name.

        Returns:
            str: Selected basis or mode name.
        """
        ...

class OpKind:
    """Kind of operator, G, C, N, or Z."""

    G: ClassVar[OpKind]
    C: ClassVar[OpKind]
    N: ClassVar[OpKind]
    Z: ClassVar[OpKind]
    @property
    def name(self) -> str:
        """str: Operator kind name, "G", "C", "N", or "Z"."""
        ...

class Operator:
    """G, C, N, or Z operator on spin orbitals."""

    op_kind: OpKind
    sign: int
    lower: list[int]
    upper: list[int]
    @property
    def index(self) -> Optional[int]:
        """Return the spin-orbital index for an N or Z operator.

        Returns:
            int | None: The index for N or Z, otherwise None.
        """
        ...
    def __init__(
        self,
        op_kind: OpKind,
        sign: Optional[int] = ...,
        lower: Optional[Sequence[int]] = ...,
        upper: Optional[Sequence[int]] = ...,
        *,
        index: Optional[int] = ...,
    ) -> None:
        """Create a G, C, N, or Z operator.

        Args:
            op_kind (OpKind): Operator kind.
            sign (int | None): Relative sign for G or C, +1 or -1.
                Required for G or C. Must be None for N or Z. Defaults to None.
            lower (Sequence[int] | None): Lower spin-orbital indices for G or C.
                Required for G or C. Must be None for N or Z. Defaults to None.
            upper (Sequence[int] | None): Upper spin-orbital indices for G or C.
                Required for G or C. Must be None for N or Z. Defaults to None.
            index (int | None): Zero-based spin-orbital index for N or Z.
                Required for N or Z. Must be None for G or C. Defaults to None.

        Raises:
            TypeError: op_kind is not an OpKind enum value.
        """
        ...
    @staticmethod
    def g(sign: int, lower: Sequence[int], upper: Sequence[int]) -> Operator:
        """Create a G operator with the given sign and indices.

        Args:
            sign (int): Relative sign, +1 or -1.
            lower (list[int]): Lower spin-orbital indices.
            upper (list[int]): Upper spin-orbital indices.

        Returns:
            Operator: The G operator.
        """
        ...
    @staticmethod
    def c(sign: int, lower: Sequence[int], upper: Sequence[int]) -> Operator:
        """Create a C operator with the given sign and indices.

        Args:
            sign (int): Relative sign, +1 or -1.
            lower (list[int]): Lower spin-orbital indices.
            upper (list[int]): Upper spin-orbital indices.

        Returns:
            Operator: The C operator.
        """
        ...
    @staticmethod
    def n(index: int) -> Operator:
        """Create an N operator on the given spin orbital.

        Args:
            index (int): Zero-based spin-orbital index.

        Returns:
            Operator: The N operator.
        """
        ...
    @staticmethod
    def z(index: int) -> Operator:
        """Create a Z operator on the given spin orbital.

        Args:
            index (int): Zero-based spin-orbital index.

        Returns:
            Operator: The Z operator.
        """
        ...

class CoefficientTruncationMode:
    """Coefficient truncation of propagation branches, shared by all bases."""

    @staticmethod
    def Flat(_0: float) -> CoefficientTruncationMode:
        """Truncate propagation branches with coefficient magnitude at most _0 before merging. The diagonal weight is the C weight in the GC bases, the N weight in the GN-basis and the Z weight in the GZ-basis. Keep identity terms and non-finite coefficients.

        Args:
            _0 (float): Nonnegative coefficient threshold.
        """
        ...
    @staticmethod
    def GWeightScaled(_0: float) -> CoefficientTruncationMode:
        """Truncate propagation branches with coefficient magnitude at most _0 * 2**(g_weight - 1), or _0 for terms without a G operator before merging. The diagonal weight is the C weight in the GC bases, the N weight in the GN-basis and the Z weight in the GZ-basis. Keep identity terms and non-finite coefficients.

        Args:
            _0 (float): Nonnegative coefficient threshold.
        """
        ...
    @staticmethod
    def TotalWeightScaled(_0: float) -> CoefficientTruncationMode:
        """Truncate propagation branches with coefficient magnitude at most _0 * 2**(g_weight - 1 + diagonal_weight) before merging. The diagonal weight is the C weight in the GC bases, the N weight in the GN-basis and the Z weight in the GZ-basis. Keep identity terms and non-finite coefficients.

        Args:
            _0 (float): Nonnegative coefficient threshold.
        """
        ...
    @property
    def name(self) -> str:
        """Return the selected mode name.

        Returns:
            str: Selected mode name.
        """
        ...
    @property
    def tolerance(self) -> float:
        """Return the coefficient threshold `tol` before weight scaling.

        Returns:
            float: Coefficient threshold `tol`.
        """
        ...

class TruncationModeGc:
    """Truncation settings for propagation in the Ternary and Quinary GC bases."""

    @staticmethod
    def GWeight(_0: int) -> TruncationModeGc:
        """Truncate terms when the summed index count of all G operators in the string exceeds the selected threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @staticmethod
    def CWeight(_0: int) -> TruncationModeGc:
        """Truncate terms when the summed index count of all C operators in the string exceeds the selected threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @staticmethod
    def TotalWeight(_0: int) -> TruncationModeGc:
        """Truncate terms when the total G weight plus C weight exceeds the selected threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @staticmethod
    def MajoranaWeightPaired(_0: int) -> TruncationModeGc:
        """Truncate terms with a G operator when G weight plus twice the C weight exceeds the threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @staticmethod
    def NoTruncation() -> TruncationModeGc:
        """Keep terms without structural weight truncation."""
        ...
    @staticmethod
    def TotalWeightPaired(_0: int) -> TruncationModeGc:
        """Truncate terms with a G operator when total G and C weight exceeds the selected threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @property
    def name(self) -> str:
        """Return the selected mode name.

        Returns:
            str: Selected basis or mode name.
        """
        ...
    @property
    def value(self) -> int:
        """Return the primary weight threshold for this mode.

        Returns:
            int: Primary weight threshold, or 0 when no threshold is set.
        """
        ...

class TruncationModeGn:
    """Truncation settings for propagation in the G/N basis."""

    @staticmethod
    def GWeight(_0: int) -> TruncationModeGn:
        """Truncate terms when the summed index count of all G operators in the string exceeds the selected threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @staticmethod
    def NWeight(_0: int) -> TruncationModeGn:
        """Truncate terms when the occupation-index count exceeds the selected threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @staticmethod
    def TotalWeight(_0: int) -> TruncationModeGn:
        """Truncate terms when the total G weight plus N weight exceeds the selected threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @staticmethod
    def NWeightVirtual(_0: int) -> TruncationModeGn:
        """Truncate terms when occupation indices outside the reference exceed the selected threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @staticmethod
    def GWeightNWeightVirtual(_0: int, _1: int) -> TruncationModeGn:
        """Truncate terms when G weight or the N index count outside the reference exceeds its threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
            _1 (int): Occupation threshold outside the reference. Requires occupied_orbitals.
        """
        ...
    @staticmethod
    def MajoranaWeight(_0: int) -> TruncationModeGn:
        """Truncate terms when G weight plus twice the N weight exceeds the selected threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @staticmethod
    def MajoranaWeightPaired(_0: int) -> TruncationModeGn:
        """Truncate terms with a G operator when G weight plus twice the N weight exceeds the threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @staticmethod
    def NoTruncation() -> TruncationModeGn:
        """Keep terms without structural weight truncation."""
        ...
    @property
    def name(self) -> str:
        """Return the selected mode name.

        Returns:
            str: Selected basis or mode name.
        """
        ...
    @property
    def value(self) -> int:
        """Return the primary weight threshold for this mode.

        Returns:
            int: Primary weight threshold, or 0 when no threshold is set.
        """
        ...
    @property
    def values(self) -> tuple[int, int]:
        """Return both weight thresholds, repeating the primary threshold for single-threshold modes.

        Returns:
            tuple[int, int]: Both weight thresholds. Single-threshold modes repeat their threshold.
        """
        ...

class TruncationModeGz:
    """Truncation settings for propagation in the G/Z basis."""

    @staticmethod
    def GWeight(_0: int) -> TruncationModeGz:
        """Truncate terms when the summed index count of all G operators in the string exceeds the selected threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @staticmethod
    def ZWeight(_0: int) -> TruncationModeGz:
        """Truncate terms when the parity-index count exceeds the selected threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @staticmethod
    def GWeightZWeight(_0: int, _1: int) -> TruncationModeGz:
        """Truncate terms when G weight or parity-index count exceeds its selected threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
            _1 (int): Nonnegative parity index count threshold.
        """
        ...
    @staticmethod
    def MajoranaWeight(_0: int) -> TruncationModeGz:
        """Truncate terms when G weight plus twice the Z weight exceeds the selected threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @staticmethod
    def MajoranaWeightPaired(_0: int) -> TruncationModeGz:
        """Truncate terms with a G operator when G weight plus twice the Z weight exceeds the threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @staticmethod
    def MajoranaWeightPairedZThreshold(_0: int, _1: int) -> TruncationModeGz:
        """Truncate terms with a G operator by Majorana weight and terms without a G operator by parity weight.

        Args:
            _0 (int): Nonnegative weight threshold.
            _1 (int): Nonnegative parity index count threshold.
        """
        ...
    @staticmethod
    def TotalWeight(_0: int) -> TruncationModeGz:
        """Truncate terms when the total G weight plus Z weight exceeds the selected threshold.

        Args:
            _0 (int): Nonnegative weight threshold.
        """
        ...
    @staticmethod
    def NoTruncation() -> TruncationModeGz:
        """Keep terms without structural weight truncation."""
        ...
    @property
    def name(self) -> str:
        """Return the selected mode name.

        Returns:
            str: Selected basis or mode name.
        """
        ...
    @property
    def value(self) -> int:
        """Return the primary weight threshold for this mode.

        Returns:
            int: Primary weight threshold, or 0 when no threshold is set.
        """
        ...
    @property
    def values(self) -> tuple[int, int]:
        """Return both weight thresholds, repeating the primary threshold for single-threshold modes.

        Returns:
            tuple[int, int]: Both weight thresholds. Single-threshold modes repeat their threshold.
        """
        ...

class CiSpace:
    """Completed determinant sets shared by every basis, without saved amplitudes."""

    def __init__(
        self,
        generators: Sequence[Operator],
        occupied_orbitals: Sequence[int],
        max_strings: Optional[int] = ...,
        max_branches: Optional[int] = ...,
        parameters: Optional[Sequence[float]] = ...,
        ci_coeff_tol: float = ...,
    ) -> None:
        """Build completed CI determinant sets shared by every basis.

        Args:
            generators (list[Operator]): G operators with sign=-1 in Schrödinger propagation order.
            occupied_orbitals (list[int]): Occupied reference spin-orbital indices.
            max_strings (int or None): Maximum determinant count at any step.
                If None, do not limit the count. Defaults to None.
            max_branches (int or None): Maximum GC branches examined per operator string during dooming.
                If None, examine all branches. Keep uncertain terms when this limit is reached.
                Defaults to None.
            parameters (list[float] or None): Matching fixed angles in radians for amplitude truncation.
                If None, construct exact reachable determinants without amplitudes. Defaults to None.
            ci_coeff_tol (float): Nonnegative amplitude threshold, used only with parameters.

        Raises:
            ValueError: Indices, parameters, threshold, or resource limits are invalid.
        """
        ...
    def ensure(self, step: int) -> None:
        """Validate a requested count against the completed CI data.

        Args:
            step (int): Number of completed Schrödinger propagation steps.

        Raises:
            ValueError: The count exceeds the generator count.
        """
        ...
    def sizes(self) -> list[int]:
        """Return determinant counts after each Schrödinger propagation step.

        Returns:
            list[int]: Counts starting with the reference determinant at zero steps.
        """
        ...

class NumericTermsGn:
    """Native G/N-basis terms."""

    def term_data(self) -> list[tuple[list[Operator], complex]]:
        """Copy numeric operator strings and their coefficients.

        Returns:
            list[tuple[list[Operator], complex]]: Independent term data.
        """
        ...

    def n_ops(self) -> int:
        """Count the distinct operator strings.

        Returns:
            int: Number of distinct operator strings.
        """
        ...
    def copy(self) -> NumericTermsGn:
        """Copy all stored operators and coefficients into independent terms.

        Returns:
            NumericTermsGn: Independent terms containing the result.
        """
        ...
    @property
    def coeff_dtype(self) -> str:
        """Return the stored coefficient type name.

        Returns:
            str: Stored coefficient type name.
        """
        ...
    @property
    def n_spin_orbitals(self) -> int:
        """Return the number of spin orbitals in the terms.

        Returns:
            int: Number of spin orbitals.
        """
        ...
    @property
    def width(self) -> int:
        """Return the number of 64-bit words used for spin-orbital indices.

        Returns:
            int: Number of 64-bit words per spin-orbital bit string.
        """
        ...

class NumericTermsGz:
    """Native G/Z-basis terms."""

    def term_data(self) -> list[tuple[list[Operator], complex]]:
        """Copy numeric operator strings and their coefficients.

        Returns:
            list[tuple[list[Operator], complex]]: Independent term data.
        """
        ...

    def n_ops(self) -> int:
        """Count the distinct operator strings.

        Returns:
            int: Number of distinct operator strings.
        """
        ...
    def copy(self) -> NumericTermsGz:
        """Copy all stored operators and coefficients into independent terms.

        Returns:
            NumericTermsGz: Independent terms containing the result.
        """
        ...
    @property
    def coeff_dtype(self) -> str:
        """Return the stored coefficient type name.

        Returns:
            str: Stored coefficient type name.
        """
        ...
    @property
    def n_spin_orbitals(self) -> int:
        """Return the number of spin orbitals in the terms.

        Returns:
            int: Number of spin orbitals.
        """
        ...
    @property
    def width(self) -> int:
        """Return the number of 64-bit words used for spin-orbital indices.

        Returns:
            int: Number of 64-bit words per spin-orbital bit string.
        """
        ...

class SymbolicTermsGc:
    """Native symbolic GC terms."""

    def n_ops(self) -> int:
        """Count the distinct operator strings.

        Returns:
            int: Number of distinct operator strings.
        """
        ...
    def copy(self) -> SymbolicTermsGc:
        """Copy all stored operators and coefficients into independent terms.

        Returns:
            SymbolicTermsGc: Independent terms containing the result.
        """
        ...
    def print_term(self, idx: int) -> None:
        """Print the stored term at idx.

        Args:
            idx (int): Zero-based stored term index.
        """
        ...
    def print_terms(self, start: int, end: int) -> None:
        """Print stored terms in the half-open range start..end.

        Args:
            start (int): Inclusive zero-based term index.
            end (int): Exclusive zero-based term index.
        """
        ...
    def print_all_terms(self) -> None:
        """Print all stored terms."""
        ...
    def n_pairs(self) -> int:
        """Count stored coefficient and trig-expression pairs.

        Returns:
            int: Number of coefficient and trig-expression pairs.
        """
        ...
    def get_term(self, idx: int) -> SymbolicTermGc:
        """Return the stored term at idx, or an error if the index is out of range.

        Args:
            idx (int): Zero-based stored term index.

        Returns:
            SymbolicTermGc: Copy of the requested symbolic term.

        Raises:
            IndexError: The term index is out of range.
        """
        ...
    def get_terms(self) -> list[SymbolicTermGc]:
        """Copy all stored terms into Python term objects.

        Returns:
            list[SymbolicTermGc]: Copies of all stored symbolic terms.
        """
        ...
    def get_stats(self) -> Stats:
        """Collect string lengths, weights, and trig_function counts for these terms.

        Returns:
            Stats: String lengths, weights, and trig_function counts.
        """
        ...

class NumericTermsGc:
    """Native numeric GC terms."""

    def term_data(self) -> list[tuple[list[Operator], complex]]:
        """Copy numeric terms as operator strings and coefficients.

        Returns:
            list[tuple[list[Operator], complex]]: Independent term data.
        """
        ...

    def n_ops(self) -> int:
        """Count the distinct operator strings.

        Returns:
            int: Number of distinct operator strings.
        """
        ...
    def copy(self) -> NumericTermsGc:
        """Copy all stored operators and coefficients into independent terms.

        Returns:
            NumericTermsGc: Independent terms containing the result.
        """
        ...
    def print_term(self, idx: int) -> None:
        """Print the stored term at idx.

        Args:
            idx (int): Zero-based stored term index.
        """
        ...
    def print_terms(self, start: int, end: int) -> None:
        """Print stored terms in the half-open range start..end.

        Args:
            start (int): Inclusive zero-based term index.
            end (int): Exclusive zero-based term index.
        """
        ...
    def print_all_terms(self) -> None:
        """Print all stored terms."""
        ...

class TrigFunction:
    """trig_function of one circuit parameter."""

    @property
    def kind(self) -> str:
        """str: Trig_function kind, C1, C2, S1, or S2."""
        ...
    @property
    def idx(self) -> int:
        """int: Zero-based circuit parameter index from 0 through 16383."""
        ...
    @property
    def imaginary_time(self) -> bool:
        """bool: Whether the parameter uses hyperbolic functions."""
        ...

class SymbolicTermGc:
    """One operator string with its symbolic coefficient expressions."""

    @property
    def ops(self) -> list[Operator]:
        """list[Operator]: Operators forming this term's operator string."""
        ...
    @property
    def coeffs(self) -> list[complex]:
        """list[complex]: Prefactors for the matching entries in trig_strs."""
        ...
    @property
    def trig_strs(self) -> list[list[TrigFunction]]:
        """list[list[TrigFunction]]: Trig expressions multiplied by the matching prefactors."""
        ...
    def n_trig_functions(self) -> dict[str, int]:
        """Count occurrences of each trig_function kind across all (coeff, trig_str) pairs.

        Returns:
            dict[str, int]: Counts of trig_functions by kind.
        """
        ...

class Stats:
    """String lengths, weights, and trig_function counts of symbolic terms."""

    @property
    def n_pairs_list(self) -> list[int]:
        """list[int]: Coefficient and trig-expression pair counts per operator string."""
        ...
    @property
    def op_lengths_list(self) -> list[int]:
        """list[int]: String length of each operator string."""
        ...
    @property
    def op_lens_minus_weights_list(self) -> list[int]:
        """list[int]: String length minus total index count for each operator string."""
        ...
    @property
    def op_weights_list(self) -> list[int]:
        """list[int]: Total spin-orbital index count of each operator string."""
        ...
    @property
    def trig_function_counts_by_string_length(self) -> dict[int, dict[str, int]]:
        """dict[int, dict[str, int]]: Trig_function kind counts grouped by string length."""
        ...
    @property
    def trig_function_counts_by_length_minus_weight(self) -> dict[int, dict[str, int]]:
        """dict[int, dict[str, int]]: Trig_function counts by string length minus index count."""
        ...
    @property
    def trig_function_counts_by_total_weight(self) -> dict[int, dict[str, int]]:
        """dict[int, dict[str, int]]: Trig_function kind counts grouped by total index count."""
        ...
    def __init__(
        self,
        n_pairs_list: Sequence[int],
        op_lengths_list: Sequence[int],
        op_weights_list: Sequence[int],
        op_lens_minus_weights_list: Sequence[int],
        trig_function_counts_by_string_length: dict[int, dict[str, int]],
        trig_function_counts_by_total_weight: dict[int, dict[str, int]],
        trig_function_counts_by_length_minus_weight: dict[int, dict[str, int]],
    ) -> None:
        """Store string lengths, weights, and trig_function counts in a statistics object.

        Args:
            n_pairs_list (list[int]): Coefficient and trig-expression pair counts per operator
                string.
            op_lengths_list (list[int]): String lengths.
            op_weights_list (list[int]): Total index counts per operator string.
            op_lens_minus_weights_list (list[int]): String length minus index count per operator
                string.
            trig_function_counts_by_string_length (dict[int, dict[str, int]]): trig_function kind counts grouped by operator
                length.
            trig_function_counts_by_total_weight (dict[int, dict[str, int]]): trig_function kind counts grouped by operator
                weight.
            trig_function_counts_by_length_minus_weight (dict[int, dict[str, int]]): trig_function kind counts grouped by length
                minus weight.
        """
        ...

class EnergyStats:
    """Energy contributions grouped by string length and weight."""

    @property
    def energy(self) -> float:
        """float: Total energy in hartree, including the supplied core constant."""
        ...
    @property
    def energy_by_string_length(self) -> dict[int, float]:
        """dict[int, float]: Electronic energy in hartree grouped by string length."""
        ...
    @property
    def constant_energy_by_string_length(self) -> dict[int, float]:
        """dict[int, float]: Constant-expression electronic energy grouped by string length."""
        ...
    @property
    def parameter_dependent_energy_by_string_length(self) -> dict[int, float]:
        """dict[int, float]: Parameter-dependent electronic energy grouped by string length."""
        ...
    @property
    def energy_by_length_minus_weight(self) -> dict[int, float]:
        """dict[int, float]: Electronic energy in hartree grouped by string length minus total index count."""
        ...
    @property
    def constant_energy_by_length_minus_weight(self) -> dict[int, float]:
        """dict[int, float]: Constant-expression energy grouped by string length minus total index count."""
        ...
    @property
    def parameter_dependent_energy_by_length_minus_weight(self) -> dict[int, float]:
        """dict[int, float]: Parameter-dependent energy grouped by string length minus total index count."""
        ...
    @property
    def energy_by_total_weight(self) -> dict[int, float]:
        """dict[int, float]: Electronic energy in hartree grouped by total index count."""
        ...
    @property
    def constant_energy_by_total_weight(self) -> dict[int, float]:
        """dict[int, float]: Constant-expression electronic energy grouped by total index count."""
        ...
    @property
    def parameter_dependent_energy_by_total_weight(self) -> dict[int, float]:
        """dict[int, float]: Parameter-dependent electronic energy grouped by total index count."""
        ...

def symbolic_energy_gc(
    terms: SymbolicTermsGc,
    params: Sequence[float],
    mo_occ: Sequence[float],
    core_constant: float = ...,
) -> float:
    """Evaluate symbolic terms at the supplied angles and reference occupations.

    Args:
        terms (SymbolicTermsGc): Terms in the basis required by this operation.
        params (list[float]): Angles in radians, in parameter-index order.
        mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
            blocks.
        core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
            energies when needed.

    Returns:
        float: Reference expectation plus the constant energy shift, in hartree.
    """
    ...

def symbolic_energy_with_stats_gc(
    terms: SymbolicTermsGc,
    params: Sequence[float],
    mo_occ: Sequence[float],
    core_constant: float = ...,
) -> EnergyStats:
    """Evaluate symbolic energy and group contributions by operator length and weight.

    Args:
        terms (SymbolicTermsGc): Terms in the basis required by this operation.
        params (list[float]): Angles in radians, in parameter-index order.
        mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
            blocks.
        core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
            energies when needed.

    Returns:
        EnergyStats: Energy and contributions grouped by length and weight, in hartree.
    """
    ...

def convert_numeric(
    terms: Union[NumericTermsGc, NumericTermsGn, NumericTermsGz],
    target: Basis,
    n_spin_orbitals: int,
    coeff_dtype: str,
) -> Union[NumericTermsGc, NumericTermsGn, NumericTermsGz]:
    """Convert numeric terms into independent terms in the target basis.

    Args:
        terms (object): Terms in the basis required by this operation.
        target (Basis): Basis of the returned independent terms.
        n_spin_orbitals (int): Number of spin orbitals. Indices are zero-based and less than this
            count.
        coeff_dtype (str): Coefficient type: "c64", "f64", or GC-only "f32".

    Returns:
        object: Independent numeric terms in the requested target basis.

    Raises:
        ValueError: The shapes, spin orbital indices, coefficient type, or target basis are unsupported.
    """
    ...

def convert_symbolic_gc(terms: SymbolicTermsGc, target: Basis) -> SymbolicTermsGc:
    """Convert symbolic GC terms into independent terms in the target GC basis.

    Args:
        terms (SymbolicTermsGc): Terms in the basis required by this operation.
        target (Basis): Basis of the returned independent terms.

    Returns:
        SymbolicTermsGc: Independent terms containing the result.

    Raises:
        ValueError: The shapes, spin orbital indices, coefficient type, or target basis are unsupported.
    """
    ...

def debug_trig_pairs_gc(terms: SymbolicTermsGc, max_groups: int = ...) -> None:
    """Print groups of duplicate trig_function operator strings to standard error.

    Args:
        terms (SymbolicTermsGc): Terms in the basis required by this operation.
        max_groups (int): Maximum number of duplicate groups to print.
    """
    ...

def numeric_from_symbolic_gc(terms: SymbolicTermsGc, parameters: Sequence[float]) -> NumericTermsGc:
    """Evaluate symbolic trig_functions to create an independent numeric GC terms.

    Args:
        terms (SymbolicTermsGc): Terms in the basis required by this operation.
        parameters (list[float]): Angles in radians, in parameter-index order.

    Returns:
        NumericTermsGc: Independent terms containing the result.

    Raises:
        ValueError: An angle parameter needed by the terms is missing.
    """
    ...

def filter_c_only_symbolic_gc(
    terms: SymbolicTermsGc, occupied_orbitals: Optional[Sequence[int]] = ...
) -> SymbolicTermsGc:
    """Copy symbolic terms containing only C operators, optionally truncating terms with zero reference expectation.

    Args:
        terms (SymbolicTermsGc): Terms in the basis required by this operation.
        occupied_orbitals (list[int] or None): Zero-based occupied spin-orbital indices of the
            reference determinant.
            If None, skip the reference-expectation check. Defaults to None.

    Returns:
        SymbolicTermsGc: Independent terms containing the result.
    """
    ...

def filter_c_only_numeric_gc(
    terms: NumericTermsGc, occupied_orbitals: Optional[Sequence[int]] = ...
) -> NumericTermsGc:
    """Copy numeric terms containing only C operators, optionally truncating terms with zero reference expectation.

    Args:
        terms (NumericTermsGc): Terms in the basis required by this operation.
        occupied_orbitals (list[int] or None): Zero-based occupied spin-orbital indices of the
            reference determinant.
            If None, skip the reference-expectation check. Defaults to None.

    Returns:
        NumericTermsGc: Independent terms containing the result.
    """
    ...

def from_integrals_gc(
    one_mo: NDArray[np.complex128],
    two_mo: NDArray[np.complex128],
    coeff_dtype: str = ...,
    basis: Basis = ...,
) -> SymbolicTermsGc:
    """Build symbolic GC Hamiltonian terms from spatial integrals.

    Args:
        one_mo (numpy.ndarray): Spatial one-electron integrals in hartree, shape (n, n).
        two_mo (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n).
            two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂.
            Thus two_mo[p,q,r,s] equals (ps|qr) in chemist notation.
            Indices p,s share one electron coordinate and spin label, and q,r share the other.
        basis (Basis): Ternary uses shared operators, and Quinary stores complete operator strings.
        coeff_dtype (str): Coefficient type: "c64", "f64", or GC-only "f32".

    Returns:
        SymbolicTermsGc: Independent terms containing the result.

    Raises:
        ValueError: The shapes, spin orbital indices, coefficient type, or target basis are unsupported.
    """
    ...

def from_integrals_uhf_gc(
    one_mo_s0: NDArray[np.complex128],
    one_mo_s1: NDArray[np.complex128],
    two_mo_s0s0: NDArray[np.complex128],
    two_mo_s0s1: NDArray[np.complex128],
    two_mo_s1s1: NDArray[np.complex128],
    coeff_dtype: str = ...,
    basis: Basis = ...,
) -> SymbolicTermsGc:
    """Build symbolic GC Hamiltonian terms from spin-dependent spatial integrals.

    Each two-electron block uses spatial-orbital indices with the following order:
    two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂.
    The p,s indices share spin σ, and q,r share spin τ.

    Args:
        one_mo_s0 (numpy.ndarray): Spin-0 spatial one-electron integrals in hartree, shape (n, n).
        one_mo_s1 (numpy.ndarray): Spin-1 spatial one-electron integrals in hartree, shape (n, n).
        two_mo_s0s0 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
            with block[p,q,r,s] = (ps|qr) in chemist notation. All indices use the indicated spin.
        two_mo_s0s1 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
            with block[p,q,r,s] = (ps|qr) in chemist notation. The p,s indices use spin 0 and q,r use spin 1.
        two_mo_s1s1 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
            with block[p,q,r,s] = (ps|qr) in chemist notation. All indices use the indicated spin.
        basis (Basis): Ternary uses shared operators, and Quinary stores complete operator strings.
        coeff_dtype (str): Coefficient type: "c64", "f64", or GC-only "f32".

    Returns:
        SymbolicTermsGc: Independent terms containing the result.

    Raises:
        ValueError: The shapes, spin orbital indices, coefficient type, or target basis are unsupported.
    """
    ...

def symbolic_from_numeric_gc(terms: NumericTermsGc) -> SymbolicTermsGc:
    """Copy numeric GC terms into constant symbolic expressions.

    Args:
        terms (NumericTermsGc): Terms in the basis required by this operation.

    Returns:
        SymbolicTermsGc: Independent terms containing the result.
    """
    ...

def expand_input_operators(
    ops_list: Sequence[Sequence[Operator]], coeffs: Optional[Sequence[complex]]
) -> tuple[list[list[Operator]], list[complex]]:
    """Expand disjoint G, C, N, and Z operator strings into G and C operator strings.

    Args:
        ops_list (list[list[Operator]]): Operator strings with disjoint spin-orbital indices.
        coeffs (list[complex] | None): One coefficient per string, set to 1.0 if None.
            Defaults to None.

    Returns:
        tuple[list[list[Operator]], list[complex]]: Expanded strings and their coefficients.

    Raises:
        ValueError: The coefficient count or an operator string is invalid.
    """
    ...

def symbolic_from_ops_gc(
    ops_list: Sequence[Sequence[Operator]],
    coeffs: Optional[Sequence[complex]] = ...,
    coeff_dtype: str = ...,
    basis: Basis = ...,
) -> SymbolicTermsGc:
    """Build symbolic GC terms from disjoint operator strings, merging matching operator strings.

    Args:
        ops_list (list[list[Operator]]): Operator strings with disjoint, zero-based spin-orbital
            indices within each operator string.
        coeffs (list[complex] or None): One coefficient per operator string.
            Set to 1.0 for each string if None. Defaults to None.
        basis (Basis): Ternary uses shared operators, and Quinary stores complete operator strings.
        coeff_dtype (str): Coefficient type: "c64", "f64", or GC-only "f32".

    Returns:
        SymbolicTermsGc: Independent terms containing the result.

    Raises:
        ValueError: The shapes, spin orbital indices, coefficient type, or target basis are unsupported.
    """
    ...

def numeric_from_ops_gc(
    ops_list: Sequence[Sequence[Operator]],
    coeffs: Optional[Sequence[complex]] = ...,
    coeff_dtype: str = ...,
    basis: Basis = ...,
) -> NumericTermsGc:
    """Build numeric GC terms from disjoint operator strings and merge matching strings.

    Args:
        ops_list (list[list[Operator]]): Operator strings with disjoint spin-orbital indices.
        coeffs (list[complex] or None): One coefficient per string, set to 1.0 if None.
            Defaults to None.
        coeff_dtype (str): Coefficient type, "c64", "f64", or "f32".
        basis (Basis): Ternary or Quinary output basis.

    Returns:
        NumericTermsGc: Independent numeric terms in the selected basis.

    Raises:
        ValueError: The strings, coefficients, coefficient type, or basis are invalid.
    """
    ...

def from_integrals_gn(
    one_mo: NDArray[np.complex128], two_mo: NDArray[np.complex128], coeff_dtype: str = ...
) -> NumericTermsGn:
    """Build G/N Hamiltonian terms from spatial integrals.

    Args:
        one_mo (numpy.ndarray): Spatial one-electron integrals in hartree, shape (n, n).
        two_mo (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n).
            two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂.
            Thus two_mo[p,q,r,s] equals (ps|qr) in chemist notation.
            Indices p,s share one electron coordinate and spin label, and q,r share the other.
        coeff_dtype (str): Coefficient type: "c64" or "f64".

    Returns:
        NumericTermsGn: Independent terms containing the Hamiltonian.

    Raises:
        ValueError: The shapes or coefficient type are unsupported.
    """
    ...

def from_integrals_uhf_gn(
    one_mo_s0: NDArray[np.complex128],
    one_mo_s1: NDArray[np.complex128],
    two_mo_s0s0: NDArray[np.complex128],
    two_mo_s0s1: NDArray[np.complex128],
    two_mo_s1s1: NDArray[np.complex128],
    coeff_dtype: str = ...,
) -> NumericTermsGn:
    """Build G/N Hamiltonian terms from spin-dependent spatial integrals.

    Each two-electron block uses spatial-orbital indices with the following order:
    two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂.
    The p,s indices share spin σ, and q,r share spin τ.

    Args:
        one_mo_s0 (numpy.ndarray): Spin-0 spatial one-electron integrals in hartree, shape (n, n).
        one_mo_s1 (numpy.ndarray): Spin-1 spatial one-electron integrals in hartree, shape (n, n).
        two_mo_s0s0 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
            with block[p,q,r,s] = (ps|qr) in chemist notation. All indices use spin 0.
        two_mo_s0s1 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
            with block[p,q,r,s] = (ps|qr) in chemist notation. The p,s indices use spin 0 and q,r use spin 1.
        two_mo_s1s1 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
            with block[p,q,r,s] = (ps|qr) in chemist notation. All indices use spin 1.
        coeff_dtype (str): Coefficient type: "c64" or "f64".

    Returns:
        NumericTermsGn: Independent terms containing the Hamiltonian.

    Raises:
        ValueError: The shapes or coefficient type are unsupported.
    """
    ...

def numeric_from_ops_gn(
    ops_list: Sequence[Sequence[Operator]],
    n_spin_orbitals: int,
    coeffs: Optional[Sequence[complex]] = ...,
    coeff_dtype: str = ...,
) -> NumericTermsGn:
    """Build G/N terms from disjoint GC operator strings, merging matching operator strings.

    Args:
        ops_list (list[list[Operator]]): GC operator strings with disjoint, zero-based spin-orbital
            indices within each operator string.
        n_spin_orbitals (int): Number of spin orbitals, at most 256.
        coeffs (list[complex] or None): One coefficient per operator string.
            Set to 1.0 for each string if None. Defaults to None.
        coeff_dtype (str): Coefficient type: "c64" or "f64".

    Returns:
        NumericTermsGn: Independent terms containing the result.

    Raises:
        ValueError: The operator strings, spin orbital indices, coefficients, or coefficient type are
            invalid.
    """
    ...

def numeric_hf_energy_gn(
    terms: NumericTermsGn, mo_occ: Sequence[float], core_constant: float = ...
) -> float:
    """Evaluate G/N terms on the supplied reference occupations.

    Args:
        terms (NumericTermsGn): G/N terms.
        mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
            blocks.
        core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
            energies when needed.

    Returns:
        float: Reference expectation plus the constant energy shift, in hartree.
    """
    ...

def numeric_hf_energy_with_cancellation_gn(
    terms: NumericTermsGn, mo_occ: Sequence[float], core_constant: float = ...
) -> tuple[float, float]:
    """Return the reference energy and absolute sum of G/N term contributions.

    Args:
        terms (NumericTermsGn): G/N terms.
        mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
            blocks.
        core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
            energies when needed.

    Returns:
        tuple[float, float]: Energy and absolute sum of term contributions in hartree. The constant
            shift is added only to the energy.
    """
    ...

def propagate_gn(
    terms: NumericTermsGn,
    exc: Operator,
    param_value: float,
    coeff_truncation: CoefficientTruncationMode = ...,
    future_generators: Optional[Sequence[Operator]] = ...,
    occupied_orbitals: Optional[Sequence[int]] = ...,
    ci_space: Optional[CiSpace] = ...,
    doom: DoomMode = ...,
    truncation: TruncationModeGn = ...,
    *,
    imaginary_time: bool = ...,
) -> None:
    """Propagate numeric GN terms through one excitation at the supplied angle.

    Args:
        terms (NumericTermsGn): Terms updated in place.
        exc (Operator): Nonempty G operator with creation indices in lower and annihilation indices in upper.
            Both index lists must have the same length, contain unique indices, and be disjoint.
            Indices must lie within the terms' number of spin orbitals. The relative sign may be +1 or -1.
            Coefficient-based CI requires sign=-1.
        param_value (float): Propagation angle in radians.
        coeff_truncation (CoefficientTruncationMode): Coefficient threshold for new branches.
        future_generators (list[Operator] or None): Remaining G operators with sign=-1 in Heisenberg propagation order.
            If None, omit future-generator data. Required when dooming is enabled. Defaults to None.
        occupied_orbitals (list[int] or None): Occupied reference spin orbitals.
            If None, omit reference occupations. Required for dooming or reference-dependent weight truncation. Defaults to None.
        ci_space (CiSpace or None): Completed exact or thresholded determinants matching doom.
            If None, omit CI data. Required for CI dooming modes. Defaults to None.
        doom (DoomMode): Rule for truncating terms that cannot contribute to the reference energy.
        truncation (TruncationModeGn): Weight thresholds for this basis.
        imaginary_time (bool): Apply imaginary-time propagation. Defaults to False.

    Raises:
        ValueError: Parameters, thresholds, or reference data are inconsistent.
    """
    ...

def export_ops_gz(
    terms: NumericTermsGz,
) -> list[tuple[list[int], list[int], list[int], int, float, float]]:
    """Export every stored G/Z operator and its coefficient as plain Python data.

    Args:
        terms (NumericTermsGz): G/Z terms, left unchanged.

    Returns:
        list[tuple[list[int], list[int], list[int], int, float, float]]: One tuple per operator
            with the G lower indices, G upper indices, Z indices, G sign, and the real and
            imaginary coefficient parts. Indices are zero-based spin-orbital indices.
    """
    ...

def from_integrals_gz(
    one_mo: NDArray[np.complex128], two_mo: NDArray[np.complex128], coeff_dtype: str = ...
) -> NumericTermsGz:
    """Build G/Z Hamiltonian terms from spatial integrals.

    Args:
        one_mo (numpy.ndarray): Spatial one-electron integrals in hartree, shape (n, n).
        two_mo (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n).
            two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂.
            Thus two_mo[p,q,r,s] equals (ps|qr) in chemist notation.
            Indices p,s share one electron coordinate and spin label, and q,r share the other.
        coeff_dtype (str): Coefficient type: "c64" or "f64".

    Returns:
        NumericTermsGz: Independent terms containing the Hamiltonian.

    Raises:
        ValueError: The shapes or coefficient type are unsupported.
    """
    ...

def from_integrals_uhf_gz(
    one_mo_s0: NDArray[np.complex128],
    one_mo_s1: NDArray[np.complex128],
    two_mo_s0s0: NDArray[np.complex128],
    two_mo_s0s1: NDArray[np.complex128],
    two_mo_s1s1: NDArray[np.complex128],
    coeff_dtype: str = ...,
) -> NumericTermsGz:
    """Build G/Z Hamiltonian terms from spin-dependent spatial integrals.

    Each two-electron block uses spatial-orbital indices with the following order:
    two_mo[p,q,r,s] = ∫∫ φ_p*(r₁) φ_q*(r₂) φ_r(r₂) φ_s(r₁) / |r₁ - r₂| dr₁ dr₂.
    The p,s indices share spin σ, and q,r share spin τ.

    Args:
        one_mo_s0 (numpy.ndarray): Spin-0 spatial one-electron integrals in hartree, shape (n, n).
        one_mo_s1 (numpy.ndarray): Spin-1 spatial one-electron integrals in hartree, shape (n, n).
        two_mo_s0s0 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
            with block[p,q,r,s] = (ps|qr) in chemist notation. All indices use spin 0.
        two_mo_s0s1 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
            with block[p,q,r,s] = (ps|qr) in chemist notation. The p,s indices use spin 0 and q,r use spin 1.
        two_mo_s1s1 (numpy.ndarray): Spatial two-electron integrals in hartree, shape (n, n, n, n),
            with block[p,q,r,s] = (ps|qr) in chemist notation. All indices use spin 1.
        coeff_dtype (str): Coefficient type: "c64" or "f64".

    Returns:
        NumericTermsGz: Independent terms containing the Hamiltonian.

    Raises:
        ValueError: The shapes or coefficient type are unsupported.
    """
    ...

def numeric_from_ops_gz(
    ops_list: Sequence[Sequence[Operator]],
    n_spin_orbitals: int,
    coeffs: Optional[Sequence[complex]] = ...,
    coeff_dtype: str = ...,
) -> NumericTermsGz:
    """Build G/Z terms from disjoint GC operator strings, merging matching operator strings.

    Args:
        ops_list (list[list[Operator]]): GC operator strings with disjoint, zero-based spin-orbital
            indices within each operator string.
        n_spin_orbitals (int): Number of spin orbitals, at most 256.
        coeffs (list[complex] or None): One coefficient per operator string.
            Set to 1.0 for each string if None. Defaults to None.
        coeff_dtype (str): Coefficient type: "c64" or "f64".

    Returns:
        NumericTermsGz: Independent terms containing the result.

    Raises:
        ValueError: The operator strings, spin orbital indices, coefficients, or coefficient type are
            invalid.
    """
    ...

def numeric_hf_energy_gz(
    terms: NumericTermsGz, mo_occ: Sequence[float], core_constant: float = ...
) -> float:
    """Evaluate G/Z terms on the supplied reference occupations.

    Args:
        terms (NumericTermsGz): G/Z terms.
        mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
            blocks.
        core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
            energies when needed.

    Returns:
        float: Reference expectation plus the constant energy shift, in hartree.
    """
    ...

def numeric_hf_energy_with_cancellation_gz(
    terms: NumericTermsGz, mo_occ: Sequence[float], core_constant: float = ...
) -> tuple[float, float]:
    """Return the reference energy and absolute sum of G/Z term contributions.

    Args:
        terms (NumericTermsGz): G/Z terms.
        mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
            blocks.
        core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
            energies when needed.

    Returns:
        tuple[float, float]: Energy and absolute sum of term contributions in hartree. The constant
            shift is added only to the energy.
    """
    ...

def propagate_gz(
    terms: NumericTermsGz,
    exc: Operator,
    param_value: float,
    coeff_truncation: CoefficientTruncationMode = ...,
    future_generators: Optional[Sequence[Operator]] = ...,
    occupied_orbitals: Optional[Sequence[int]] = ...,
    ci_space: Optional[CiSpace] = ...,
    doom: DoomMode = ...,
    truncation: TruncationModeGz = ...,
    *,
    imaginary_time: bool = ...,
) -> None:
    """Propagate numeric GZ terms through one excitation at the supplied angle.

    Args:
        terms (NumericTermsGz): Terms updated in place.
        exc (Operator): Nonempty G operator with creation indices in lower and annihilation indices in upper.
            Both index lists must have the same length, contain unique indices, and be disjoint.
            Indices must lie within the terms' number of spin orbitals. The relative sign may be +1 or -1.
            Coefficient-based CI requires sign=-1.
        param_value (float): Propagation angle in radians.
        coeff_truncation (CoefficientTruncationMode): Coefficient threshold for new branches.
        future_generators (list[Operator] or None): Remaining G operators with sign=-1 in Heisenberg propagation order.
            If None, omit future-generator data. Required when dooming is enabled. Defaults to None.
        occupied_orbitals (list[int] or None): Occupied reference spin orbitals.
            If None, omit reference occupations. Required for dooming or reference-dependent weight truncation. Defaults to None.
        ci_space (CiSpace or None): Completed exact or thresholded determinants matching doom.
            If None, omit CI data. Required for CI dooming modes. Defaults to None.
        doom (DoomMode): Rule for truncating terms that cannot contribute to the reference energy.
        truncation (TruncationModeGz): Weight thresholds for this basis.
        imaginary_time (bool): Apply imaginary-time propagation. Defaults to False.

    Raises:
        ValueError: Parameters, thresholds, or reference data are inconsistent.
    """
    ...

def terms_stats_gz(terms: NumericTermsGz, count_distinct: bool = ...) -> dict[str, Any]:
    """Return statistics for all terms for G/Z terms.

    Args:
        terms (NumericTermsGz): G/Z terms.
        count_distinct (bool): Count distinct G and Z parts when True. Otherwise both counts are zero.

    Returns:
        dict[str, Any]: `n_terms`, the distinct counts `n_distinct_g` and `n_distinct_z`, the
            dimension-normalized squared Hilbert-Schmidt norm `hs_norm2`, the coefficient sum `abs_sum`,
            and the lists `w_count`, `w_abs`, and `w_sq` indexed by Majorana weight.
    """
    ...

def weight_joint_gz(terms: NumericTermsGz) -> dict[str, Any]:
    """Return coefficient sums on the joint grid of G weight and Z weight.

    Args:
        terms (NumericTermsGz): G/Z terms.

    Returns:
        dict[str, Any]: Grid sizes `n_g` and `n_z`, and the flat row-major lists `count`, `abs`,
            and `sq` of length `n_g * n_z`, indexed by `g_weight * n_z + z_weight`.
    """
    ...

def symbolic_hf_energy_gc(
    terms: SymbolicTermsGc, mo_occ: Sequence[float], core_constant: float = ...
) -> float:
    """Evaluate symbolic coefficients on the reference, treating every trig_function as one.

    Args:
        terms (SymbolicTermsGc): Terms in the basis required by this operation.
        mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
            blocks.
        core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
            energies when needed.

    Returns:
        float: Reference expectation plus the constant energy shift, in hartree.
    """
    ...

def numeric_hf_energy_gc(
    terms: NumericTermsGc, mo_occ: Sequence[float], core_constant: float = ...
) -> float:
    """Evaluate numeric GC terms on the supplied reference occupations.

    Args:
        terms (NumericTermsGc): Terms in the basis required by this operation.
        mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
            blocks.
        core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
            energies when needed.

    Returns:
        float: Reference expectation plus the constant energy shift, in hartree.
    """
    ...

def numeric_hf_energy_with_cancellation_gc(
    terms: NumericTermsGc, mo_occ: Sequence[float], core_constant: float = ...
) -> tuple[float, float]:
    """Return the reference energy and absolute sum of numeric GC contributions.

    Args:
        terms (NumericTermsGc): Terms in the basis required by this operation.
        mo_occ (list[float]): Reference occupations, zero or one per spin orbital, in two spin
            blocks.
        core_constant (float): Constant energy shift in hartree, including nuclear and frozen-core
            energies when needed.

    Returns:
        tuple[float, float]: Energy and absolute sum of term contributions in hartree. The constant
            shift is added only to the energy.
    """
    ...

def numeric_terms_stats_gc(terms: NumericTermsGc, count_distinct: bool = ...) -> dict[str, Any]:
    """Count numeric GC terms, operators, and storage sizes.

    Args:
        terms (NumericTermsGc): Terms in the basis required by this operation.
        count_distinct (bool): Count distinct operator index sets when True.

    Returns:
        dict: Counts and histograms for the requested terms or propagation step.
    """
    ...

def propagate_gc(
    terms: NumericTermsGc,
    exc: Operator,
    param_value: float,
    coeff_truncation: CoefficientTruncationMode = ...,
    future_generators: Optional[Sequence[Operator]] = ...,
    occupied_orbitals: Optional[Sequence[int]] = ...,
    ci_space: Optional[CiSpace] = ...,
    doom: DoomMode = ...,
    truncation: TruncationModeGc = ...,
    *,
    imaginary_time: bool = ...,
) -> None:
    """Propagate numeric GC terms through one excitation at the supplied angle.

    Args:
        terms (NumericTermsGc): Terms updated in place.
        exc (Operator): Nonempty G operator with creation indices in lower and annihilation indices in upper.
            Both index lists must have the same length, contain unique indices, and be disjoint.
            Indices must lie within the terms' number of spin orbitals. The relative sign may be +1 or -1.
            Coefficient-based CI requires sign=-1.
        param_value (float): Propagation angle in radians.
        coeff_truncation (CoefficientTruncationMode): Coefficient threshold for new branches.
        future_generators (list[Operator] or None): Remaining G operators with sign=-1 in Heisenberg propagation order.
            If None, omit future-generator data. Required when dooming is enabled. Defaults to None.
        occupied_orbitals (list[int] or None): Occupied reference spin orbitals.
            If None, omit reference occupations. Required for dooming or reference-dependent weight truncation. Defaults to None.
        ci_space (CiSpace or None): Completed exact or thresholded determinants matching doom.
            If None, omit CI data. Required for CI dooming modes. Defaults to None.
        doom (DoomMode): Rule for truncating terms that cannot contribute to the reference energy.
        truncation (TruncationModeGc): Weight thresholds for this basis.
        imaginary_time (bool): Apply imaginary-time propagation. Defaults to False.

    Raises:
        ValueError: Parameters, thresholds, or reference data are inconsistent.
    """
    ...

def reduce_symbolic_gc(terms: SymbolicTermsGc) -> SymbolicTermsGc:
    """Reduce symbolic GC operator strings into the Quinary basis without changing trig_functions.

    Args:
        terms (SymbolicTermsGc): Terms in the basis required by this operation.

    Returns:
        SymbolicTermsGc: Independent terms containing the result.
    """
    ...

def propagate_symbolic_gc(
    terms: SymbolicTermsGc,
    exc: Operator,
    param_idx: int,
    coeff_truncation: CoefficientTruncationMode,
    basis: Basis,
    doom_mode: DoomMode,
    future_generators: Optional[Sequence[Operator]] = ...,
    occupied_orbitals: Optional[Sequence[int]] = ...,
    ci_space: Optional[CiSpace] = ...,
    truncation: Optional[TruncationModeGc] = ...,
    *,
    imaginary_time: bool = ...,
) -> None:
    """Propagate symbolic GC terms in place using the supplied parameter index.

    Args:
        terms (SymbolicTermsGc): Terms in the basis required by this operation.
        exc (Operator): Nonempty G operator with creation indices in lower and annihilation indices in upper.
            Both index lists must have the same length, contain unique indices, and be disjoint.
            Indices must lie within the terms' number of spin orbitals. The relative sign may be +1 or -1.
        param_idx (int): Zero-based angle parameter index, at most 16383.
        coeff_truncation (CoefficientTruncationMode): Truncate each new expression contribution
            using its numeric prefactor and the output operator weights, without evaluating angles.
        basis (Basis): GC representation, Ternary or Quinary.
        doom_mode (DoomMode): Rule for removing terms that cannot contribute on the reference state.
        future_generators (list[Operator] or None): Remaining G operators with sign=-1 in propagation order.
            If None, omit future-generator data. Required when dooming is enabled. Defaults to None.
        occupied_orbitals (list[int] or None): Zero-based occupied spin-orbital indices of the
            reference determinant.
            If None, omit reference occupations. Required when dooming is enabled. Defaults to None.
        ci_space (object or None): CI determinant space for exact reachability checks, matching this
            basis.
            If None, omit CI data. Required for CI dooming modes. Defaults to None.
        truncation (TruncationModeGc or None): Weight truncation on new propagation branches.
            If None, use NoTruncation. Defaults to None.
        imaginary_time (bool): Apply imaginary-time propagation. Defaults to False.

    Raises:
        ValueError: The truncation settings, reference data, or generator sequence are inconsistent.
    """
    ...

class SymbolicTermsGnGz:
    """Native symbolic coefficients for number or parity operators."""

    def term_data(
        self,
    ) -> list[tuple[list[Operator], list[tuple[complex, list[TrigFunction]]]]]:
        """Copy symbolic operator strings and their expression data.

        Returns:
            list: Independent operator strings and coefficient and trig-function pairs.
        """
        ...

    def n_ops(self) -> int:
        """Count distinct operator strings.

        Returns:
            int: Number of operators with nonzero expression coefficients.
        """
        ...
    def n_pairs(self) -> int:
        """Count coefficient and expression pairs.

        Returns:
            int: Number of stored expression coefficients.
        """
        ...
    def copy(self) -> SymbolicTermsGnGz:
        """Copy the operators, coefficients, and shared trig expressions.

        Returns:
            SymbolicTermsGnGz: Independent terms.
        """
        ...
    def evaluate(self, parameters: Sequence[float]) -> Union[NumericTermsGn, NumericTermsGz]:
        """Evaluate all trig expressions in the stored basis.

        Args:
            parameters (list[float]): Finite angles in radians indexed by parameter number.

        Returns:
            object: Numeric number or parity terms with the same coefficient type.

        Raises:
            ValueError: A required angle is missing or nonfinite.
        """
        ...
    def propagate(
        self,
        exc: Operator,
        param_idx: int,
        coeff_truncation: CoefficientTruncationMode,
        doom_mode: DoomMode,
        future_generators: Optional[Sequence[Operator]],
        occupied_orbitals: Optional[Sequence[int]],
        ci_space: Optional[CiSpace],
        gn_truncation: TruncationModeGn,
        gz_truncation: TruncationModeGz,
        *,
        imaginary_time: bool = ...,
    ) -> None:
        """Propagate with the native number or parity kernel and save trig expressions.

        Args:
            exc (Operator): Nonempty G operator with creation indices in lower and annihilation indices in upper.
            Both index lists must have the same length, contain unique indices, and be disjoint.
            Indices must lie within the terms' number of spin orbitals. The relative sign may be +1 or -1.
            param_idx (int): Angle parameter index from 0 through 16383.
            coeff_truncation (CoefficientTruncationMode): Truncate each new expression contribution
                using its numeric prefactor and output operator weights, without evaluating angles.
            doom_mode (DoomMode): Off, Dooming, or CIDooming.
            future_generators (list[Operator] or None): Remaining G operators with sign=-1 in Heisenberg propagation order.
            occupied_orbitals (list[int] or None): Occupied reference spin orbitals.
            ci_space (CiSpace or None): Reachability context for CIDooming.
            gn_truncation (TruncationModeGn): Number-basis weight truncation.
            gz_truncation (TruncationModeGz): Parity-basis weight truncation.
            imaginary_time (bool): Apply imaginary-time propagation. Defaults to False.

        Raises:
            ValueError: Parameters or reachability data are inconsistent, or real coefficients
                cannot represent a resulting imaginary propagation branch.
        """
        ...

def symbolic_from_numeric_gn_gz(
    terms: Union[NumericTermsGc, NumericTermsGn, NumericTermsGz],
    basis: Basis,
    n_spin_orbitals: int,
    coeff_dtype: str,
) -> SymbolicTermsGnGz:
    """Build constant symbolic number or parity terms from numeric terms.

    Args:
        terms (object): Native numeric terms.
        basis (Basis): GN or GZ target representation.
        n_spin_orbitals (int): Number of spin orbitals, at most 256.
        coeff_dtype (str): Stored coefficient type, c64 or f64.

    Returns:
        SymbolicTermsGnGz: Independent constant expressions.

    Raises:
        ValueError: The target basis, number of spin orbitals, or coefficient type is invalid.
    """
    ...

def convert_symbolic_all(
    terms: Union[SymbolicTermsGc, SymbolicTermsGnGz],
    target: Basis,
    n_spin_orbitals: int,
    coeff_dtype: str,
) -> Union[SymbolicTermsGc, SymbolicTermsGnGz]:
    """Convert symbolic terms between all four bases without evaluating trig expressions.

    Args:
        terms (object): Native symbolic terms.
        target (Basis): Requested representation.
        n_spin_orbitals (int): Number of spin orbitals.
        coeff_dtype (str): Stored coefficient type.

    Returns:
        object: Independent symbolic terms with unchanged trig expressions.

    Raises:
        ValueError: The target number of spin orbitals or coefficient type is invalid.
    """
    ...
