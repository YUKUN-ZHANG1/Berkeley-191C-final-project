"""Shared register and Fourier conventions for the mathematical reference.

The physical inputs are the positive integers 1, ..., M, while a register has
labels 0, ..., M-1. Label zero therefore represents x = M, not x = 0. Phase
arrays are indexed by register label. Displayed bit strings are most-significant
bit first; no simulator-specific qubit ordering is introduced here.

For label-indexed phases p[r], the ideal output amplitude is
    a[y] = sum(p[r] * exp(-2*pi*i*r*y/M) for r in range(M)) / M.
The 1/M includes both uniform preparation and the normalized Fourier transform.
"""

FOURIER_SIGN = -1


def register_size(bound: int) -> tuple[int, int]:
    """Return (ell, M), with M = 2**ell strictly greater than bound**2.

    The supplied bound is B_max, the upper bound on Q. Integer bit lengths
    compute floor(log2(bound**2)) + 1 exactly, even for very large bounds.
    """
    if bound < 1:
        raise ValueError("The denominator bound must be positive")
    ell = (bound * bound).bit_length()
    return ell, 2**ell


def _validate_register_size(M: int) -> None:
    """Require a positive power of two, as appropriate for a qubit register."""
    if M < 1 or M & (M - 1):
        raise ValueError("The register size must be a positive power of two")


def input_to_label(x: int, M: int) -> int:
    """Encode a positive input 1 <= x <= M as a register label."""
    _validate_register_size(M)
    if not 1 <= x <= M:
        raise ValueError("The input must lie in 1..M")
    return x % M


def label_to_input(label: int, M: int) -> int:
    """Decode a register label; in particular, decode zero as positive M."""
    _validate_register_size(M)
    if not 0 <= label < M:
        raise ValueError("The register label must lie in 0..M-1")
    return M if label == 0 else label
