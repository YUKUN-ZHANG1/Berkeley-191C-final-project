"""Shared register and Fourier conventions for the mathematical reference."""

# Label zero represents positive M; the Fourier exponent is negative [C01, C02]
FOURIER_SIGN = -1


# Return (ell, M), with M = 2**ell strictly greater than bound**2 [C01]
def register_size(bound: int) -> tuple[int, int]:
    if bound < 1:
        raise ValueError("The denominator bound must be positive")

    ell = (bound * bound).bit_length()
    return ell, 2**ell


# Require a positive power of two, as appropriate for a qubit register [C01]
def _validate_register_size(M: int) -> None:
    if M < 1 or M & (M - 1):
        raise ValueError("The register size must be a positive power of two")


# Encode a positive input 1 <= x <= M as a register label [C01]
def input_to_label(x: int, M: int) -> int:
    _validate_register_size(M)
    if not 1 <= x <= M:
        raise ValueError("The input must lie in 1..M")

    return x % M


# Decode a register label; in particular, decode zero as positive M [C01]
def label_to_input(label: int, M: int) -> int:
    _validate_register_size(M)
    if not 0 <= label < M:
        raise ValueError("The register label must lie in 0..M-1")

    return M if label == 0 else label
