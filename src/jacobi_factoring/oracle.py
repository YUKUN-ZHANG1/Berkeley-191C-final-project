"""Build a classical phase table from N and the declared input conventions.

This evaluates the ideal phase function; it is not a reversible quantum circuit
and supplies no quantum resource counts. No known factors enter this module.
"""

import math

from .conventions import input_to_label, register_size
from .number_theory import jacobi


def generate_phase_table(
    N: int, bound: int, zero_phase: int = 1,
) -> tuple[list[int], list[dict]]:
    """Return label-indexed phases and positive-input-ordered diagnostic rows.

    N is positive and odd; bound is B_max. A zero Jacobi symbol is replaced
    by zero_phase, which must be +1 or -1. Keeping its amplitude, rather than
    deleting that input, preserves the unitary phase-oracle interpretation.

    Each diagnostic row records x, label, displayed bits, gcd, raw Jacobi
    symbol, and chosen phase. These fields preserve the reference CSV schema.
    """
    if N <= 0 or N % 2 == 0:
        raise ValueError("The modulus must be positive and odd")
    if zero_phase not in (-1, 1):
        raise ValueError("The zero-symbol phase must be +1 or -1")
    ell, M = register_size(bound)
    phases = [0] * M
    rows = []
    for x in range(1, M + 1):
        value = jacobi(x, N)
        phase = value if value else zero_phase
        label = input_to_label(x, M)
        phases[label] = phase
        rows.append(dict(
            x=x, label=label, bits=f"{label:0{ell}b}",
            gcd=math.gcd(x, N), jacobi=value, phase=phase,
        ))
    return phases, rows
