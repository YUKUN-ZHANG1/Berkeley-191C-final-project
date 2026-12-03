"""Build a classical phase table from N and the declared input conventions."""

import math

from .conventions import input_to_label, register_size
from .number_theory import jacobi


# Return label-indexed phases and positive-input-ordered diagnostic rows [A01]
def generate_phase_table(
    N: int, bound: int, zero_phase: int = 1,
) -> tuple[list[int], list[dict]]:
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
            x=x, label=label, bits= f"{label:0{ell}b}",
            gcd=math.gcd(x, N), jacobi=value, phase=phase,
        ))

    return phases, rows
