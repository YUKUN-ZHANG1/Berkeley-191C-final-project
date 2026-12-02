"""Turn a measured frequency into a candidate without knowing the factors.

Reconstruction uses only y/M and B_max. Divisibility then checks the chosen
denominator against N; it never uses the ground-truth Q to prefer a candidate.
"""

from fractions import Fraction


def reconstruct(y: int, M: int, bound: int) -> Fraction:
    """Return the nearest reduced fraction to y/M with denominator <= bound.

    Fraction.limit_denominator uses exact rational arithmetic. Equal-distance
    ties prefer the smaller denominator, then the smaller fraction. Measurements
    use 0 <= y < M; the mathematical helper also accepts other integer y.
    """
    if M < 1 or bound < 1:
        raise ValueError("The scale and denominator bound must be positive")
    return Fraction(y, M).limit_denominator(bound)


def is_nontrivial_factor(candidate: int, N: int) -> bool:
    """Check whether 1 < candidate < N divides N exactly."""
    return 1 < candidate < N and N % candidate == 0
