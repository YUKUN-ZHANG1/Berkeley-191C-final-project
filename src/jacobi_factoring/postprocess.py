"""Turn a measured frequency into a candidate without knowing the factors."""

from fractions import Fraction


# Return the nearest reduced fraction to y/M with denominator <= bound [J05]
def reconstruct(y: int, M: int, bound: int) -> Fraction:
    if M < 1 or bound < 1:
        raise ValueError("The scale and denominator bound must be positive")

    return Fraction(y, M).limit_denominator(bound)


# Check whether 1 < candidate < N divides N exactly [R01]
def is_nontrivial_factor(candidate: int, N: int) -> bool:
    return 1 < candidate < N and N % candidate == 0
