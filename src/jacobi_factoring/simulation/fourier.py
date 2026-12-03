"""Ideal Fourier distributions from a label-indexed phase table."""

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Complex
from time import perf_counter

from ..conventions import FOURIER_SIGN


@dataclass(frozen=True)
class FourierDistribution:
    """Full output distribution and classical stage timings, in seconds. [B04]"""

    amplitudes: list[complex]
    probabilities: list[float]
    backend: str
    transform_seconds: float
    probability_seconds: float

    @property
    # Return the computed probability mass without renormalizing it [B04]
    def total_probability(self) -> float:
        return sum(self.probabilities)

    @property
    # Return the absolute difference between total probability and one [B04]
    def normalization_error(self) -> float:
        return abs(self.total_probability - 1.0)


# Require a nonempty qubit-register vector of finite unit phases [B04]
def _validate_phases(phases: Sequence[complex]) -> None:
    M = len(phases)
    if M < 1 or M & (M - 1):
        raise ValueError("The phase count must be a positive power of two")

    for phase in phases:
        if not isinstance(phase, Complex) or not math.isclose(
            abs(phase), 1.0, rel_tol=0.0, abs_tol=1e-12,
        ):
            raise ValueError("Each phase must be a finite number of unit magnitude")


# Compute all a[y] by direct O(M**2) summation using only the standard library [B04]
def dft_amplitudes(phases: Sequence[complex]) -> list[complex]:
    _validate_phases(phases)
    M = len(phases)

    return [
        sum(
            phases[r] * cmath.exp(FOURIER_SIGN * 2j * math.pi * r * y / M)
            for r in range(M)
        ) / M
        for y in range(M)
    ]


# Compute the same a[y] in O(M log M) using the optional NumPy backend [B04]
def fft_amplitudes(phases: Sequence[complex]) -> list[complex]:
    _validate_phases(phases)

    try:
        import numpy as np
    except ModuleNotFoundError as error:
        if error.name != 'numpy':
            raise
        raise ModuleNotFoundError(
            "The FFT backend requires NumPy. Install requirements-fft.txt "
            "with a compatible Python interpreter (tested: Python 3.13)."
        ) from error

    values = np.asarray(phases, dtype=np.complex128)
    return np.fft.fft(values, norm='forward').tolist()


# Return abs(a[y])**2 for every y, without rescaling the resulting mass [B04]
def probabilities_from_amplitudes(amplitudes: Sequence[complex]) -> list[float]:
    M = len(amplitudes)
    if M < 1 or M & (M - 1):
        raise ValueError("The amplitude count must be a positive power of two")

    probabilities = []
    for amplitude in amplitudes:
        if not isinstance(amplitude, Complex) or not math.isfinite(abs(amplitude)):
            raise ValueError("Each amplitude must be a finite number")
        probabilities.append(abs(amplitude)**2)

    return probabilities


# Run the selected backend and return the full distribution and timings [B04]
def fourier_distribution(
    phases: Sequence[complex], *, backend: str = 'dft',
) -> FourierDistribution:
    if backend == 'dft':
        transform = dft_amplitudes
    elif backend == 'fft':
        transform = fft_amplitudes
    else:
        raise ValueError("The Fourier backend must be 'dft' or 'fft'")

    start = perf_counter()
    amplitudes = transform(phases)
    transform_seconds = perf_counter() - start
    
    start = perf_counter()
    probabilities = probabilities_from_amplitudes(amplitudes)
    probability_seconds = perf_counter() - start

    return FourierDistribution(
        amplitudes=amplitudes,
        probabilities=probabilities,
        backend=backend,
        transform_seconds=transform_seconds,
        probability_seconds=probability_seconds,
    )
