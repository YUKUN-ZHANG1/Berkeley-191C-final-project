"""Ideal Fourier distributions from a label-indexed phase table.

For M unit-magnitude phases, uniform preparation and the negative-exponent
Fourier transform give
    a[y] = sum(phases[r] * exp(-2*pi*i*r*y/M) for r in range(M)) / M.
The two 1/sqrt(M) factors account for the final 1/M normalization.

Inputs already follow conventions.py: label zero represents positive input M.
Neither backend shifts, reorders, pads, or drops entries. This is an in-memory
classical simulation of the ideal distribution, not a decomposed quantum circuit.
"""

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Complex
from time import perf_counter

from ..conventions import FOURIER_SIGN


@dataclass(frozen=True)
class FourierDistribution:
    """Full output distribution and classical stage timings, in seconds.

    Both lists are indexed by the measured label y. Amplitudes use double-
    precision complex arithmetic; probabilities are abs(a[y])**2. Timings cover
    the transform call (including validation and array conversion) and probability
    construction separately. The first FFT call also includes the NumPy import.
    Phase generation and rational reconstruction are outside these timings.
    """

    amplitudes: list[complex]
    probabilities: list[float]
    backend: str
    transform_seconds: float
    probability_seconds: float

    @property
    def total_probability(self) -> float:
        """Return the computed probability mass without renormalizing it."""
        return sum(self.probabilities)

    @property
    def normalization_error(self) -> float:
        """Return the absolute difference between total probability and one."""
        return abs(self.total_probability - 1.0)


def _validate_phases(phases: Sequence[complex]) -> None:
    """Require a nonempty qubit-register vector of finite unit phases.

    A's oracle supplies +/-1. Complex unit phases are also accepted, which lets
    analytic test cases detect a reversed Fourier sign or reordered output.
    A zero Jacobi value must already have been extended to a unit phase by A.
    """
    M = len(phases)
    if M < 1 or M & (M - 1):
        raise ValueError("The phase count must be a positive power of two")
    for phase in phases:
        if not isinstance(phase, Complex) or not math.isclose(
            abs(phase), 1.0, rel_tol=0.0, abs_tol=1e-12,
        ):
            raise ValueError("Each phase must be a finite number of unit magnitude")


def dft_amplitudes(phases: Sequence[complex]) -> list[complex]:
    """Compute all a[y] by direct O(M**2) summation using only the standard library.

    This preserves the original reference's summation and arithmetic order, so
    it remains the small-instance reference against which FFT is checked.
    """
    _validate_phases(phases)
    M = len(phases)
    return [
        sum(
            phases[r] * cmath.exp(FOURIER_SIGN * 2j * math.pi * r * y / M)
            for r in range(M)
        ) / M
        for y in range(M)
    ]


def fft_amplitudes(phases: Sequence[complex]) -> list[complex]:
    """Compute the same a[y] in O(M log M) using the optional NumPy backend.

    NumPy's forward FFT uses the required negative exponent. norm='forward'
    supplies exactly 1/M; using norm='ortho' would miss uniform preparation's
    extra 1/sqrt(M). No fftshift or label-zero correction is needed.
    See https://numpy.org/doc/2.1/reference/routines.fft.html for conventions.

    NumPy is imported only here, so the DFT reference works without it. The
    pinned dependency and tested Python version are in requirements-fft.txt.
    """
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


def probabilities_from_amplitudes(amplitudes: Sequence[complex]) -> list[float]:
    """Return abs(a[y])**2 for every y, without rescaling the resulting mass.

    Input amplitudes must be finite numbers in a nonempty power-of-two-length
    vector. They need not be normalized: retaining any mass error is useful
    when checking a transform's numerical accuracy.
    """
    M = len(amplitudes)
    if M < 1 or M & (M - 1):
        raise ValueError("The amplitude count must be a positive power of two")
    probabilities = []
    for amplitude in amplitudes:
        if not isinstance(amplitude, Complex) or not math.isfinite(abs(amplitude)):
            raise ValueError("Each amplitude must be a finite number")
        probabilities.append(abs(amplitude)**2)
    return probabilities


def fourier_distribution(
    phases: Sequence[complex], *, backend: str = 'dft',
) -> FourierDistribution:
    """Run the selected backend and return the full distribution and timings.

    backend is explicitly 'dft' or 'fft'; missing NumPy never silently changes
    it. DFT is the compatibility default. Both paths return ordinary Python
    lists so subsequent reconstruction and CSV export use the same interface.
    """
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
