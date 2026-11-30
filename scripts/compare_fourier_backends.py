"""Compare group B backends and print compact JSON metrics without writing datasets.

Example: python3.13 scripts/compare_fourier_backends.py --bound 8
Larger FFT-only example: add --backend fft --bound 64.
This is a focused correctness/timing check, not the planned experiment runner.
"""

import argparse
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jacobi_factoring.conventions import FOURIER_SIGN, register_size
from jacobi_factoring.oracle import generate_phase_table
from jacobi_factoring.simulation.fourier import fft_amplitudes, fourier_distribution


def main() -> int:
    """Time phase generation and Fourier stages, retaining numerical mass errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modulus', type=int, default=45, help='Positive odd N')
    parser.add_argument('--bound', type=int, default=8, help='Positive B_max')
    parser.add_argument('--zero-phase', type=int, choices=[-1, 1], default=1)
    parser.add_argument('--backend', choices=['both', 'dft', 'fft'], default='both')
    args = parser.parse_args()
    backends = ['dft', 'fft'] if args.backend == 'both' else [args.backend]

    try:
        # Phase generation is A's work; time it separately from B's transforms.
        start = perf_counter()
        phases, _ = generate_phase_table(args.modulus, args.bound, args.zero_phase)
        phase_seconds = perf_counter() - start
        ell, M = register_size(args.bound)

        # Load NumPy and run a one-point FFT before timing the real transform.
        # This excludes cold import overhead; each reported stage is one run.
        if 'fft' in backends:
            fft_amplitudes([1])
        distributions = {
            backend: fourier_distribution(phases, backend=backend)
            for backend in backends
        }
    except (ValueError, ModuleNotFoundError) as error:
        parser.error(str(error))

    report = dict(
        N=args.modulus, B_max=args.bound, zero_phase=args.zero_phase, ell=ell, M=M,
        input_encoding='positive 1..M; label zero represents M',
        fourier_sign=FOURIER_SIGN, amplitude_normalization='1/M',
        precision='complex128 amplitudes; float64 probabilities',
        python_version=platform.python_version(),
        numpy_version=importlib.metadata.version('numpy') if 'fft' in backends else None,
        fft_import_warmed_up='fft' in backends,
        timing_repetitions=1,
        phase_generation_seconds=phase_seconds,
        backends={
            backend: dict(
                transform_seconds=result.transform_seconds,
                probability_seconds=result.probability_seconds,
                total_probability=result.total_probability,
                normalization_error=result.normalization_error,
            )
            for backend, result in distributions.items()
        },
    )

    # Compare complex amplitudes as well as probabilities: probabilities alone
    # can hide a sign/conjugation error for the real Jacobi phase table.
    tolerance = 1e-12
    passed = all(
        result.normalization_error <= tolerance for result in distributions.values()
    )
    if args.backend == 'both':
        dft, fft = distributions['dft'], distributions['fft']
        amplitude_error = max(abs(a - b) for a, b in zip(dft.amplitudes, fft.amplitudes))
        probability_error = max(
            abs(a - b) for a, b in zip(dft.probabilities, fft.probabilities)
        )
        passed = passed and max(amplitude_error, probability_error) <= tolerance
        report['comparison'] = dict(
            max_amplitude_difference=amplitude_error,
            max_probability_difference=probability_error,
        )
    report['absolute_tolerance'] = tolerance
    report['checks_passed'] = passed
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
