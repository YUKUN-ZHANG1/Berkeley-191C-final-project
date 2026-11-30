"""Analytic and independent cross-backend checks for the ideal Fourier module."""

import cmath
import importlib.util
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jacobi_factoring.oracle import generate_phase_table
from jacobi_factoring.simulation.fourier import (
    dft_amplitudes,
    fft_amplitudes,
    fourier_distribution,
    probabilities_from_amplitudes,
)
from reproduce_math_example import simulate

HAS_NUMPY = importlib.util.find_spec('numpy') is not None


class FourierAssertionsMixin:
    """Share amplitude comparisons without rerunning inherited test methods."""

    def assert_complex_vectors_close(self, actual, expected, tolerance=1e-12):
        self.assertEqual(len(actual), len(expected))
        for y, (left, right) in enumerate(zip(actual, expected)):
            self.assertLessEqual(abs(left - right), tolerance, f'label {y}')


class FourierReferenceTests(FourierAssertionsMixin, unittest.TestCase):
    """These checks run with the Python standard library alone."""

    def test_constant_and_alternating_phases_have_expected_peaks(self):
        """Known spectra check normalization and output-label order."""
        for phases, peak in [([1] * 16, 0), ([1, -1] * 8, 8)]:
            expected = [0j] * 16
            expected[peak] = 1 + 0j
            self.assert_complex_vectors_close(dft_amplitudes(phases), expected)

    def test_asymmetric_real_phases_fix_the_fourier_sign(self):
        """Checking imaginary amplitudes detects sign errors hidden by probabilities."""
        self.assert_complex_vectors_close(
            dft_amplitudes([1, -1, 1, 1]),
            [0.5, 0.5j, 0.5, -0.5j],
        )

    def test_complex_tone_lands_at_positive_frequency(self):
        """A positive complex tone must peak at y=1 for the negative transform."""
        self.assert_complex_vectors_close(
            dft_amplitudes([1, 1j, -1, -1j]), [0, 1, 0, 0],
        )
        self.assertEqual(dft_amplitudes([1j]), [1j])

    def test_distribution_exposes_mass_and_nonnegative_stage_timings(self):
        distribution = fourier_distribution([1, -1, 1, 1])
        self.assertEqual(distribution.backend, 'dft')
        self.assertEqual(distribution.probabilities, [
            abs(value)**2 for value in distribution.amplitudes
        ])
        self.assertAlmostEqual(distribution.total_probability, 1.0, places=12)
        self.assertLessEqual(distribution.normalization_error, 1e-12)
        self.assertGreaterEqual(distribution.transform_seconds, 0)
        self.assertGreaterEqual(distribution.probability_seconds, 0)

    def test_probability_conversion_does_not_renormalize(self):
        # Missing mass must remain visible, rather than silently becoming 1.
        self.assertEqual(probabilities_from_amplitudes([0.5, 0.5j]), [0.25, 0.25])

    def test_invalid_phase_tables_are_rejected_by_both_backends(self):
        for phases in [
            [], [1, 1, 1], [1, 0], [1, 2], [1, float('nan')],
            [1, float('inf')], [[1], [1]],
        ]:
            for backend in ['dft', 'fft']:
                with self.subTest(phases=phases, backend=backend):
                    with self.assertRaises(ValueError):
                        fourier_distribution(phases, backend=backend)
        with self.assertRaises(ValueError):
            fourier_distribution([1, 1], backend='unknown')

    def test_invalid_amplitudes_are_rejected(self):
        for amplitudes in [[], [0, 0, 0], [0, complex(float('inf'), 0)]]:
            with self.assertRaises(ValueError):
                probabilities_from_amplitudes(amplitudes)

    def test_missing_numpy_keeps_dft_available_and_fft_explicit(self):
        """An unavailable FFT dependency must not cause a silent DFT fallback."""
        with mock.patch.dict(sys.modules, {'numpy': None}):
            self.assertEqual(dft_amplitudes([1]), [1 + 0j])
            with self.assertRaisesRegex(ModuleNotFoundError, 'requirements-fft.txt'):
                fourier_distribution([1, -1], backend='fft')

    def test_comparison_cli_reports_dft_without_writing_results(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/compare_fourier_backends.py'
        with tempfile.TemporaryDirectory() as directory:
            completed = subprocess.run(
                [sys.executable, str(script), '--backend', 'dft', '--bound', '5'],
                cwd=directory, check=True, capture_output=True, text=True,
            )
            self.assertEqual(list(Path(directory).iterdir()), [])
        report = json.loads(completed.stdout)
        self.assertEqual(report['M'], 32)
        self.assertEqual(report['fourier_sign'], -1)
        self.assertEqual(report['amplitude_normalization'], '1/M')
        self.assertEqual(set(report['backends']), {'dft'})
        self.assertTrue(report['checks_passed'])


@unittest.skipUnless(HAS_NUMPY, 'FFT checks require requirements-fft.txt')
class FourierFFTTests(FourierAssertionsMixin, unittest.TestCase):
    """Validate the actual optional backend, not a mocked transform."""

    def test_fft_agrees_with_analytic_spectra(self):
        for phases, expected in [
            ([1j], [1j]),
            ([1] * 4, [1, 0, 0, 0]),
            ([1, -1] * 2, [0, 0, 1, 0]),
            ([1, -1, 1, 1], [0.5, 0.5j, 0.5, -0.5j]),
            ([1, 1j, -1, -1j], [0, 1, 0, 0]),
        ]:
            self.assert_complex_vectors_close(fft_amplitudes(phases), expected)

    def test_fft_matches_dft_for_seeded_unit_phases(self):
        rng = random.Random(191)
        for M in [2, 4, 8, 16, 32, 64, 128]:
            phases = [cmath.exp(2j * math.pi * rng.random()) for _ in range(M)]
            dft = fourier_distribution(phases, backend='dft')
            fft = fourier_distribution(phases, backend='fft')
            self.assert_complex_vectors_close(fft.amplitudes, dft.amplitudes)
            self.assert_complex_vectors_close(fft.probabilities, dft.probabilities)
            self.assertLessEqual(fft.normalization_error, 1e-12)

    def test_fft_matches_jacobi_instances_and_both_zero_extensions(self):
        for N, bound in [(45, 5), (45, 8), (63, 7), (175, 7)]:
            for zero_phase in [-1, 1]:
                phases, _ = generate_phase_table(N, bound, zero_phase)
                self.assert_complex_vectors_close(
                    fft_amplitudes(phases), dft_amplitudes(phases),
                )

    def test_global_phase_changes_amplitudes_but_not_probabilities(self):
        phases = [1, -1, 1, 1, -1, -1, 1, -1]
        rotation = cmath.exp(0.37j)
        original = fourier_distribution(phases, backend='fft')
        rotated = fourier_distribution(
            [rotation * value for value in phases], backend='fft',
        )
        self.assert_complex_vectors_close(
            rotated.amplitudes, [rotation * value for value in original.amplitudes],
        )
        self.assert_complex_vectors_close(rotated.probabilities, original.probabilities)

    def test_full_reproduction_accepts_fft_without_changing_candidates(self):
        for zero_phase in [-1, 1]:
            dft = simulate(45, 8, 5, zero_phase, backend='dft')
            fft = simulate(45, 8, 5, zero_phase, backend='fft')
            self.assertEqual(fft['phases'], dft['phases'])
            self.assertEqual(set(fft), set(dft))
            for left, right in zip(fft['outcomes'], dft['outcomes']):
                for key in left:
                    if isinstance(left[key], float):
                        self.assertAlmostEqual(left[key], right[key], places=12)
                    else:
                        self.assertEqual(left[key], right[key])
            for metric in ['total_probability', 'recovery_probability', 'factor_probability']:
                self.assertAlmostEqual(fft[metric], dft[metric], places=12)

    def test_larger_fft_distribution_is_complete_and_normalized(self):
        phases, _ = generate_phase_table(45, 64)
        distribution = fourier_distribution(phases, backend='fft')
        self.assertEqual(len(distribution.amplitudes), 8192)
        self.assertEqual(len(distribution.probabilities), 8192)
        self.assertLessEqual(distribution.normalization_error, 1e-12)
        self.assertTrue(all(value >= 0 for value in distribution.probabilities))

    def test_comparison_cli_checks_both_backends(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/compare_fourier_backends.py'
        completed = subprocess.run(
            [sys.executable, str(script), '--bound', '5'],
            check=True, capture_output=True, text=True,
        )
        report = json.loads(completed.stdout)
        self.assertEqual(set(report['backends']), {'dft', 'fft'})
        self.assertTrue(report['fft_import_warmed_up'])
        self.assertTrue(report['numpy_version'])
        self.assertTrue(report['checks_passed'])
        self.assertLessEqual(
            report['comparison']['max_amplitude_difference'], report['absolute_tolerance'],
        )


if __name__ == '__main__':
    unittest.main()
