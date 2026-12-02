"""Independent small-domain checks of the handout's mathematical mechanisms."""
import csv
import json
import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from jacobi_factoring.conventions import (
    input_to_label, label_to_input, register_size,
)
from jacobi_factoring.evaluation import evaluate_outcomes, summarize_outcomes
from jacobi_factoring.number_theory import jacobi
from jacobi_factoring.oracle import generate_phase_table
from jacobi_factoring.postprocess import is_nontrivial_factor, reconstruct
from jacobi_factoring.streaming import stream_trace
from reproduce_math_example import simulate


def factored_jacobi(a, n):
    """Independent reference: trial factorization and Euler's criterion."""
    result = 1
    p = 3
    while n > 1:
        if p*p > n:
            p = n
        while n % p == 0:
            residue = pow(a % p, (p-1)//2, p)
            result *= -1 if residue == p-1 else residue
            n //= p
        p += 2
    return result


class MathematicsTests(unittest.TestCase):
    def test_cli_keeps_latex_export_optional(self):
        import shutil
        import subprocess
        import tempfile
        source=Path(__file__).resolve().parents[1]/'src/reproduce_math_example.py'
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'src').mkdir()
            script=root/'src/reproduce_math_example.py'
            shutil.copy2(source,script)
            # The entry now imports the reusable mathematical package. Copy it
            # with the script so this also checks execution outside the repo.
            shutil.copytree(
                source.parent / 'jacobi_factoring',
                root / 'src/jacobi_factoring',
                ignore=shutil.ignore_patterns('__pycache__'),
            )
            subprocess.run([sys.executable,str(script)],check=True,capture_output=True)
            self.assertTrue((root/'results/math-example/summary.json').is_file())
            self.assertFalse((root/'docs').exists())
            exported=root/'exported-tables'
            subprocess.run([sys.executable,str(script),'--latex-output',str(exported)],
                           check=True,capture_output=True)
            self.assertEqual({p.name for p in exported.iterdir()},
                             {'metrics.tex','phases-b5.tex','outcomes-b5.tex'})
            summary=json.loads((root/'results/math-example/summary.json').read_text())
            self.assertAlmostEqual(summary[0]['recovery_probability'],0.5004401378489877)

    def test_register_size_and_positive_input_encoding(self):
        """Sizing is exact, and encoding never replaces the endpoint with x=0."""
        for bound in [1, 2, 3, 4, 5, 8, 15, 16, 2**60]:
            ell, M = register_size(bound)
            self.assertEqual(M, 2**ell)
            self.assertGreater(M, bound**2)
            self.assertLessEqual(M // 2, bound**2)

        for M in [2, 4, 8, 32]:
            self.assertEqual(input_to_label(M, M), 0)
            self.assertEqual(label_to_input(0, M), M)
            for x in range(1, M + 1):
                self.assertEqual(label_to_input(input_to_label(x, M), M), x)

        for bound in [0, -1]:
            with self.assertRaises(ValueError):
                register_size(bound)
        for function, value, M in [
            (input_to_label, 0, 32), (input_to_label, 33, 32),
            (label_to_input, -1, 32), (label_to_input, 32, 32),
            (input_to_label, 1, 3), (label_to_input, 0, 0),
        ]:
            with self.assertRaises(ValueError):
                function(value, M)

    def test_phase_table_preserves_all_inputs_with_unit_phases(self):
        """Both zero extensions retain each input and agree with independent Jacobi."""
        for N, bound in [(45, 5), (63, 7), (175, 7)]:
            ell, M = register_size(bound)
            for zero_phase in [-1, 1]:
                phases, rows = generate_phase_table(N, bound, zero_phase)
                self.assertEqual(len(rows), M)
                self.assertEqual(rows[-1]['x'], M)
                self.assertEqual(rows[-1]['label'], 0)
                self.assertEqual(rows[-1]['bits'], '0' * ell)
                for row in rows:
                    value = factored_jacobi(row['x'], N)
                    self.assertEqual(row['jacobi'], value)
                    self.assertEqual(row['phase'], value if value else zero_phase)
                    self.assertEqual(phases[row['label']], row['phase'])
                    self.assertIn(row['phase'], [-1, 1])

        for N, bound, zero_phase in [(0, 5, 1), (4, 5, 1), (45, 0, 1), (45, 5, 0)]:
            with self.assertRaises(ValueError):
                generate_phase_table(N, bound, zero_phase)

    def test_candidate_checks_and_evaluation_are_separate(self):
        """Q scores a fixed candidate; it cannot change the reconstruction."""
        # These probabilities deliberately sum to 0.6. Evaluation must not hide
        # missing mass by renormalizing, and must distinguish both success flags.
        rows = [
            {'denominator': 1, 'probability': 0.1},
            {'denominator': 3, 'probability': 0.2},
            {'denominator': 5, 'probability': 0.3},
        ]
        evaluated = evaluate_outcomes(rows, N=45, Q=5)
        metrics = summarize_outcomes(evaluated)
        self.assertAlmostEqual(metrics['total_probability'], 0.6)
        self.assertAlmostEqual(metrics['recovery_probability'], 0.3)
        self.assertAlmostEqual(metrics['factor_probability'], 0.5)
        self.assertNotIn('recover_Q', rows[0])
        for candidate in [0, 1, 7, 45, 90]:
            self.assertFalse(is_nontrivial_factor(candidate, 45))
        for candidate in [3, 5, 9, 15]:
            self.assertTrue(is_nontrivial_factor(candidate, 45))

        original = simulate(45, 5, Q=5)
        other_truth = simulate(45, 5, Q=3)
        self.assertEqual(original['phases'], other_truth['phases'])
        for left, right in zip(original['outcomes'], other_truth['outcomes']):
            # Only the exact-Q success flag may change when evaluation Q changes.
            self.assertEqual(
                {key: value for key, value in left.items() if key != 'recover_Q'},
                {key: value for key, value in right.items() if key != 'recover_Q'},
            )
        self.assertNotEqual(
            original['recovery_probability'], other_truth['recovery_probability'],
        )

    def test_reproduction_matches_saved_reference_data(self):
        """Check every saved phase, complex amplitude, candidate, and trace."""
        results = Path(__file__).resolve().parents[1] / 'results/math-example'
        summaries = json.loads((results / 'summary.json').read_text())
        for summary in summaries[:2]:
            bound = summary['B_max']
            actual = simulate(summary['N'], bound, summary['Q_for_evaluation'])
            for key, expected in summary.items():
                if isinstance(expected, float):
                    self.assertAlmostEqual(actual[key], expected, places=12)
                else:
                    self.assertEqual(actual[key], expected)
            for filename, rows in [
                (f'phases-b{bound}.csv', actual['phases']),
                (f'outcomes-b{bound}.csv', actual['outcomes']),
            ]:
                with (results / filename).open(newline='') as file:
                    reader = csv.DictReader(file)
                    self.assertEqual(reader.fieldnames, list(rows[0]))
                    saved = list(reader)
                self.assertEqual(len(saved), len(rows))
                for expected, row in zip(saved, rows):
                    for key, value in row.items():
                        if isinstance(value, float):
                            self.assertAlmostEqual(value, float(expected[key]), places=12)
                        else:
                            self.assertEqual(str(value), expected[key])
        for summary in summaries[2:]:
            rows, s = stream_trace(*summary['parameters'])
            self.assertEqual(rows, summary['trace'])
            self.assertEqual(s, summary['s'])

    def test_streaming_single_block_and_invalid_widths(self):
        """One block requires no update; invalid widths fail before arithmetic."""
        self.assertEqual(stream_trace(5, 3, 3, 3), ([], 5))
        for parameters in [
            (45, 7, 0, 6), (45, 7, -1, 6), (45, 7, 3, 5),
            (45, 7, 3, 3), (45, 8, 3, 6), (45, 2, 3, 6),
        ]:
            with self.assertRaises(ValueError):
                stream_trace(*parameters)

    def test_jacobi_against_factorization(self):
        for n in range(1, 160, 2):
            for a in range(-12, 100):
                self.assertEqual(jacobi(a, n), factored_jacobi(a, n), (a,n))

    def test_reconstruction_against_exhaustive_search(self):
        for bound in range(1, 13):
            for y in range(129):
                target = Fraction(y,128)
                candidates = {Fraction(a,b) for b in range(1,bound+1)
                              for a in range(b+1)}
                expected = min(candidates, key=lambda v:
                               (abs(v-target),v.denominator,v))
                self.assertEqual(reconstruct(y,128,bound), expected)

        for y, M, bound in [(0, 0, 5), (1, -2, 5), (1, 32, 0)]:
            with self.assertRaises(ValueError):
                reconstruct(y, M, bound)

    def test_streaming_identity_and_reciprocity_signs(self):
        for N in range(3, 130, 2):
            for x in range(1, 65):
                u,t = x,0
                while u % 2 == 0:
                    u //= 2
                    t += 1
                m = u.bit_length()
                width = max(m, ((N.bit_length()+m-1)//m)*m)
                _,s = stream_trace(N,u,m,width)
                exponent = (t*((N*N-1)//8) + ((u-1)*(N-1)//4)
                            + (width-m)*((u*u-1)//8))
                reduced = (-1)**exponent * jacobi(s,u)
                self.assertEqual(reduced,jacobi(x,N),(N,x,s))

    def test_gauss_sum_magnitudes(self):
        import cmath
        for q in [3,5,7,11,13]:
            for k in range(q):
                value = sum(jacobi(r,q)*cmath.exp(-2j*math.pi*r*k/q)
                            for r in range(q))
                self.assertAlmostEqual(abs(value),math.sqrt(q) if k else 0,
                                       places=11)

    def test_finite_fourier_lower_bound_and_recovery(self):
        import cmath
        for q in [3,5,7,11,13,17,19]:
            M=2**((q*q).bit_length())
            h,r=divmod(M,q)
            Z=M-h
            L=max(0,2*h*math.sqrt(q)/math.pi
                  -math.pi*h*q*(q-1)/(2*M)-r)
            ideal_good=0
            for k in range(1,q):
                y=round(k*M/q)
                S=sum(jacobi(x,q)*cmath.exp(-2j*math.pi*x*y/M)
                      for x in range(1,M+1))
                self.assertGreaterEqual(abs(S)+1e-10,L)
                ideal_good+=abs(S)**2/(M*Z)
                self.assertEqual(reconstruct(y,M,q).denominator,q)
            self.assertGreaterEqual(ideal_good+1e-10,(q-1)*L*L/(M*Z))

    def test_example_and_alternative_phase(self):
        for bound in [5,8]:
            data=simulate(45,bound,5)
            self.assertAlmostEqual(data['total_probability'],1,places=12)
        data=simulate(45,5,5)
        negatives=[r['x'] for r in data['phases'] if r['phase']==-1]
        self.assertEqual(negatives,[2,7,8,13,17,22,23,28,32])
        self.assertAlmostEqual(data['outcomes'][0]['probability'],49/256)
        self.assertAlmostEqual(data['recovery_probability'],0.5004401378489877)
        alternative=simulate(45,5,5,-1)
        self.assertNotAlmostEqual(alternative['recovery_probability'],
                                  data['recovery_probability'])


if __name__ == '__main__':
    unittest.main()
