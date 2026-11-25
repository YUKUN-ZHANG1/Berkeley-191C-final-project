"""Independent small-domain checks of the handout's mathematical mechanisms."""
import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from reproduce_math_example import jacobi, reconstruct, simulate, stream_trace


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
        import json
        import shutil
        import subprocess
        import tempfile
        source=Path(__file__).resolve().parents[1]/'src/reproduce_math_example.py'
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'src').mkdir()
            script=root/'src/reproduce_math_example.py'
            shutil.copy2(source,script)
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
