"""Reproduce the mathematical handout's data using Python's standard library.

Run from any directory: python3 /path/to/src/reproduce_math_example.py
The known Q is used for evaluation, not phase generation or reconstruction.
CSV/JSON results are written by default. Use --latex-output to export tables
to a separate local or Overleaf source project.
"""
from __future__ import annotations

import cmath
import argparse
import csv
import json
import math
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def jacobi(a: int, n: int) -> int:
    """Binary Jacobi algorithm; n is positive and odd, including n = 1."""
    if n <= 0 or n % 2 == 0:
        raise ValueError("The denominator must be positive and odd")
    a %= n
    sign = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                sign = -sign
        a, n = n, a
        if a % 4 == n % 4 == 3:
            sign = -sign
        a %= n
    return sign if n == 1 else 0


def reconstruct(y: int, M: int, bound: int) -> Fraction:
    """Nearest reduced rational; ties prefer smaller denominator, then value."""
    return Fraction(y, M).limit_denominator(bound)


def stream_trace(N: int, u: int, m: int, width: int) -> tuple[list[dict], int]:
    """Classical evaluation of Algorithm 4.2's integer recurrences."""
    if not (N > 0 and u > 0 and u % 2 and u < 2**m
            and width >= m and width % m == 0 and N < 2**width):
        raise ValueError("Invalid streaming parameters")
    base = 2**m
    inverse = pow(u, -1, base)
    z = 0
    rows = []
    for j in range(width // m - 1):
        Nj = (N >> (j * m)) % base
        ctrl = inverse * (Nj - z) % base
        zp = z + ctrl * u
        next_z = zp // base
        Y = 2 ** (j*m) * z + N % 2 ** (j*m)
        assert Y % u == 0 and 0 <= Y < 2 ** (j*m) * u
        assert zp % base == Nj and zp // u == ctrl
        rows.append(dict(j=j, N_j=Nj, inverse=inverse, z=z,
                         ctrl=ctrl, z_prime=zp, z_next=next_z, Y=Y))
        z = next_z
    s = (N >> (width-m)) - z
    multiple = 2 ** (width-m) * z + N % 2 ** (width-m)
    assert multiple % u == 0 and N - multiple == 2 ** (width-m) * s
    assert abs(s) < base
    return rows, s


def simulate(N: int, bound: int, Q: int, zero_phase: int = 1) -> dict:
    # floor(log2(bound**2)) is computed exactly using integers.
    ell = (bound * bound).bit_length()
    M = 2**ell
    phase_rows = []
    phases = [0] * M
    for x in range(1, M+1):
        value = jacobi(x, N)
        phase = value if value else zero_phase
        r = x % M
        phases[r] = phase
        phase_rows.append(dict(x=x, label=r, bits=f"{r:0{ell}b}",
                               gcd=math.gcd(x, N), jacobi=value, phase=phase))
    outcomes = []
    for y in range(M):
        amplitude = sum(phases[r] * cmath.exp(-2j*math.pi*r*y/M)
                        for r in range(M)) / M
        fraction = reconstruct(y, M, bound)
        d = fraction.denominator
        outcomes.append(dict(y=y, amplitude_real=amplitude.real,
                             amplitude_imag=amplitude.imag,
                             probability=abs(amplitude)**2,
                             numerator=fraction.numerator, denominator=d,
                             recover_Q=d == Q,
                             nontrivial_factor=1 < d < N and N % d == 0))
    total = sum(row['probability'] for row in outcomes)
    assert abs(total-1) < 1e-12
    return dict(N=N, B_max=bound, Q_for_evaluation=Q, zero_phase=zero_phase,
                ell=ell, M=M, phases=phase_rows, outcomes=outcomes,
                total_probability=total,
                recovery_probability=sum(row['probability'] for row in outcomes
                                         if row['recover_Q']),
                factor_probability=sum(row['probability'] for row in outcomes
                                       if row['nontrivial_factor']),
                noncoprime_count=sum(row['gcd'] > 1 for row in phase_rows))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def latex_sign(value: int) -> str:
    return '+1' if value == 1 else str(value)


def write_latex(data: dict, out: Path) -> None:
    b = data['B_max']
    with (out/f'phases-b{b}.tex').open('w') as file:
        for row in data['phases']:
            file.write(f"{row['x']} & {row['bits']} & {row['gcd']} & "
                       f"${latex_sign(row['jacobi'])}$ & "
                       f"${latex_sign(row['phase'])}$ \\\\\n")
    with (out/f'outcomes-b{b}.tex').open('w') as file:
        for row in data['outcomes']:
            frac = f"{row['numerator']}/{row['denominator']}"
            file.write(f"{row['y']} & {row['amplitude_real']:.6f} & "
                       f"{row['amplitude_imag']:.6f} & "
                       f"{row['probability']:.8f} & ${frac}$ & "
                       f"{row['denominator']} \\\\\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--latex-output', type=Path, default=None,
                        help='Optional destination for LaTeX tables outside the shared PDF directory')
    args = parser.parse_args()
    output = ROOT/'results'/'math-example'
    generated = args.latex_output.expanduser().resolve() if args.latex_output else None
    output.mkdir(parents=True, exist_ok=True)
    if generated is not None:
        generated.mkdir(parents=True, exist_ok=True)
    summaries = []
    for bound in [5, 8]:
        data = simulate(45, bound, 5)
        write_csv(output/f'phases-b{bound}.csv', data['phases'])
        write_csv(output/f'outcomes-b{bound}.csv', data['outcomes'])
        if bound == 5 and generated is not None:
            write_latex(data, generated)
        summaries.append({key: value for key, value in data.items()
                          if key not in ['phases', 'outcomes']})
    for name, parameters in [('u7', (45, 7, 3, 6)),
                             ('u3', (45, 3, 2, 6)),
                             ('u11', (45, 11, 4, 8))]:
        rows, s = stream_trace(*parameters)
        write_csv(output/f'stream-{name}.csv', rows)
        summaries.append(dict(stream_example=name, parameters=parameters,
                              trace=rows, s=s))
    (output/'summary.json').write_text(json.dumps(summaries, indent=2)+'\n')
    macros = []
    for summary in summaries[:2]:
        tag = 'Five' if summary['B_max'] == 5 else 'Eight'
        macros.append(f"\\newcommand{{\\pRecover{tag}}}"
                      f"{{{summary['recovery_probability']:.10f}}}")
        macros.append(f"\\newcommand{{\\pFactor{tag}}}"
                      f"{{{summary['factor_probability']:.10f}}}")
    if generated is not None:
        (generated/'metrics.tex').write_text('\n'.join(macros)+'\n')
    print(json.dumps(summaries[:2], indent=2))


if __name__ == '__main__':
    main()
