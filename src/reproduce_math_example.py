"""Reproduce the mathematical handout's data using Python's standard library.

Run from any directory: python3 /path/to/src/reproduce_math_example.py
The known Q is used for evaluation, not phase generation or reconstruction.
CSV/JSON results are written by default. Use --latex-output to export tables
to a separate local or Overleaf source project.

The mathematical operations live in jacobi_factoring's group A modules; group B's
simulation.fourier supplies direct DFT and optional FFT. This entry retains
example orchestration and file exports. The CLI uses DFT for stable reference
files. Python callers can select FFT with simulate(..., backend='fft').
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from jacobi_factoring.conventions import register_size
from jacobi_factoring.evaluation import evaluate_outcomes, summarize_outcomes
from jacobi_factoring.oracle import generate_phase_table
from jacobi_factoring.postprocess import reconstruct
from jacobi_factoring.simulation.fourier import fourier_distribution
from jacobi_factoring.streaming import stream_trace

# Keep the old import path available to existing readers and scripts.
from jacobi_factoring.number_theory import jacobi

ROOT = Path(__file__).resolve().parents[1]


def simulate(
    N: int, bound: int, Q: int, zero_phase: int = 1, *, backend: str = 'dft',
) -> dict:
    """Compute a complete small-instance distribution and its success metrics.

    N and bound determine the experiment; Q is used only to score its results.
    The default DFT costs O(M**2); backend='fft' uses optional NumPy instead.
    Returned dictionary and row fields preserve the original CSV/JSON schema.
    For backend metadata and transform-stage timings, call fourier_distribution
    directly; this reproduction wrapper keeps timing noise out of saved results.
    """
    # 1. Set the register convention and generate phases without known factors.
    ell, M = register_size(bound)
    phases, phase_rows = generate_phase_table(N, bound, zero_phase)

    # 2. B computes the distribution; A reconstructs each measured denominator.
    distribution = fourier_distribution(phases, backend=backend)
    outcomes = []
    for y, amplitude in enumerate(distribution.amplitudes):
        fraction = reconstruct(y, M, bound)
        outcomes.append(dict(
            y=y, amplitude_real=amplitude.real, amplitude_imag=amplitude.imag,
            probability=distribution.probabilities[y],
            numerator=fraction.numerator, denominator=fraction.denominator,
        ))

    # 3. Introduce ground truth only after every candidate has been selected.
    outcomes = evaluate_outcomes(outcomes, N, Q)
    metrics = summarize_outcomes(outcomes)
    assert abs(metrics['total_probability'] - 1) < 1e-12
    return dict(
        N=N, B_max=bound, Q_for_evaluation=Q, zero_phase=zero_phase,
        ell=ell, M=M, phases=phase_rows, outcomes=outcomes,
        **metrics,
        noncoprime_count=sum(row['gcd'] > 1 for row in phase_rows),
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    """Export nonempty reference rows in their existing field order."""
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def latex_sign(value: int) -> str:
    """Show a positive sign explicitly in the optional document tables."""
    return '+1' if value == 1 else str(value)


def write_latex(data: dict, out: Path) -> None:
    """Export phase and outcome tables to a separate document source project."""
    bound = data['B_max']
    with (out / f'phases-b{bound}.tex').open('w') as file:
        for row in data['phases']:
            file.write(f"{row['x']} & {row['bits']} & {row['gcd']} & "
                       f"${latex_sign(row['jacobi'])}$ & "
                       f"${latex_sign(row['phase'])}$ \\\\\n")
    with (out / f'outcomes-b{bound}.tex').open('w') as file:
        for row in data['outcomes']:
            frac = f"{row['numerator']}/{row['denominator']}"
            file.write(f"{row['y']} & {row['amplitude_real']:.6f} & "
                       f"{row['amplitude_imag']:.6f} & "
                       f"{row['probability']:.8f} & ${frac}$ & "
                       f"{row['denominator']} \\\\\n")


def main() -> None:
    """Reproduce the two fixed Fourier examples and three streaming traces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--latex-output', type=Path, default=None,
        help='Optional destination for LaTeX tables outside the shared PDF directory',
    )
    args = parser.parse_args()
    output = ROOT / 'results/math-example'
    generated = args.latex_output.expanduser().resolve() if args.latex_output else None
    output.mkdir(parents=True, exist_ok=True)
    if generated is not None:
        generated.mkdir(parents=True, exist_ok=True)

    # Preserve the two published Fourier examples and their compact summaries.
    summaries = []
    for bound in [5, 8]:
        data = simulate(45, bound, 5)
        write_csv(output / f'phases-b{bound}.csv', data['phases'])
        write_csv(output / f'outcomes-b{bound}.csv', data['outcomes'])
        if bound == 5 and generated is not None:
            write_latex(data, generated)
        summaries.append({
            key: value for key, value in data.items()
            if key not in ['phases', 'outcomes']
        })

    # Streaming traces are independent classical checks, not oracle circuits.
    for name, parameters in [
        ('u7', (45, 7, 3, 6)),
        ('u3', (45, 3, 2, 6)),
        ('u11', (45, 11, 4, 8)),
    ]:
        rows, s = stream_trace(*parameters)
        write_csv(output / f'stream-{name}.csv', rows)
        summaries.append(dict(
            stream_example=name, parameters=parameters, trace=rows, s=s,
        ))
    (output / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')

    # Optional LaTeX macros belong in the separate document source workspace.
    macros = []
    for summary in summaries[:2]:
        tag = 'Five' if summary['B_max'] == 5 else 'Eight'
        macros.append(f"\\newcommand{{\\pRecover{tag}}}"
                      f"{{{summary['recovery_probability']:.10f}}}")
        macros.append(f"\\newcommand{{\\pFactor{tag}}}"
                      f"{{{summary['factor_probability']:.10f}}}")
    if generated is not None:
        (generated / 'metrics.tex').write_text('\n'.join(macros) + '\n')
    print(json.dumps(summaries[:2], indent=2))


if __name__ == '__main__':
    main()
