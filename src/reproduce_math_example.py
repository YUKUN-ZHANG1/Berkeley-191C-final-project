"""Reproduce the mathematical handout's data using Python's standard library."""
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

from jacobi_factoring.number_theory import jacobi

ROOT = Path(__file__).resolve().parents[1]


# Compute a complete small-instance distribution and its success metrics [A01]
def simulate(
    N: int, bound: int, Q: int, zero_phase: int = 1, *, backend: str = 'dft',
) -> dict:
    ell, M = register_size(bound)
    phases, phase_rows = generate_phase_table(N, bound, zero_phase)

    distribution = fourier_distribution(phases, backend=backend)
    outcomes = []
    for y, amplitude in enumerate(distribution.amplitudes):
        fraction = reconstruct(y, M, bound)
        outcomes.append(dict(
            y=y, amplitude_real=amplitude.real, amplitude_imag=amplitude.imag,
            probability=distribution.probabilities[y],
            numerator=fraction.numerator, denominator=fraction.denominator,
        ))

    outcomes = evaluate_outcomes(outcomes, N, Q)
    metrics = summarize_outcomes(outcomes)
    assert abs(metrics['total_probability'] - 1) < 1e-12
    return dict(
        N=N, B_max=bound, Q_for_evaluation=Q, zero_phase=zero_phase,
        ell=ell, M=M, phases=phase_rows, outcomes=outcomes,
        **metrics,
        noncoprime_count=sum(row['gcd'] > 1 for row in phase_rows),
    )


# Export nonempty reference rows in their existing field order [A01]
def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# Show a positive sign explicitly in the optional document tables [A01]
def latex_sign(value: int) -> str:
    return '+1' if value == 1 else str(value)


# Export phase and outcome tables to a separate document source project [A01]
def write_latex(data: dict, out: Path) -> None:
    bound = data['B_max']
    with (out/ f'phases-b{bound}.tex').open('w') as file:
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


# Reproduce the two fixed Fourier examples and three streaming traces [A01]
def main() -> None:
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
