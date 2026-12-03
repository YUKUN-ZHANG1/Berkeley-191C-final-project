# Simulation results, 2026-12-03

Statistics from running every simulation listed in the project README at commit
`cf95ea9` on `main`. The rows were written by the project's own scripts into
`.scratch/statistics` and copied here unchanged, except that the absolute config
paths in the `parameters` column were shortened to repository-relative paths
(for example `configs\examples\probability.toml`).

Environment: Windows x64, Python 3.13.17, cirq-core 1.7.0, qualtran 0.7.0,
numpy 2.1.3, sympy 1.14.0, matplotlib 3.11.2, psutil 7.2.2. The working tree
had an uncommitted Windows file-lock change in
`src/jacobi_factoring/experiments/statistics.py` and
`requirements-experiments.txt`, so every row records `git_dirty=true`.

| File | Rows | Produced by |
|---|---|---|
| `jacobi.csv` | 5 | `configs/examples/workflows.toml` batch and README single runs |
| `shor.csv` | 4 | same |
| `probability.csv` | 7 | `probability.toml`, `instances.toml` |
| `quantum.csv` | 6 | `quantum.toml`, `paper-streaming.toml` |
| `resources.csv` | 14 | `resources.toml`, `paper-resources.toml`, `scripts/analyze_paper_streaming.py --block-bits 3 --blocks 2 3 4 6` |

Every row has `status=complete`. Figures built from these rows are in
`figures/fig1_*.pdf` to `figures/fig6_*.pdf`.

Notes for readers:

- The circuit-simulated Jacobi probabilities in `quantum.csv` equal the classical
  reference in `probability.csv` for all four N=45 cases (B_max 5 and 8, zero
  phase +1 and -1).
- Jacobi N=45 (B_max=5) and Shor N=15 (base 2) appear twice: once as a single run
  and once in the batch. They are repeats, not independent results.
- The Shor N=45 run with a seeded random base picked base 35 and exited through a
  classical gcd (`quantum_executed=false`). Use the base-2 row for the quantum
  Shor result.
- The full Jacobi workflow for N=45 exits in classical preprocessing, as the
  README expects.
- A blank `t_count` means unknown (arbitrary-rotation T synthesis is not
  implemented), not zero.
- Simulator time and memory are classical simulation costs, not quantum runtime.
