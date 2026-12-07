# Expanded Jacobi simulations on 7 December 2026

The completed export contains 1,272 gate-level Jacobi cases and 363 separately
executed FFT references. The gate cases cover 318 integers `N = P^2 Q`, with
`N` from 20 to 183 bits. All 1,272 gate cases also enabled independent FFT
amplitude validation inside the quantum runner.

The campaign planned 1,272 cases of each kind and four full-core resource jobs.
At the time limit, 909 additional FFT-only cases and all four resource jobs
remained unrun. The export excludes 21 recorded `not_run_budget` rows, earlier
calibration cases and smoke tests. No new quantum gate, qubit or depth resource
results are included.

## Files and parameters

| File | Contents |
| --- | --- |
| `quantum.csv` | 1,272 completed paper-style arithmetic gate simulations |
| `probability.csv` | 363 completed standalone FFT reference calculations |
| `audit.json` | Source fingerprints, software, run segments, completion and pending counts |
| `validation.json` | Export consistency checks and SHA-256 hashes of the copied CSVs and audit record |
| `analysis_summary.json` | Derived coverage, recovery ranges, paired comparisons and interpretation limits |
| `recovery_by_setting.csv` | Eight summaries grouped by `Q`, search bound and zero-symbol phase |
| `bound_effects.csv` | 636 comparisons of the two bounds at matching `N` and phase |

For each of the 318 integers, the quantum grid includes `B_max = 35, 61` and
`zero_phase = -1, +1`. The square-free prime is `Q = 17` or `31` and is used
only for evaluation. The data register has `ell = 11` or `12` qubits and
`M = 2^ell = 2048` or `4096` labels. Arithmetic uses paper-style streaming with
`block_bits = ell`; the recorded block counts range from 2 to 17. Classical
preprocessing is bypassed to exercise the quantum core.

These are noiseless, full-distribution calculations with zero sampled shots.
Input label zero represents positive input `M`; the Fourier exponent is negative.
The arithmetic oracle uses `basis_batch`, followed by an exact inverse QFT,
with `complex128/float64` numerical precision. The independent reference uses FFT.
The gate circuit retains the project's elementary arithmetic rather than the
paper's asymptotically fast subroutines.

## Reading and joining the data

The unique case key within each CSV is `(N, B_max, zero_phase)`. Every standalone
FFT key has a matching gate case. Subtracting the FFT keys from the quantum keys
gives the 909 pending standalone references.

- `p_Q` is the full-distribution probability of recovering exactly `Q`.
- `p_factor` is the probability of recovering any nontrivial factor of `N`.
- `max_amplitude_error` compares the gate simulation with its internal FFT
  reference; `ancilla_leakage_probability` measures probability outside clean
  workspace. These fields are empty for standalone FFT rows.
- `streamed_blocks` counts the padded input blocks, including the final block;
  the streaming loop has one fewer round. This field is empty for FFT-only rows.
- `segment`, `run_id`, `case_id`, `seed` and `timestamp_utc` identify execution.
  Wall/compute times and peak RSS describe the classical simulator, not a QPU.

Read `P`, `Q` and `N` as exact integers; floating-point conversion loses precision
for the larger inputs. These files use a compact export schema, rather than the
full runner statistics schema. Do not append them to the older statistics CSVs.
The metric names `p_Q` and `p_factor` correspond to `recovery_probability` and
`factor_probability` in that schema.

## Validation

Migration checks verified the row counts, unique case keys, prime factors,
`N = P^2 Q`, the four-setting grid, register and block sizes, finite metrics,
probability ranges, normalization and the overlap with standalone FFT results.
The CSVs and `audit.json` are copied byte for byte; hashes are in `validation.json`.

The maximum recorded gate/reference complex-amplitude error is
`2.830524433501838e-16`, with zero ancilla leakage in every gate case. The maximum
normalization error is `1.7763568394002505e-15`. Across the 363 matching standalone
FFT cases, the maximum difference in either recovery probability is
`1.5543122344752192e-15`. Migration validates these records without rerunning the
simulations.

## Analysis and poster figures

From the project root, using the project's Python environment:

```bash
python scripts/plot_expanded_results.py --output-dir figures
```

The script verifies the source CSV hash, preserves large integers exactly and
reads the completed gate cases without running new simulations. It writes the
three derived analysis files above and standalone vector PDFs with PNG previews.

| Figure | Main observation | Suggested poster use |
| --- | --- | --- |
| `figures/fig7_expanded_recovery.pdf` | Recovery across input widths for both `Q` values and all four settings | Primary results figure |
| `figures/fig8_bound_effect.pdf` | Every paired change from bound 35 to 61 is negative | Optional second results figure, or summarize in one sentence |
| `figures/fig9_expanded_validation.pdf` | Numerical agreement across streamed block counts, with input coverage | Methods or supplementary figure; a numeric callout may use less poster space |

Recovery ranges from 90.066% to 95.504%. In these cases `p_Q` and `p_factor`
are identical, so plotting both would duplicate the result. There are 229
distinct inputs with `Q = 17` (23--183 bits) and 89 with `Q = 31` (20--39 bits).
The input widths are sampled groups, not a continuous or balanced sweep.

All 636 comparisons at matching `N` and phase show a decrease of 0.143--2.275
percentage points when the bound changes from 35 to 61. This change also expands
the data register from 11 to 12 qubits and `M` from 2048 to 4096; it does not
isolate reconstruction-bound effects at fixed register size. These are
deterministic full-distribution values, so the figures have no sampling intervals.
The box plot shows observed quartiles and minimum-to-maximum ranges, not
confidence intervals. A positive zero-symbol phase is not universally better.

In 1,016 of the 1,272 cases, `P > M`. For `1 <= x <= M < P`, the squared
quadratic character modulo `P` is one. The extended phase table therefore
depends on `Q`, `M` and the zero-symbol phase, but not on `P`. At fixed settings
the resulting recovery probabilities are constant in this regime, as the data
confirm. Longer inputs check the streaming arithmetic on more modulus blocks;
the plateau does not demonstrate the paper's near-linear gate complexity or
general-purpose 183-bit factoring performance.

The noncoprime input fraction is 3.22--6.05% in this batch. The older poster's
31--46% figure applies only to its small examples and needs that qualification
if both batches are presented. The maximum amplitude error remains
`2.83e-16`, with zero recorded ancilla leakage. These values can replace a
large validation plot when poster space is limited.

No new Shor probabilities or quantum resource counts are present. Classical
worker time and RSS must not be plotted as circuit gate counts, depth or qubits.
The new recovery percentages should not be compared directly with the old
`N = 45` Shor probability because the inputs and parameters differ.

Suggested caption for the primary figure:

> Full-distribution Jacobi recovery for 1,272 gate-level cases on 318 integers
> N = P^2 Q. Recovery probabilities range from 90.1% to 95.5%; exact recovery
> of Q and recovery of any nontrivial factor coincide in this batch. Only
> Q = 17 extends to 183-bit inputs. Coincident points overlap; for P > M,
> fixed settings yield a phase table independent of P.

## Execution and provenance

The project revision was `1e5ac85fe93d0afb6b8e533af6f621bce134262a`.
The Windows environment used Python 3.13.18, NumPy 2.1.3, Cirq 1.7.0,
Qualtran 0.7.0, psutil 7.2.2, Matplotlib 3.11.2 and SymPy 1.14.0.
The machine ran Windows 11 Pro on a Ryzen 5 5600X, with about 15.9 GiB RAM.
Cases ran sequentially with one worker, a 2 GiB RSS threshold and a 60-second
per-case limit. The largest recorded worker RSS was 962,174,976 bytes.

The initial segment saved 100 cases before a Windows file-handling failure.
The resumed segment added 1,535 completed records and stopped at
`2026-12-07T17:59:59.511911+00:00`, immediately before the 18:00 UTC cutoff.
The campaign state is `budget_exhausted`, not complete for all planned jobs.

The run record reports local resume fixes for file scanning, worker exit and
cleanup, with numerical logic retained at the pinned revision. The two source
fingerprints and runtime-patch SHA-256 are preserved in `audit.json`; the
uncommitted patch itself was not included in the export. Exact execution
reproduction therefore also requires that patch and the original orchestration.
Paths under `runs/` in the audit record identify PC-local raw artifacts and are
not files supplied by this dataset.
