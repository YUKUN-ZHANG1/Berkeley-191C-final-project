# Berkeley 191C Final Project

Small-instance simulations of the Jacobi factoring workflow and standard quantum
Shor, with independent mathematical references and explicit resource accounting.
The Jacobi input family is `N = P^2 Q`. All commands below run from the repository
root. Simulation results are statistics only; plotting is a separate action.

## 1. Start here

1. Prepare or reuse the project environment described below.
2. Inspect the batch configuration and preview its simulator size.
3. Run the batch or a single case.
4. Read the statistics and check which cases actually executed a quantum circuit.
5. Run plotting when needed, then archive the statistics and configuration.

With an existing `.venv`:

```bash
# Preview only: no circuit construction, simulation or statistics writes
.venv/bin/python scripts/simulate_factoring.py --batch configs/examples/workflows.toml --dry-run

# Run the example batch sequentially
.venv/bin/python scripts/simulate_factoring.py --batch configs/examples/workflows.toml

# Plot the completed quantum cases from the saved statistics
.venv/bin/python scripts/plot_statistics.py --types jacobi shor --quantum-only
```

The example batch contains Jacobi cases `N=45, B_max=5` and `N=63, B_max=7`,
and standard quantum Shor cases `N=15, base=2` and `N=45, base=2`. It explicitly
skips classical preprocessing to exercise the quantum cores. For a comparison
between algorithms, select rows with the same `N` and compatible conditions.

### Environment setup

The recorded environment uses Python 3.13.1 on macOS arm64. Reuse the existing
`.venv` when available. To create a new environment for all current capabilities:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-comparison.txt
```

Alternatively, reproduce the full recorded environment with
`requirements-quantum-lock.txt`. That snapshot is platform-specific; on another
platform, resolve the direct requirements in a fresh environment instead.
Using `.venv/bin/python` avoids changing the global Python installation.

| Dependency | Use |
|---|---|
| NumPy | FFT, arrays, state probabilities and seeded measurement sampling |
| Cirq | Quantum circuits, exact QFT and statevector simulation |
| Qualtran | Reversible component interfaces and real gate decompositions |
| Matplotlib | Manual plotting from saved statistics |
| psutil | Available-memory and worker process/RSS monitoring |
| SymPy | Standard Shor primality and perfect-power preprocessing |

The exact direct pins, purposes and full package inventory are recorded in the
requirements files, `dependency-plan-quantum.txt` and
`quantum-environment-inventory.json`. No QPU or cloud account is required.

## 2. Project structure

```text
src/
  reproduce_math_example.py       Original mathematical example and reference exports
  jacobi_factoring/
    conventions.py               Register sizes, positive-input labels and Fourier sign
    number_theory.py             Independent classical Jacobi-symbol evaluation
    oracle.py                    Classical reference phase table
    postprocess.py               Bounded-denominator reconstruction and factor checks
    evaluation.py                Success metrics and total probability
    streaming.py                 Classical blockwise arithmetic trace
    algorithms/
      _common.py                 Shared validation, scoring and sampling
      jacobi.py                  Full small-instance Jacobi workflow
      shor.py                    Standard quantum Shor functional workflow
    circuits/
      _gates.py                  X/CX/CCX/Z, builders, adapters and basis-branch simulation
      arithmetic.py              Reversible arithmetic, inverse, division and short Jacobi
      streaming.py               Retained baseline and baseline/paper mode dispatch
      paper_streaming.py         Reciprocal cleanup and reusable low-block window
      jacobi.py                  Arithmetic phase oracle and workspace cleanup
      fourier.py                 Shared exact negative-exponent QFT
    simulation/
      fourier.py                 Independent direct DFT and NumPy FFT distributions
      quantum_core.py            Cirq statevectors and arithmetic basis-branch simulation
    resources/
      counting.py               Concrete gate decompositions and logical qubit counts
      depth.py                  Dependency scheduling and line-routing assumptions
      models.py                 Whole-core resource composition and sweeps
      paper.py                  Measured components and conditional paper models
    experiments/
      config.py                 Legacy TOML sweeps and execution budgets
      workflows.py              Single/batch plans and sequential workflow execution
      runner.py                 Isolated workers and time/RSS/storage monitoring
      statistics.py             Locked fixed-type CSV append/read and provenance
      plotting.py               Figures from saved statistics
scripts/                         Command-line entry points and developer checks
configs/examples/                Runnable batch and sweep configurations
tests/                           Mathematical, circuit, resource and workflow checks
results/math-example/            Versioned small CSV/JSON reference dataset
results/simulations-2026-12-07/   Expanded Jacobi gate/FFT results and provenance
docs/                            Reviewed mathematical PDF exports
reports/                         Project PDFs and shared sources under latex/
figures/                         Shared-figure location; default plots are elsewhere
requirements-*.txt               Direct dependency groups and full environment lock
dependency-plan-quantum.txt       Dependency purposes and environment history
quantum-environment-inventory.json Package versions, classifications and import sites
README.md                        This guide
LICENSE                          Project license
.venv/                           Local Python environment, ignored by Git
.scratch/                        Local statistics, plots, caches and development records
```

Each Python package also contains `__init__.py`. Most provide a package description;
`circuits/__init__.py` configures project-owned plotting/JIT cache locations.
Short English comments above functions include flowchart IDs such as `[J03]`,
`[D04]` and `[R02]`. Editable diagrams and their sources are maintained in the
owner's separate `project-review` workspace, outside this repository.

## 3. Run a single simulation

### Jacobi

```bash
# Full workflow: this small example finishes in classical preprocessing
.venv/bin/python scripts/simulate_factoring.py jacobi --N 45 --bound 5

# Explicit quantum-core demonstration
.venv/bin/python scripts/simulate_factoring.py jacobi --N 45 --bound 5 --skip-preprocessing --shots 1024 --seed 191

# Also measure the implemented Jacobi circuit's gate/space/depth resources
.venv/bin/python scripts/simulate_factoring.py jacobi --N 45 --bound 5 --skip-preprocessing --resources
```

`--bound` is `B_max`, the declared upper bound on `Q`. It determines
`ell = (B_max^2).bit_length()` and `M = 2^ell`, so `M > B_max^2` strictly.
The main workflow selects the paper-style streaming schedule explicitly.

Preprocessing is enabled by default. For `N=45`, finding a small factor classically
is an expected full-workflow result, with `quantum_executed=false`. It is different
from the explicitly skipped-preprocessing quantum experiment. Zero Jacobi symbols
retain their amplitudes and receive the declared `--zero-phase`, default `+1`.

### Standard quantum Shor

```bash
# Fixed-base quantum order finding and factor extraction
.venv/bin/python scripts/simulate_factoring.py shor --N 45 --base 2 --skip-preprocessing --shots 1024 --seed 191

# Omit --base for a seeded random base
.venv/bin/python scripts/simulate_factoring.py shor --N 45 --seed 191
```

Shor simulates uniform preparation, coherent modular exponentiation, inverse QFT,
frequency reconstruction and factor extraction. It does not search for the period
classically. An unsuitable candidate is counted as a failure, without consulting
known factors or enumerating periods to repair it.

One case is one base choice. Its quantum success probability is conditional on
that base; it is not an average over all bases. Even when preprocessing is skipped,
a noncoprime base can yield a classical `gcd` exit. Inspect `quantum_executed` and
`exit_stage`. Neither algorithm automatically retries until it finds a factor.

### Common options and scale

| Option | Meaning | Default |
|---|---|---|
| `--shots` | Measurement samples from one simulated ideal distribution | `1024` |
| `--seed` | Sampling seed; also selects an omitted Shor base | `191` |
| `--skip-preprocessing` | Explicit quantum-core experiment | Off |
| `--memory-mib` | Worker aggregate RSS budget | `1024` |
| `--time-seconds` | Per-case wall-time budget | `120` |
| `--batch-seconds` | Whole-invocation time budget | Per-case budget times case count |
| `--statistics-dir` | Directory receiving fixed-type statistics CSVs | `.scratch/statistics` |
| `--dry-run` | Validate parameters and preview scale without executing | Off |
| `--max-qubits` | Dense statevector qubit guard | `20` |
| `--max-branches` | Jacobi arithmetic basis-branch guard | `4096` |
| `--block-bits` | Jacobi block width; must cover `ell` | `ell` |
| `--resources` | Add implemented Jacobi core resource measurements | Off |

The small Jacobi workflow supports block widths through 12 bits. Shor uses
`2*n` exponent qubits and `n` target qubits, where `n=N.bit_length()`. Its default
20-qubit guard therefore permits the quantum path through 6-bit inputs.

| Example | Planned simulator size |
|---|---|
| Jacobi `N=45, B_max=5` | 5 data qubits, 32 arithmetic basis branches |
| Jacobi `N=63, B_max=7` | 6 data qubits, 64 arithmetic basis branches |
| Shor `N=15` | 12 simulated qubits; one complex128 array is 64 KiB |
| Shor `N=45` | 18 simulated qubits; one complex128 array is 4 MiB |
| Shor `N=175` | 24 simulated qubits; rejected by the default cap |

Array sizes are lower bounds, not total RAM estimates. Gates, Boolean work planes,
interpreter/library overhead and temporary arrays also consume memory. Increasing
Jacobi's block width can make circuit construction expensive before the branch
limit is reached. The configured caps are guards, not performance promises.
Start small, preview, then grow one size parameter at a time. Time/RSS/storage
budgets use polling rather than hard OS allocation quotas. Increasing shots
resamples the ideal distribution; it does not simulate a new circuit for each shot.

## 4. Run a batch or parameter sweep

Edit `configs/examples/workflows.toml`, or create another batch file. A minimal
paired quantum-core comparison is:

```toml
[defaults]
shots = 1024
seed = 191
preprocessing = false
max_qubits = 20

[[cases]]
algorithm = "jacobi"
N = 45
bound = 5

[[cases]]
algorithm = "shor"
N = 45
base = 2
```

Each `[[cases]]` entry overrides `[defaults]`. Add explicit cases to vary `N`,
Jacobi bounds/block widths, Shor bases, seeds or shots. Duplicate parameters are
allowed and produce separate records. Batches contain 1..128 cases and execute
sequentially. Put case parameters in TOML; batch CLI flags control budgets and
output location instead.

```bash
.venv/bin/python scripts/simulate_factoring.py --batch configs/examples/workflows.toml --dry-run
.venv/bin/python scripts/simulate_factoring.py --batch configs/examples/workflows.toml --time-seconds 120 --batch-seconds 600
```

The whole-batch budget is capped at 24 hours. The CLI accepts 256..8192 MiB of
worker RSS and 1..3600 seconds per case. Cases that exceed guards or budgets
receive a status record; earlier completed rows remain saved. A partial invocation
returns a nonzero exit code. There is no automatic checkpoint/restart support.

For component/reference sweeps, use the separate TOML runner:

```bash
.venv/bin/python scripts/run_experiments.py configs/examples/probability.toml
.venv/bin/python scripts/run_experiments.py configs/examples/quantum.toml
.venv/bin/python scripts/run_experiments.py configs/examples/paper-resources.toml
.venv/bin/python scripts/analyze_paper_streaming.py --block-bits 3 --blocks 2 3 4 6
```

`probability.toml` covers ideal Fourier distributions; `quantum.toml` covers small
quantum-core checks. `resources.toml` retains baseline resource sweeps;
`paper-resources.toml` and `paper-streaming.toml` select the paper streaming mode.
`instances.toml` demonstrates fixed-setting comparisons across inputs. These
component experiments are separate from complete factoring workflow cases.
Legacy `plot` and `save_distributions` settings load for compatibility but do not
enable automatic plotting or raw-distribution export.

## 5. Where results go

By default, simulation commands append to these fixed files:

```text
.scratch/statistics/
  jacobi.csv                     Complete Jacobi workflow records
  shor.csv                       Standard quantum Shor workflow records
  probability.csv                Ideal-distribution sweep records
  quantum.csv                    Quantum-core sweep records
  resources.csv                  Resource/component sweep records
```

A type's file is created on its first run. Single and batch runs share the same
file. Every completed or managed-failure case adds one row; repeated settings
never overwrite earlier rows. Local CSV writers/readers use POSIX file locks
(tested on macOS). A mismatching existing CSV schema is rejected without replacing
that file; select a fresh statistics directory if necessary.

The workflow CLI prints compact case statistics and an invocation summary. Its
workers use disposable input/output/log files, which are removed when execution
ends; a failed worker's short log tail is retained in its error field. Full
probability arrays, statevectors, per-shot samples, source copies and per-run
completion manifests are not saved. Compact candidate histograms are retained.

CSV fields include:

| Fields | Interpretation |
|---|---|
| `run_id`, `case_id`, `timestamp_utc`, `status`, `error` | Identify executions and distinguish completion from rejection/failure |
| `N`, `B_max`, `block_bits`, `base`, `shots`, `seed` | Public input and experiment settings |
| `preprocessing`, `quantum_executed`, `exit_stage`, `scope` | Separate full-workflow exits from quantum-core execution |
| `factor_probability` | Full-distribution probability of obtaining any nontrivial divisor |
| `sampled_successes`, `sampled_factor_frequency` | Success count and frequency in the recorded shots |
| `candidate_histogram` | Compact counts of sampled candidates |
| `recovery_probability` | Probability of exactly recovering truth `Q`, when an evaluation configuration supplies it |
| `total_probability`, `normalization_error` | Probability-mass diagnostics; no failed outcomes are discarded |
| `worker_wall_seconds`, `peak_rss_bytes` | Classical worker wall time and monitored peak RSS |
| `worker_compute_seconds` | In-worker workflow/component timing when available |
| `simulation_qubits` | Qubits represented by the dense statevector portion of the simulator |
| `total_logical_qubits`, `gate_count`, `logical_depth` | Implemented resource measurements, when available |
| `source_hash`, `git_commit`, `git_dirty`, `python`, `software`, `parameters`, `details` | Reproduction metadata and additional compact metrics |

`software`, `parameters`, `candidate_histogram` and `details` contain JSON within
CSV cells. Blank unknown costs must remain unknown; do not convert them to zero.
Not every experiment type populates every field. In particular, the high-level
Shor modular exponentiation does not provide full decomposed resource costs.

Use `--statistics-dir .scratch/my-study/statistics` to separate a study. Pass the
same directory to the plotting command. Keep the resolved configuration and source
version fixed for a formal sweep; code/source changes are recorded as distinct
provenance. The statistics directory cannot be inside `docs/` or `results/`.

The original reproducer is an explicit exception:

```bash
.venv/bin/python src/reproduce_math_example.py
```

It regenerates the versioned `results/math-example/` CSV/JSON reference dataset,
not the workflow statistics. This is not required for ordinary simulation runs.
Its checked `N=45, zero_phase=+1` probabilities are:

| `B_max` | Data qubits | Recover `Q=5` | Obtain any nontrivial divisor |
|---|---:|---:|---:|
| 5 | 5 | 0.5004401378 | 0.6383160343 |
| 8 | 7 | 0.4020123537 | 0.5428148288 |

## 6. After a simulation

1. Open the CSV in a spreadsheet or a CSV reader. Start with `status`, `error`,
   `quantum_executed` and `exit_stage`. A classical exit can be a valid algorithm
   result; a rejected or timed-out case is not a measured zero success rate.
2. Compare matched inputs and success definitions. Keep classical preprocessing
   results separate from quantum-only cases, and fixed-base Shor results separate
   from averages over base choices. More shots reduce sampling noise; they do not
   change the exact ideal success probability for a fixed case.
3. Generate figures with a separate command:

   ```bash
   .venv/bin/python scripts/plot_statistics.py --types jacobi shor --quantum-only
   ```

   This reads completed records, without running a simulator or changing the CSVs.
   It writes `.scratch/plots/statistics-comparison.png` and
   `.scratch/plots/statistics-comparison.pdf`. The default panels show success
   probabilities/sampled frequencies, classical worker time and peak RSS.
4. Select another saved dataset, axis or figure destination when needed:

   ```bash
   .venv/bin/python scripts/plot_statistics.py --types resources --x block_bits --output-dir .scratch/plots/resources
   .venv/bin/python scripts/plot_statistics.py --files .scratch/statistics/shor.csv --x shots --quantum-only --output-dir .scratch/plots/shor
   .venv/bin/python scripts/plot_statistics.py --statistics-dir .scratch/my-study/statistics --types jacobi shor --output-dir .scratch/my-study/plots
   ```

   Supported axes are `N`, `B_max`, `block_bits` and `shots`. Resource-only plots
   show known gate, logical-qubit and depth measurements. Curves remain separated
   by algorithm, scope, base, source version and relevant parameters. Repeated
   sampled frequencies are weighted by shots; exact probabilities and classical
   time/RSS are averaged within each matching group. Unknown resources are absent.
5. Run more cases to append rows, then rerun plotting for an updated snapshot.
   Reusing a figure destination replaces its existing PNG/PDF; simulation itself
   never calls plotting.
6. Archive the statistics CSVs, batch TOML and selected figures in your study/report
   workspace. `.scratch/` is ignored by Git, including useful statistics: copy
   results you want to retain before cleaning it. Failed cases have no resumable
   state; change their limits/parameters as appropriate and rerun them explicitly.

## 7. Implementation scope and comparison goal

| Path | Implemented | Current limit |
|---|---|---|
| Mathematical reference | Exact integer Jacobi, phase table, reconstruction and classical streaming trace | Reference calculations, not reversible quantum gates |
| Fourier reference | Direct standard-library DFT and optional NumPy FFT | Classical ideal-distribution calculation |
| Jacobi workflow | Small-factor preprocessing, H, arithmetic phase oracle, exact negative QFT, reconstruction and scoring | Baseline arithmetic costs; small-instance simulation |
| Paper-style streaming | Algorithm 4.2 control cleanup, reciprocal-assisted quotient and low-block recycling | Actual elementary gates, without fast arithmetic subroutines |
| Standard quantum Shor | Classical checks, coherent modular exponentiation, inverse QFT and verified candidate extraction | Opaque Cirq arithmetic gate; elementary gate/depth/full workspace unknown |
| Resource analysis | Implemented decompositions, declared logical wires and explicit scheduling/connectivity | Arbitrary-rotation T synthesis remains unresolved |
| Paper asymptotics | Sourced conditional growth models | Models are not measured implemented circuit counts |

The Jacobi simulator's `basis_batch` path executes every X/CX/CCX/Z gate on all
input basis branches, checks workspace cleanup, then uses Cirq for the data H/QFT.
It avoids a dense statevector over thousands of arithmetic work wires. This is a
specialized exact gate simulator, not a general full-workspace statevector backend.
Both current algorithm workflows use exact QFT; the paper's approximate-QFT
resource optimization is not implemented.

The current multiplication-accumulate primitive has a `Theta(m^4)` CCX leading
order. Conservative implemented bounds are
`O((ceil(n/m)-1)*m^4 + m^3 + ell^2)` gates and `O(m^3)` workspace; they are not
claims of optimality. `resources/paper.py` documents source-derived bounds and
keeps them separate from the paper's conditional fast-subroutine model.

Fast parallel multiplication, near-linear reversible Jacobi and their matching
fast reciprocal/inverse subroutines are outside the current implementation scope.
The literature describes these constructions, but this project has not identified
a sufficiently complete, compatible gate-level implementation to reuse. Developing
them is beyond the current time and engineering budget.

The eventual comparison distinguishes our implemented Jacobi workflow, standard
quantum Shor functional simulations and the paper's theoretical fast instantiation.
At present, success statistics and classical simulator time/RSS can be compared
under matched conditions. Unknown Shor gate/depth/full-workspace costs must remain
unknown. CPU simulation time is not quantum runtime. Ground-truth factors never
select phases, reconstruction candidates or algorithm decisions; optional truth
is introduced only during evaluation.

## 8. Developer tools and Git

The test suite covers mathematics, DFT/FFT, gate truth tables and inverses,
workspace cleanup, streaming stages, quantum distributions, resources, budgets,
concurrent statistics append and independent plotting. Developer commands are:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/check_shared_files.py
.venv/bin/python scripts/check_quantum_environment.py
.venv/bin/python scripts/check_quantum_core.py
```

They are explicit checks, not required after every simulation. The standalone
`compare_fourier_backends.py` prints timing/agreement metrics for DFT/FFT rather
than appending workflow statistics.

Stage the reproducible implementation and its operating instructions together:

| Paths | Why they belong in the implementation change |
|---|---|
| `README.md` | Setup, running, interpreting statistics, plotting and scope |
| `src/` | Mathematical references, both algorithms, circuits, simulators, resources and experiment infrastructure |
| `scripts/` | Simulation/plotting CLIs, component sweeps and developer checks |
| `configs/` | Shareable batch and sweep settings |
| `tests/` | Independent numerical and workflow regression checks |
| `requirements-fft.txt`, `requirements-quantum.txt`, `requirements-experiments.txt`, `requirements-comparison.txt` | Direct dependency groups and pinned versions |
| `requirements-quantum-lock.txt` | Complete recorded environment snapshot |
| `dependency-plan-quantum.txt`, `quantum-environment-inventory.json` | Dependency purposes, inventory and import locations |

From the repository root, after reviewing your changes:

```bash
git status --short
git diff --stat
git diff --cached --stat

git add README.md src scripts tests configs \
  requirements-fft.txt requirements-quantum.txt \
  requirements-experiments.txt requirements-comparison.txt \
  requirements-quantum-lock.txt dependency-plan-quantum.txt \
  quantum-environment-inventory.json

git diff --cached --stat
git diff --cached
```

`git add` stages a local snapshot; it does not commit or push. Re-add a file if you
change it after staging. The existing `LICENSE`, reviewed PDFs and
`results/math-example/` dataset remain versioned; they need no additional staging
when unchanged. Additional shared result datasets need an explicit inclusion policy.

## 9. Shared LaTeX and Overleaf

The poster source is tracked under `reports/latex/poster/`. In the Overleaf
project connected to this repository, select `reports/latex/poster/main.tex`
as the main document and use pdfLaTeX. GitHub/Overleaf synchronization shares
committed and pushed files; a local edit by itself is not an Overleaf update.

The poster can be compiled from the repository root or its own directory.
It resolves the chapter files and the vector PDFs in the root `figures/`
directory in both cases. For example, a section can directly include
`\includegraphics[width=0.95\linewidth]{fig3_jacobi_vs_shor.pdf}`.
See `reports/latex/poster/README.md` for editing and build commands.

Document source files are shared only under `reports/latex/`. Generated document
PDFs and LaTeX build intermediates stay ignored there; the root `figures/*.pdf`
files remain shared inputs. The existing report ZIP in `reports/` is retained
as an explicitly allowed snapshot, rather than allowing arbitrary archives.

Keep `.venv/`, `.scratch/`, caches, `.pyc` files, raw arrays, local statistics,
preview plots, translations and external diagram/document build sources out of
this implementation commit. The existing `.gitignore` covers local environments,
scratch output and intermediates. Formal report/PDF changes are reviewed separately.

## 10. Recorded simulation datasets

[The expanded 7 December dataset](results/simulations-2026-12-07/README.md)
contains 1,272 completed paper-style Jacobi gate cases over 318 integers
(20-183 bits) and 363 separately executed FFT references. Every gate case
also enabled FFT amplitude validation. The export includes parameters,
execution provenance, audit metrics and file-integrity checks. It uses a
compact schema with `p_Q` and `p_factor`; do not append it to the full runner
statistics CSVs. Its README explains the columns and matching keys.

The time-limited campaign left 909 additional FFT references and four resource
jobs unrun. These files contain probabilities and classical simulator time/RSS,
not additional quantum gate/depth/qubit counts. Local Windows runtime fixes are
identified by hash but were not included in the export; the provenance record
states the resulting reproduction limit.

The earlier [3 December dataset](results/simulations-2026-12-03/README.md)
remains unchanged.

## Source and attribution

Kahanamoku-Meyer, Ragavan, Vaikuntanathan, and Van Kirk,
*The Jacobi Factoring Circuit: Quantum Factoring with Near-Linear Gates and
Sublinear Space and Depth*, [arXiv:2412.12558v4](https://arxiv.org/abs/2412.12558v4).

The Shor functional implementation follows the
[official Cirq Shor example](https://quantumai.google/cirq/experiments/shor).
Preserve the project's `LICENSE` and the distinction between executable
implementations, classical references and conditional resource models.
