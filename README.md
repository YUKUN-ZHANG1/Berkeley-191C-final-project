# Berkeley 191C Final Project

Concrete resource estimates for the Jacobi factoring circuit, with reproducible small-instance calculations for integers of the form `N = P^2 Q`.

The mathematical source is Kahanamoku-Meyer, Ragavan, Vaikuntanathan, and Van Kirk, *The Jacobi Factoring Circuit: Quantum Factoring with Near-Linear Gates and Sublinear Space and Depth*, [arXiv:2412.12558v4](https://arxiv.org/abs/2412.12558v4).

## Current implementation

The standard-library reference program provides:

- Binary Jacobi-symbol evaluation from `x` and `N`.
- A fixed phase convention and positive-input encoding.
- Bounded-denominator rational reconstruction and candidate-factor checks.
- Classical traces of the streaming arithmetic recurrence.
- Direct evaluation of the ideal Fourier amplitudes for the small examples.
- Separate probabilities for recovering `Q` and for obtaining any nontrivial divisor.

The examples deliberately bypass the paper's classical trial division. The Fourier calculation evaluates the full distribution by direct DFT summation. The streaming traces verify integer arithmetic identities. Full reversible circuit decomposition, FFT backends, long-run management, Qualtran integration, and large-instance resource estimates are the next implementation stages.

The working reference code remains in one module to preserve the checked results during migration. The `src/jacobi_factoring/` package now contains 17 comment-only planning modules and package initializers. These files describe intended responsibilities; they do not implement FFT, quantum circuits, resource counting, or experiment execution. No new dependencies are required by the skeleton.

The reference script runs `N = 45` with `B_max = 5` and `8`, assigning phase `+1` when the Jacobi value is zero. By default it writes CSV/JSON results under `results/math-example/` and leaves `docs/` unchanged.

| Bound | Fourier-register qubits | Recover `Q = 5` | Obtain a nontrivial factor |
|---|---:|---:|---:|
| 5 | 5 | 0.5004401378 | 0.6383160343 |
| 8 | 7 | 0.4020123537 | 0.5428148288 |

These values are sums of the finite numerical probability distribution. Ground-truth factors evaluate the result, rather than generate phases or choose reconstructed candidates. Tests compare the arithmetic with independent small-domain references; floating-point comparisons use tolerances.

## Repository layout

```text
docs/                         Reviewed English PDF exports
src/reproduce_math_example.py Mathematical reference and reproduction entry
tests/                        Independent mathematical and workflow checks
results/math-example/         Small shared CSV/JSON reference dataset
scripts/check_shared_files.py Shared-file policy checks
configs/                      Planned experiment configuration
src/jacobi_factoring/          Comment-only modular implementation skeleton
figures/                      Reserved for future experiment figures
reports/                      Reserved for future reviewed report exports
.scratch/                     Ignored temporary workspace
```

## Planned file responsibilities

Paths below are relative to `src/jacobi_factoring/`. Each group is intended to produce a separately verifiable result as it is implemented.

### A. Mathematical reference

| File | Planned responsibility |
|---|---|
| `conventions.py` | Compute register sizes; define positive-input encoding, bit order, and Fourier conventions. Label zero represents `x = M`. |
| `number_theory.py` | Provide Binary Jacobi and integer helpers; retain the reference implementation when adding an accelerated backend. |
| `oracle.py` | Generate phases using only `x`, `N`, and declared conventions; assign phase `+1` to zero Jacobi values. |
| `postprocess.py` | Reconstruct fractions with denominator at most `B_max`; resolve ties by smaller denominator, then smaller value; check candidate factors. |
| `streaming.py` | Evaluate the classical Algorithm 4.2 integer recurrence and export round-by-round traces. |
| `evaluation.py` | Use ground-truth factors only for evaluation; report direct recovery of `Q` separately from recovery of any nontrivial divisor. |

Deliverables: checked arithmetic, reconstruction decisions, streaming traces, and the existing small-instance results. Ground-truth factors must not enter phase generation or candidate selection.

### B. Ideal distribution simulation

| File | Planned responsibility |
|---|---|
| `simulation/fourier.py` | Compute amplitudes with direct DFT and FFT, preserving the negative-exponent convention and `1/M` amplitude normalization; derive measurement probabilities. |

Deliverables: complete probability distributions, success probabilities, and stage timing measurements. Direct DFT remains the small-instance reference for FFT validation.

### C. Small quantum core

| File | Planned responsibility |
|---|---|
| `simulation/quantum_core.py` | Simulate Hadamards, a phase oracle, and the negative-exponent Fourier transform; compare amplitudes and probabilities against the numerical reference. |

Deliverables: small-circuit agreement checks for encoding, qubit order, phases, and Fourier conventions. Start with a reference phase oracle, then connect the reversible arithmetic oracle. The reference oracle's cost is not evidence of the paper's streaming circuit cost.

### D. Reversible arithmetic and Jacobi oracle

| File | Planned responsibility |
|---|---|
| `circuits/arithmetic.py` | Implement or adapt decomposable reversible arithmetic; specify widths, overflow behavior, work registers, and inverse operations. |
| `circuits/streaming.py` | Implement reversible streaming updates, compose rounds, and manage workspace and uncomputation. |
| `circuits/jacobi.py` | Compose the Jacobi computation, zero-value handling, phase application, and cleanup into an arithmetic phase oracle. |

Deliverables: small-width truth-table checks, inverse-operation and clean-ancilla checks, and decomposable components. Validate one streaming update before composing the full oracle.

### E. Resource evaluation

| File | Planned responsibility |
|---|---|
| `resources/counting.py` | Count gates and peak live logical qubits under explicit decomposition and cost assumptions; identify unresolved costs. |
| `resources/depth.py` | Compute or estimate depth using explicit gate dependencies, connectivity, and scheduling assumptions. |
| `resources/models.py` | Compose component costs into larger parameter sweeps and consistent comparison models, including a later Shor comparison. |

Deliverables: gate, space, and depth tables and growth curves, including block-width trade-offs. Distinguish decomposed counts, component-model estimates, and asymptotic expressions. Account for uncomputation and state how Fourier rotations and approximation precision are treated.

### F. Experiments and figures

| File | Planned responsibility |
|---|---|
| `experiments/config.py` | Read TOML configurations and validate experiment parameters and conventions. |
| `experiments/runner.py` | Run individual experiments and sweeps; time stages; save configuration, metrics, software versions, and code provenance. |
| `experiments/plotting.py` | Read saved results to produce success-probability, simulation-performance, and quantum-resource figures. |

Deliverables: reproducible CSV/JSON metrics and figures. Keep classical simulation time and memory distinct from quantum gate, space, and depth costs. Separate fixed-instance bound sweeps from sweeps that change the instances. New result datasets require the shared-file policy updates described below.

### Tools and implementation order

Planned tools are NumPy/SciPy for arrays and FFT, Matplotlib for figures, and Qualtran for reversible components and resource analysis. QuPy and Qulacs remain candidates for small quantum simulations, subject to compatibility and correctness checks. Optional accelerators include gmpy2 for Jacobi evaluation and pyFFTW for FFT; SymPy may support symbolic resource models. These are planning choices, not installed or pinned project dependencies. Add dependencies and record reproducible versions when their capabilities are implemented.

1. Extract group A from the existing reference entry without changing the checked results, then implement B and minimal experiment support from F.
2. Implement C and verify small quantum distributions against DFT/FFT.
3. Implement one reversible streaming component in D and basic counting in E.
4. Compose the arithmetic oracle, expand resource sweeps, and generate reviewed figures with F.

The existing `src/reproduce_math_example.py` remains the working entry point. Future thin entry scripts may dispatch simulation, circuit-check, resource-sweep, and plotting jobs. Disk-backed FFT, checkpoint recovery, and long-run budget enforcement are conditional later extensions.

## What belongs in Git

Share numerical code, tests, reviewed English PDFs, and compact reproducible results. LaTeX source and build files, translations, Overleaf ZIPs, preview images, caches, environments, large arrays, checkpoints, and non-reference runs are ignored.
