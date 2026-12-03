"""Paper Algorithm 3.1 with the arithmetic Algorithm 4.1/4.2 oracle."""
from __future__ import annotations

from math import isqrt
from time import perf_counter

from ..conventions import register_size
from ..postprocess import reconstruct

from ._common import validate_workflow, finish_workflow


# Implement paper Step 1 by trial division through min(n**c,sqrt(N)), c>=2 [J01]
def small_prime_factor(N: int, exponent: int = 2) -> tuple[int | None, int]:
    if type(N) is not int or N < 2 or type(exponent) is not int or not 2 <= exponent<= 4:
        raise ValueError('Require N>=2 and integer preprocessing exponent in 2..4')
    limit = min(N.bit_length()**exponent, isqrt(N))
    if limit > 1_000_000:
        raise ValueError('Classical preprocessing exceeds the small-instance cap')
    if N > 2 and N % 2 == 0:
        return 2, limit
    for divisor in range(3, limit + 1, 2):
        if N % divisor == 0:
            return divisor, limit
    return None, limit


# Run preprocessing and the paper-style Jacobi workflow with exact QFT [J01, J02, J03, J04, J05, R01]
def simulate_jacobi_algorithm(N: int, bound: int, *, shots: int = 1024, seed: int = 191,
        preprocessing: bool = True, trial_exponent: int = 2, zero_phase: int = 1,
        block_bits: int | None = None, max_qubits: int = 20, max_branches: int = 4096) -> dict:
    validate_workflow(N, shots, seed)
    if (
        type(bound) is not int
        or not 1 <= bound <= N
        or type(preprocessing) is not bool
        or zero_phase not in (-1, 1)
    ):
        raise ValueError('Use 1<=bound<=N, boolean preprocessing, and a +/-1 zero phase')
    ell, M = register_size(bound)
    started = perf_counter()
    factor, threshold = small_prime_factor(N, trial_exponent) if preprocessing else (None, None)
    preprocessing_seconds = perf_counter() - started
    metadata = dict(
        algorithm='jacobi',
        B_max=bound,
        ell=ell,
        M=M,
        block_bits=block_bits or ell,
        streaming_mode='paper',
        preprocessing=preprocessing,
        preprocessing_threshold=threshold,
        trial_exponent=trial_exponent,
        preprocessing_seconds=preprocessing_seconds,
        scope='paper Algorithm 3.1 workflow' if preprocessing else 'quantum core with preprocessing explicitly skipped',
        paper_source='https://arxiv.org/html/2412.12558v4#S3',
        zero_phase=zero_phase,
        qft_mode='exact functional simulation',
        fast_subroutines_implemented=False,
    )
    if factor is not None:
        return finish_workflow(N, [dict(factor=factor, probability=1.0)], shots, seed, **metadata,
            exit_stage='classical_small_factor', quantum_executed=False, logical_quantum_calls=0,
            simulation_qubits=0, worker_compute_seconds=perf_counter() - started)
    if N % 2 == 0:
        raise ValueError('The quantum Jacobi core requires odd N; use preprocessing for even N')

    if (block_bits or ell) > 12:
        raise ValueError('Small workflow simulation supports block widths through 12 bits')
    from ..simulation.quantum_core import simulate_quantum_core
    result = simulate_quantum_core(N, bound, oracle_mode='arithmetic', zero_phase=zero_phase,
        block_bits=block_bits, simulation_backend='basis_batch', streaming_mode='paper',
        max_qubits=max_qubits, max_branches=max_branches)
    outcomes = []
    for y, p in enumerate(result['probabilities']):
        candidate = reconstruct(y, M, bound)
        outcomes.append(dict(
            y=y,
            numerator=candidate.numerator,
            factor=candidate.denominator,
            probability=p,
        ))
    return finish_workflow(
        N,
        outcomes,
        shots,
        seed,
        **metadata,
        exit_stage='measured_frequency_reconstruction',
        quantum_executed=True,
        logical_quantum_calls=shots,
        simulation_backend='basis_batch',
        simulation_qubits=result['dense_statevector_qubits'],
        total_logical_qubits=result['total_qubits'],
        ancilla_leakage_probability=result['ancilla_leakage_probability'],
        worker_compute_seconds=perf_counter() - started,
    )
