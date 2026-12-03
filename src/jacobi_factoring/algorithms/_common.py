"""Shared validation and measured-candidate scoring for factoring workflows."""
from __future__ import annotations

from collections import Counter
import math

from ..evaluation import evaluate_outcomes, summarize_outcomes


# Check factoring input and sampling limits [B01]
def validate_workflow(N: int, shots: int, seed: int) -> None:
    if (
        type(N) is not int
        or N < 2
        or type(shots) is not int
        or not 1 <= shots <= 1_000_000
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError('Use N>=2, 1..1,000,000 shots, and a nonnegative integer seed')


# Score candidates and sample their ideal distribution [R01]
def finish_workflow(N: int, outcomes: list[dict], shots: int, seed: int, **metadata) -> dict:
    validate_workflow(N, shots, seed)
    total_probability = sum(row['probability'] for row in outcomes)
    if (
        not outcomes
        or any(not math.isfinite(row['probability']) or row['probability'] < 0 for row in outcomes)
        or abs(total_probability - 1) > 1e-10
    ):
        raise ArithmeticError('Invalid probability distribution')
    evaluated_outcomes = evaluate_outcomes(outcomes, N, candidate_key='factor')
    if len(evaluated_outcomes) == 1:
        sampled_indices = [0] * shots
    else:
        import numpy as np
        sampled_indices = np.random.default_rng(seed).choice(
            len(evaluated_outcomes),
            size=shots,
            p=[row['probability'] / total_probability for row in evaluated_outcomes],
        )
    samples = [int(evaluated_outcomes[index]['factor']) for index in sampled_indices]
    successful_samples = sum(evaluated_outcomes[index]['nontrivial_factor'] for index in sampled_indices)
    return dict(
        N=N,
        shots=shots,
        seed=seed,
        **metadata,
        outcomes=evaluated_outcomes,
        **summarize_outcomes(evaluated_outcomes),
        normalization_error=abs(total_probability - 1),
        sampled_factor_frequency=successful_samples / shots,
        sampled_successes=successful_samples,
        sampled_candidates=samples,
        candidate_histogram=dict(Counter(samples)),
        sampling_normalization_applied=len(evaluated_outcomes) > 1,
        simulation_reuse='One ideal distribution is simulated, then reused for independent samples.',
    )
