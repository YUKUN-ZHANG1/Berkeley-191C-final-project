"""Score already reconstructed outcomes, keeping ground truth out of decisions."""

from .postprocess import is_nontrivial_factor


# Copy outcome rows and append the two success flags [R01]
def evaluate_outcomes(outcomes: list[dict], N: int, Q: int | None = None, *, candidate_key: str = 'denominator') -> list[dict]:
    return [
        dict(
            row,
            recover_Q=None if Q is None else row[candidate_key] == Q,
            nontrivial_factor=is_nontrivial_factor(row[candidate_key], N),
        )
        for row in outcomes
    ]


# Sum a full evaluated distribution without renormalizing or sampling [R01]
def summarize_outcomes(outcomes: list[dict]) -> dict:
    return dict(
        total_probability=sum(row['probability'] for row in outcomes),
        recovery_probability=(None if any(row['recover_Q'] is None for row in outcomes)
                              else sum(row['probability'] for row in outcomes if row['recover_Q'])),
        factor_probability=sum(row['probability'] for row in outcomes if row['nontrivial_factor']),
    )
