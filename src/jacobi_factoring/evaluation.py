"""Score already reconstructed outcomes, keeping ground truth out of decisions.

Q is used only after phases, Fourier amplitudes, and candidate denominators
have been computed. Recovering exactly Q and finding any nontrivial divisor
are separate success metrics.
"""

from .postprocess import is_nontrivial_factor


def evaluate_outcomes(outcomes: list[dict], N: int, Q: int) -> list[dict]:
    """Copy outcome rows and append the two success flags.

    Input rows contain at least `denominator` and `probability`. Existing fields
    (including candidate selection) are preserved and input rows are not mutated.
    Q is the ground-truth factor supplied exclusively for evaluation.
    """
    return [
        dict(
            row,
            recover_Q=row['denominator'] == Q,
            nontrivial_factor=is_nontrivial_factor(row['denominator'], N),
        )
        for row in outcomes
    ]


def summarize_outcomes(outcomes: list[dict]) -> dict:
    """Sum a full evaluated distribution without renormalizing or sampling.

    Rows must include `probability`, `recover_Q`, and `nontrivial_factor`.
    Return the total mass as a numerical diagnostic alongside both success
    probabilities. Retaining the measured total exposes normalization errors.
    """
    return dict(
        total_probability=sum(row['probability'] for row in outcomes),
        recovery_probability=sum(row['probability'] for row in outcomes if row['recover_Q']),
        factor_probability=sum(row['probability'] for row in outcomes if row['nontrivial_factor']),
    )
