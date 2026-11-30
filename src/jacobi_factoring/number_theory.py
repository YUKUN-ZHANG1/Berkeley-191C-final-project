"""Exact, standard-library number theory used by the reference phase oracle.

Binary Jacobi uses only the supplied integers. It does not factor the modulus
or need the ground-truth P and Q used to assess an experiment.
"""


def jacobi(a: int, n: int) -> int:
    """Return the Jacobi symbol (a/n), one of -1, 0, +1.

    The denominator must be positive and odd; n = 1 is allowed and returns 1.
    A zero result means a and n are not coprime. This is an arithmetic value,
    not yet a valid unit-magnitude phase for a quantum oracle.
    """
    if n <= 0 or n % 2 == 0:
        raise ValueError("The denominator must be positive and odd")
    a %= n
    sign = 1
    while a:
        # Remove powers of two using (2/n) = (-1)**((n*n - 1)/8).
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                sign = -sign

        # Exchange the odd arguments using quadratic reciprocity, then reduce.
        a, n = n, a
        if a % 4 == n % 4 == 3:
            sign = -sign
        a %= n

    # The Euclidean reduction leaves the gcd in n.
    return sign if n == 1 else 0
