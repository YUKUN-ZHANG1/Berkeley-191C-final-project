"""Integer Jacobi-symbol arithmetic."""


# Compute (a/n) by binary reduction for positive odd n [A01]
def jacobi(a: int, n: int) -> int:
    if n <= 0 or n % 2 == 0:
        raise ValueError("The denominator must be positive and odd")

    a %= n
    sign = 1

    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                sign = -sign
        a, n = n, a
        if a % 4 == n % 4 == 3:
            sign = -sign
        a %= n

    return sign if n == 1 else 0
