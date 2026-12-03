"""Classical integer trace of the source paper's Algorithm 4.2."""


# Trace blockwise reduction of N; the returned s is signed, not N % u [A01]
def stream_trace(N: int, u: int, m: int, width: int) -> tuple[list[dict], int]:
    if not (
        N > 0 and m > 0 and width >= m and width % m== 0
        and u > 0 and u % 2 == 1 and u < 2**m and N < 2**width
    ):
        raise ValueError("Invalid streaming parameters")

    base = 2**m
    inverse = pow(u, -1, base)
    z = 0
    rows = []
    for j in range(width // m - 1):
        processed_bits = j * m
        n_block = (N >> processed_bits) % base

        control = inverse * (n_block - z) % base
        updated_z = z + control * u
        next_z = updated_z // base

        Y = 2**processed_bits * z + N % 2**processed_bits
        assert Y % u == 0 and 0 <= Y < 2**processed_bits * u

        assert updated_z % base == n_block and updated_z // u == control
        rows.append(dict(
            j=j, N_j=n_block, inverse=inverse, z=z, ctrl=control,
            z_prime=updated_z, z_next=next_z, Y=Y,
        ))
        z = next_z

    remaining_shift = width - m
    s = (N >> remaining_shift) - z
    multiple = 2**remaining_shift * z + N % 2**remaining_shift
    assert multiple % u == 0 and N - multiple == 2**remaining_shift * s
    assert abs(s) < base
    return rows, s
