"""Classical integer trace of the source paper's Algorithm 4.2.

The trace checks the arithmetic identities that a later reversible circuit must
realize. It does not implement coherent updates, workspace cleanup, or gates.
"""


def stream_trace(N: int, u: int, m: int, width: int) -> tuple[list[dict], int]:
    """Return (round records, signed remainder s) for blockwise reduction of N.

    u is an odd positive integer below 2**m. The classical integer N fits in
    the padded bit width `width`, which is a positive multiple of block width m.
    Rounds consume low blocks first, leaving the highest block for the final s.
    A one-block input therefore returns an empty list of round records.

    The result satisfies N = multiple + 2**(width-m)*s for a multiple of u,
    with abs(s) < 2**m. It need not be the usual nonnegative remainder N % u.
    Round dictionaries retain the original CSV names from the reference example.
    """
    if not (
        N > 0 and m > 0 and width >= m and width % m == 0
        and u > 0 and u % 2 == 1 and u < 2**m and N < 2**width
    ):
        raise ValueError("Invalid streaming parameters")

    base = 2**m
    inverse = pow(u, -1, base)  # Exists because u is odd.
    z = 0
    rows = []
    for j in range(width // m - 1):
        processed_bits = j * m
        n_block = (N >> processed_bits) % base

        # Choose control so updated_z's low m bits equal the known N block.
        control = inverse * (n_block - z) % base
        updated_z = z + control * u
        next_z = updated_z // base

        # Y joins the carry z to the already consumed low bits of N. It remains
        # a bounded multiple of u; this is the round's integer invariant.
        Y = 2**processed_bits * z + N % 2**processed_bits
        assert Y % u == 0 and 0 <= Y < 2**processed_bits * u

        # The known low bits and recoverable control motivate later cleanup.
        # These identities alone do not implement reversible uncomputation.
        assert updated_z % base == n_block and updated_z // u == control
        rows.append(dict(
            j=j, N_j=n_block, inverse=inverse, z=z, ctrl=control,
            z_prime=updated_z, z_next=next_z, Y=Y,
        ))
        z = next_z

    # Subtract the carried multiple from the final, highest block.
    remaining_shift = width - m
    s = (N >> remaining_shift) - z
    multiple = 2**remaining_shift * z + N % 2**remaining_shift
    assert multiple % u == 0 and N - multiple == 2**remaining_shift * s
    assert abs(s) < base
    return rows, s
