"""Reversible streaming recurrence, with explicit off-domain identity and cleanup."""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from ._gates import ONE, BooleanBuilder, GateBuilder, ReversibleBloq, constant, extend
from .arithmetic import _require_width, build_inverse_mod_power_of_two, verify_reversible_component
from ..streaming import stream_trace


@lru_cache(maxsize=64)
# XOR forward/inverse carry functions into target, preserving all sources [D11]
def _carry_xor(N_block: int, block_bits: int, inverse_action: bool) -> ReversibleBloq:
    m = block_bits
    builder = GateBuilder({'u': m, 'inverse': m, 'z': m, 'target': m})
    logic = BooleanBuilder(builder)
    u, inv, z = (builder.bits[name] for name in ('u', 'inverse', 'z'))

    product = logic.multiply(u, inv, m)
    inverse_wrong = logic.nonzero([logic.invert(product[0])] + product[1:])
    valid = logic.and_(u[0], logic.and_(logic.invert(inverse_wrong), logic.less(z, u)))

    if inverse_action:
        numerator = constant(N_block, m) + z
        _, remainder = logic.divide(numerator, u)
        updated = extend(remainder, m)
    else:
        difference = logic.subtract(constant(N_block, m), z)
        control = logic.multiply(inv, difference, m)
        wide_product = logic.multiply(control, u, 2 * m)
        combined = logic.add(extend(z, 2 * m), wide_product)
        updated = combined[m:]

    result = logic.select(valid, updated, z)
    logic.copy_outputs([(result, builder.bits['target'])])
    return builder.finish('Inverse carry XOR' if inverse_action else 'Forward carry XOR')


@lru_cache(maxsize=64)
# Preserve u/inverse and replace z by its next carry; all work returns to zero [D11]
def build_streaming_round(N_block: int, block_bits: int) -> ReversibleBloq:
    _require_width(block_bits)
    if not isinstance(N_block, int) or not 0 <= N_block < 2**block_bits:
        raise ValueError('N_block must fit the declared block width')
    builder = GateBuilder({'u': block_bits, 'inverse': block_bits, 'z': block_bits})
    temporary = builder.allocate(block_bits)
    u,  inv, z = (builder.bits[name] for name in ('u', 'inverse', 'z'))

    builder.append(_carry_xor(N_block, block_bits, False), u=u, inverse=inv, z=z, target=temporary)
    builder.append(_carry_xor(N_block, block_bits, True), u=u, inverse=inv, z=temporary, target=z)
    for old, new in zip(z, temporary):
        builder.swap(old, new)

    return builder.finish('Reversible streaming carry update')


@lru_cache(maxsize=32)
# Preserve u; XOR the (m+1)-bit signed s into its target with clean workspace [D11, D03, D08]
def build_streaming_reduction(N: int, block_bits: int, width: int, *, mode: str = 'baseline') -> ReversibleBloq:
    if mode == 'paper':
        from .paper_streaming import build_paper_streaming_reduction
        return build_paper_streaming_reduction(N, block_bits, width)
    if mode != 'baseline':
        raise ValueError('Streaming mode must be baseline or paper')
    _require_width(block_bits, width)
    if not (isinstance(N, int) and N > 0 and N < 2**width and width >= block_bits and width % block_bits == 0):
        raise ValueError('Invalid padded streaming parameters')
    m = block_bits
    builder = GateBuilder({'u': m, 's': m + 1})
    u = builder.bits['u']
    inverse, carry = builder.allocate(m), builder.allocate(m)

    builder.append(build_inverse_mod_power_of_two(m), u=u, target=inverse)
    for j in range(width // m - 1):
        n_block = (N >> (j * m)) % 2**m
        builder.append(build_streaming_round(n_block, m), u=u, inverse=inverse, z=carry)
    computation = builder.gates.copy()

    logic = BooleanBuilder(builder)
    high_block = N >> (width - m)
    signed_s = logic.subtract(constant(high_block, m + 1), extend(carry, m + 1))
    signed_s = [logic.and_(u[0], bit) for bit in signed_s]
    logic.copy_outputs([(signed_s, builder.bits['s'])])

    builder.gates.extend(reversed(computation))
    return builder.finish('Reversible streaming reduction')


# Exhaust all u/inverse/carry basis states, including the off-domain identity [V01]
def verify_streaming_round(N_block: int, block_bits: int) -> dict:
    if block_bits > 4:
        raise ValueError('Exhaustive round verification is limited to four-bit blocks')
    component = build_streaming_round(N_block, block_bits)
    base = 2**block_bits
    cases = [dict(u=u, inverse=inv, z=z) for u in range(base) for inv in range(base) for z in range(base)]

    def reference(row):
        u, inv, z = row['u'], row['inverse'], row['z']
        if u % 2 and u * inv % base == 1 and z < u:
            control = inv * (N_block - z) % base
            return dict(row, z=(z + control * u) // base)
        return row

    return verify_reversible_component(component, reference, cases)


# Compare decomposed gates with A's trace, signed encoding, inverse, and cleanup [V01]
def verify_streaming_reduction(N: int, block_bits: int, width: int, odd_inputs: Sequence[int]) -> dict:
    component = build_streaming_reduction(N, block_bits, width)
    if any(not isinstance(u, int) or not 0 < u < 2**block_bits or u % 2 == 0 for u in odd_inputs):
        raise ValueError('Inputs must be positive odd integers fitting the block width')
    cases = [dict(u=u, s=0) for u in odd_inputs]

    def reference(row):
        _, signed_s = stream_trace(N, row['u'], block_bits, width)
        return dict(row, s=row['s'] ^ (signed_s % 2**(block_bits + 1)))

    return verify_reversible_component(component, reference, cases)
