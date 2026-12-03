"""Algorithm 4.2's control cleanup and reusable low-block window, in real gates."""
from __future__ import annotations

from functools import lru_cache

from ._gates import ZERO, BooleanBuilder, GateBuilder, ReversibleBloq, constant, extend
from .arithmetic import _require_width, build_inverse_mod_power_of_two, build_multiply_accumulate


@lru_cache(maxsize=32)
# XOR floor(2**(2*m)/u) into a 2*m+1-bit target; define u=0 as zero [D03]
def build_fixed_reciprocal(block_bits: int) -> ReversibleBloq:
    _require_width(block_bits)
    m = block_bits
    builder = GateBuilder({'u': m, 'reciprocal': 2 * m + 1})
    logic = BooleanBuilder(builder)
    quotient, _ = logic.divide(constant(2**(2 * m), 2 * m + 1), builder.bits['u'])
    logic.copy_outputs([(quotient, builder.bits['reciprocal'])])
    return builder.finish('Fixed-point reciprocal precomputation')


@lru_cache(maxsize=64)
# XOR inverse*(N_block-z) mod 2**m into control without changing its sources [D04]
def _control_xor(N_block: int, m: int) -> ReversibleBloq:
    builder = GateBuilder({'inverse': m, 'carry': m, 'control': m})
    logic = BooleanBuilder(builder)
    difference = logic.subtract(constant(N_block, m), builder.bits['carry'])
    control = logic.multiply(builder.bits['inverse'], difference, m)
    logic.copy_outputs([(control, builder.bits['control'])])
    return builder.finish('Paper streaming control computation')


@lru_cache(maxsize=32)
# XOR floor(z/u) into control for 0<=z<2**m*u and R=floor(2**(2*m)/u) [D06]
def build_reciprocal_quotient(block_bits: int) -> ReversibleBloq:
    _require_width(block_bits)
    m = block_bits
    builder = GateBuilder({'u': m, 'reciprocal': 2 * m + 1, 'z': 2 * m, 'control': m})
    logic = BooleanBuilder(builder)
    product = logic.multiply(builder.bits['z'], builder.bits['reciprocal'], 3 * m)
    q0 = product[2 * m:3 * m]
    # q0 underestimates floor(z/u) by at most one [D06]
    remainder = logic.subtract(builder.bits['z'], logic.multiply(q0, builder.bits['u'], 2 * m))
    correction = logic.invert(logic.less(remainder, extend(builder.bits['u'], 2 * m)))
    quotient = logic.add(q0, [ZERO] * m, carry=correction)
    logic.copy_outputs([(quotient, builder.bits['control'])])
    return builder.finish('Reciprocal quotient with one correction')


@lru_cache(maxsize=64)
# Build one round and retain stage boundaries for executable cleanup diagnostics [D04, D05, D06, D07]
def _paper_round_parts(N_block: int, block_bits: int):
    _require_width(block_bits)
    m = block_bits
    if not isinstance(N_block, int) or not 0 <= N_block < 2**m:
        raise ValueError('N_block must fit the block width')
    builder = GateBuilder({'u': m, 'inverse': m, 'reciprocal': 2 * m + 1, 'z': 2 * m, 'control': m})
    u, inverse, reciprocal, z, control = (builder.bits[name] for name in ('u', 'inverse', 'reciprocal', 'z', 'control'))
    stages = []

    builder.append(_control_xor(N_block, m), inverse=inverse, carry=z[:m], control=control)
    stages.append(('compute_control', len(builder.gates)))
    builder.append(build_multiply_accumulate(m, 2 * m), a=control, b=u, target=z)
    stages.append(('multiply_accumulate', len(builder.gates)))

    # carry<u implies floor(updated_z/u)=control, so XOR clears control [D06]
    builder.append(build_reciprocal_quotient(m), u=u, reciprocal=reciprocal, z=z, control=control)
    stages.append(('clear_control', len(builder.gates)))

    # The low block equals known N_block, so it can be cleared and reused [D07]
    for index in range(m):
        if N_block >> index & 1:
            builder.emit('X', z[index])
    for low, high in zip(z[:m], z[m:]):
        builder.swap(low, high)
    stages.append(('recycle_low_block', len(builder.gates)))
    return builder.finish('Paper Algorithm 4.2 streaming round'), tuple(stages)


# Build a round for odd u, carry<u, correct inverse/reciprocal, and zero control/high bits Outside this domain, only reversibility is promised [D04, D05, D06, D07]
def build_paper_streaming_round(N_block: int, block_bits: int) -> ReversibleBloq:
    return _paper_round_parts(N_block, block_bits)[0]


@lru_cache(maxsize=32)
# Compute signed s with reusable streaming rounds, then clear all workspace [D03, D04, D05, D06, D07, D08]
def build_paper_streaming_reduction(N: int, block_bits: int, width: int) -> ReversibleBloq:
    _require_width(block_bits, width)
    if not (isinstance(N, int) and 0 < N < 2**width and width >= block_bits and width % block_bits == 0):
        raise ValueError('Invalid padded streaming parameters')
    m = block_bits
    builder = GateBuilder({'u': m, 's': m + 1})
    u = builder.bits['u']
    z = builder.allocate(2 * m)
    if width > m:
        inverse, reciprocal, control = builder.allocate(m), builder.allocate(2 * m + 1), builder.allocate(m)
        builder.append(build_inverse_mod_power_of_two(m), u=u, target=inverse)
        builder.append(build_fixed_reciprocal(m), u=u, reciprocal=reciprocal)
        for j in range(width // m - 1):
            block = (N >> (j * m)) % 2**m
            builder.append(build_paper_streaming_round(block, m),
                           u=u, inverse=inverse, reciprocal=reciprocal, z=z, control=control)
    computation = builder.gates.copy()
    logic = BooleanBuilder(builder)
    signed_s = logic.subtract(constant(N >> (width - m), m + 1), extend(z[:m], m + 1))
    signed_s = [logic.and_(u[0], bit) for bit in signed_s]
    logic.copy_outputs([(signed_s, builder.bits['s'])])
    builder.gates.extend(reversed(computation))
    return builder.finish('Paper-schedule streaming reduction')


# Execute gate prefixes to expose control clearing and low-block recycling [V01]
def paper_round_stage_trace(N_block: int, block_bits: int, carries: list[dict]) -> list[dict]:
    m = block_bits
    component, stages = _paper_round_parts(N_block, m)
    cases = []
    for row in carries:
        u, carry = row['u'], row['carry']
        if not (0 < u < 2**m and u % 2 and 0 <= carry < u):
            raise ValueError('Trace inputs must satisfy the paper invariant')
        cases.append(dict(
            u=u,
            inverse=pow(u, -1, 2**m),
            reciprocal=2**(2 * m) // u,
            z=carry,
            control=0,
        ))
    records = []
    for name, end in stages:
        prefix = ReversibleBloq(
            name,
            component.registers,
            component.gates[:end],
            component.work_bits,
        )
        outputs, phases = prefix.simulate_batch(cases)
        for index, (row, phase) in enumerate(zip(outputs, phases)):
            records.append(dict(case=index, stage=name, gate_end=end, **row, phase=phase))
    return records
