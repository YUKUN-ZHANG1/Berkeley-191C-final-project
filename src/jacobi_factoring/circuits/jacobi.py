"""Arithmetic Jacobi phase oracle: compute flags, apply Z, uncompute all workspace."""
from __future__ import annotations

from functools import lru_cache

from ..conventions import register_size
from ._gates import GateBuilder, ReversibleBloq
from .arithmetic import build_signed_jacobi, build_split_twos, build_zero_test
from .streaming import build_streaming_reduction


# Choose widths using only public parameters, covering all positive encoded x [C01]
def _jacobi_parameters(N: int, bound: int, block_bits: int | None):
    if not isinstance(N, int) or N <= 0 or N % 2 == 0:
        raise ValueError('N must be positive and odd')
    ell, _ = register_size(bound)
    m = ell if block_bits is None else block_bits
    if not isinstance(m, int) or m < ell:
        raise ValueError('block_bits must be at least the Fourier-register width')
    width = max(m, ((N.bit_length() + m - 1) // m) * m)
    return ell, m, width


# Derive label/work widths from the actual oracle decomposition, not a model [D00, E01]
def plan_jacobi_registers(N: int, bound: int, *, block_bits: int | None = None,
                         streaming_mode: str = 'baseline') -> dict[str, int]:
    component = build_jacobi_phase_oracle(
        N,
        bound,
        block_bits=block_bits,
        streaming_mode=streaming_mode,
    )
    widths = dict(component.registers)
    if component.work_bits:
        widths['work'] = component.work_bits
    return widths


@lru_cache(maxsize=32)
# Preserve label and XOR its positive input into an (ell+1)-bit x register [D01]
def build_positive_input_lift(ell: int) -> ReversibleBloq:
    if not isinstance(ell, int) or ell < 1:
        raise ValueError('ell must be a positive integer')
    builder = GateBuilder({'label': ell, 'x': ell + 1})
    label, x = builder.bits['label'], builder.bits['x']

    for source, target in zip(label, x):
        builder.emit('CX', source, target)
    builder.append(build_zero_test(ell), value=label, flag=[x[ell]])

    return builder.finish('Positive-input label lift')


@lru_cache(maxsize=32)
# XOR the Jacobi reciprocity/twos correction into parity; preserve u and t [D09]
def build_reciprocity_parity(N: int, block_bits: int, width: int, exponent_bits: int) -> ReversibleBloq:
    if (
        N <= 0
        or N % 2 == 0
        or min(block_bits, exponent_bits) < 1
        or width < block_bits
        or width % block_bits
    ):
        raise ValueError('Invalid reciprocity parameters')
    builder = GateBuilder({'u': block_bits, 'exponent': exponent_bits, 'parity': 1})
    u, t, target = builder.bits['u'], builder.bits['exponent'], builder.bits['parity'][0]

    if ((N * N - 1) // 8) % 2:
        builder.emit('CX', t[0], target)
    if ((N - 1) // 2) % 2 and block_bits > 1:
        builder.emit('CX', u[1], target)
    if (width - block_bits) % 2:
        for index in (1, 2):
            if index < block_bits:
                builder.emit('CX', u[index], target)

    return builder.finish('Jacobi reciprocity parity')


@lru_cache(maxsize=32)
# Preserve label and XOR Jacobi negative/zero flags, cleaning every internal bit [D01, D02, D08, D09, D10]
def build_jacobi_compute(N: int, bound: int, *, block_bits: int | None = None,
                         streaming_mode: str = 'baseline') -> ReversibleBloq:
    ell, m, width = _jacobi_parameters(N, bound, block_bits)
    exponent_bits = max(1, ell.bit_length())
    builder = GateBuilder({'label': ell, 'negative': 1, 'zero': 1})
    label = builder.bits['label']
    x, odd = builder.allocate(ell + 1), builder.allocate(m)
    exponent, signed_s = builder.allocate(exponent_bits), builder.allocate(m + 1)
    short_negative, short_zero, parity = (builder.allocate(1) for _ in range(3))

    builder.append(build_positive_input_lift(ell), label=label, x=x)
    builder.append(build_split_twos(ell + 1, m), x=x, odd=odd, exponent=exponent)
    builder.append(build_streaming_reduction(N, m, width, mode=streaming_mode), u=odd, s=signed_s)

    builder.append(
        build_signed_jacobi(m + 1, m),
        s=signed_s,
        u=odd,
        negative=short_negative,
        zero=short_zero,
    )
    builder.append(
        build_reciprocity_parity(N, m, width, exponent_bits),
        u=odd,
        exponent=exponent,
        parity=parity,
    )
    computation = builder.gates.copy()

    builder.emit('X', short_zero[0])
    for control in (short_negative[0], parity[0]):
        builder.controlled_x([short_zero[0], control], builder.bits['negative'][0])
    builder.emit('X', short_zero[0])
    builder.emit('CX', short_zero[0], builder.bits['zero'][0])

    builder.gates.extend(reversed(computation))
    return builder.finish('Jacobi sign and zero computation')


@lru_cache(maxsize=32)
# Apply the Jacobi phase with compute-Z-uncompute; keep zero-symbol amplitudes [J03, D10]
def build_jacobi_phase_oracle(N: int, bound: int, *, zero_phase: int = 1, block_bits: int | None = None,
                             streaming_mode: str = 'baseline') -> ReversibleBloq:
    ell, _, _ = _jacobi_parameters(N, bound, block_bits)
    if zero_phase not in (-1, 1):
        raise ValueError('zero_phase must be +1 or -1')
    builder = GateBuilder({'label': ell})
    negative, zero = builder.allocate(1), builder.allocate(1)

    computation = build_jacobi_compute(
        N,
        bound,
        block_bits=block_bits,
        streaming_mode=streaming_mode,
    )
    builder.append(computation, label=builder.bits['label'], negative=negative, zero=zero)
    forward = builder.gates.copy()

    builder.emit('Z', negative[0])
    if zero_phase == -1:
        builder.emit('Z', zero[0])
    builder.gates.extend(reversed(forward))

    return builder.finish('Arithmetic Jacobi phase oracle')
