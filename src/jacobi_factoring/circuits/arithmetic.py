"""Elementary-gate reversible arithmetic with explicit clean workspace."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import lru_cache

from ._gates import ONE, ZERO, BooleanBuilder, GateBuilder, ReversibleBloq, constant, extend


# Validate classical widths before allocating gates or work wires [D00]
def _require_width(*widths: int) -> None:
    if any(not isinstance(width, int) or width < 1 for width in widths):
        raise ValueError('Register widths must be positive integers')


@lru_cache(maxsize=64)
# Map (a,b) to (a,b+a mod 2**bitsize), preserving a and cleaning carries [D05]
def build_modular_add(bitsize: int) -> ReversibleBloq:
    _require_width(bitsize)
    builder = GateBuilder({'a': bitsize, 'b': bitsize})
    a, b = builder.bits['a'], builder.bits['b']

    for shift, control in enumerate(a):
        for target in reversed(range(shift, bitsize)):
            builder.controlled_x([control] + b[shift:target], b[target])

    return builder.finish(f'Add modulo 2^{bitsize}')


@lru_cache(maxsize=64)
# Subtract by reversing the actual modular-adder gate decomposition [D04, D06, D08]
def build_modular_subtract(bitsize: int) -> ReversibleBloq:
    return build_modular_add(bitsize).adjoint()


@lru_cache(maxsize=64)
# Preserve a,b; add a*b to target modulo its explicitly declared width [D05]
def build_multiply_accumulate(bitsize: int, target_bits: int) -> ReversibleBloq:
    _require_width(bitsize, target_bits)
    builder = GateBuilder({'a': bitsize, 'b': bitsize, 'target': target_bits})
    a, b, target = (builder.bits[name] for name in ('a', 'b', 'target'))

    for i, left in enumerate(a):
        for j, right in enumerate(b):
            shift = i + j
            for k in reversed(range(shift, target_bits)):
                builder.controlled_x([left, right] + target[shift:k], target[k])

    return builder.finish('Schoolbook multiply-accumulate')


@lru_cache(maxsize=64)
# Preserve value and XOR [value==0] into flag, cleaning conjunction work [D01, D09]
def build_zero_test(bitsize: int) -> ReversibleBloq:
    _require_width(bitsize)
    builder = GateBuilder({'value': bitsize, 'flag': 1})
    bits = builder.bits['value']

    for bit in bits:
        builder.emit('X', bit)
    builder.controlled_x(bits, builder.bits['flag'][0])
    for bit in bits:
        builder.emit('X', bit)

    return builder.finish('Zero predicate')


@lru_cache(maxsize=64)
# Preserve unsigned a,b and XOR a<b into flag [D06]
def build_less_than(bitsize: int) -> ReversibleBloq:
    _require_width(bitsize)
    builder = GateBuilder({'a': bitsize, 'b': bitsize, 'flag': 1})
    logic = BooleanBuilder(builder)

    result = logic.less(builder.bits['a'], builder.bits['b'])
    logic.copy_outputs([([result], builder.bits['flag'])])

    return builder.finish('Unsigned comparison')


@lru_cache(maxsize=32)
# XOR inv(u) mod 2**bitsize into target for odd u; even u has result zero [D03]
def build_inverse_mod_power_of_two(bitsize: int) -> ReversibleBloq:
    _require_width(bitsize)
    builder = GateBuilder({'u': bitsize, 'target': bitsize})
    logic = BooleanBuilder(builder)
    u = builder.bits['u']

    inverse = [ONE] + [ZERO] * (bitsize - 1)
    for bit in range(1, bitsize):
        product = logic.multiply(u[:bit + 1], inverse[:bit + 1], bit + 1)
        inverse[bit] = product[bit]
    inverse = [logic.and_(u[0], bit) for bit in inverse]

    logic.copy_outputs([(inverse, builder.bits['target'])])
    return builder.finish('Inverse modulo a power of two')


@lru_cache(maxsize=32)
# Preserve inputs and XOR low target_bits of floor(n/d) into target [D11]
def build_quotient_xor(numerator_bits: int, denominator_bits: int, target_bits: int) -> ReversibleBloq:
    _require_width(numerator_bits, denominator_bits, target_bits)
    builder =GateBuilder({'numerator': numerator_bits, 'denominator': denominator_bits, 'target': target_bits})
    logic = BooleanBuilder(builder)

    quotient, _ = logic.divide(builder.bits['numerator'], builder.bits['denominator'])
    logic.copy_outputs([(extend(quotient, target_bits), builder.bits['target'])])

    return builder.finish('Unsigned quotient XOR')


@lru_cache(maxsize=32)
# Preserve x; XOR odd(x) and v2(x) into odd/exponent [D02]
def build_split_twos(input_bits: int, odd_bits: int) -> ReversibleBloq:
    _require_width(input_bits, odd_bits)
    exponent_bits = max(1, (input_bits - 1).bit_length())
    builder = GateBuilder({'x': input_bits, 'odd': odd_bits, 'exponent': exponent_bits})
    logic = BooleanBuilder(builder)
    x = builder.bits['x']

    odd, exponent = [ZERO] * odd_bits, [ZERO] * exponent_bits
    lower_zero = ONE
    for shift in range(input_bits):
        first = logic.and_(lower_zero, x[shift])
        for k in range(odd_bits):
            if k + shift < input_bits:
                odd[k] = logic.xor(odd[k], logic.and_(first, x[k + shift]))
        for k in range(exponent_bits):
            if shift >> k & 1:
                exponent[k] = logic.xor(exponent[k], first)
        lower_zero = logic.and_(lower_zero, logic.invert(x[shift]))

    logic.copy_outputs([(odd, builder.bits['odd']), (exponent, builder.bits['exponent'])])
    return builder.finish('Split powers of two')


@lru_cache(maxsize=32)
# XOR Jacobi(s/u)'s negative/zero flags, preserving signed s and unsigned u [D09]
def build_signed_jacobi(numerator_bits: int, denominator_bits: int) -> ReversibleBloq:
    _require_width(numerator_bits, denominator_bits)
    builder = GateBuilder({'s': numerator_bits, 'u': denominator_bits, 'negative': 1, 'zero': 1})
    logic = BooleanBuilder(builder)
    width = max(numerator_bits, denominator_bits)
    s, u = builder.bits['s'], builder.bits['u']

    magnitude = logic.select(s[-1], logic.subtract(constant(0, len(s)), s), s)
    a, b = extend(magnitude, width), extend(u, width)
    negative = logic.and_(s[-1], extend(b, 2)[1])

    for _ in range(2 * width + 1):
        active = logic.nonzero(a)
        swap = logic.and_(a[0], logic.less(a, b))
        smaller, larger = logic.select(swap, a, b), logic.select(swap, b, a)
        difference = logic.subtract(larger, smaller)
        next_a = logic.select(a[0], difference[1:] + [ZERO], a[1:] + [ZERO])
        next_b = logic.select(a[0], smaller, b)

        reciprocity = logic.and_(swap, logic.and_(extend(a, 2)[1], extend(b, 2)[1]))
        twos = logic.xor(extend(next_b, 3)[1], extend(next_b, 3)[2])
        negative = logic.xor(negative, logic.and_(active, logic.xor(reciprocity, twos)))
        a, b = logic.select(active, next_a, a), logic.select(active, next_b, b)

    gcd_not_one = logic.nonzero([logic.invert(b[0])] + b[1:])
    zero = logic.or_(gcd_not_one, logic.invert(u[0]))
    negative = logic.and_(negative, logic.invert(zero))
    logic.copy_outputs([([negative], builder.bits['negative']), ([zero], builder.bits['zero'])])

    return builder.finish('Signed Binary Jacobi flags')


# Reverse the real gate sequence with the same register contract [D10]
def invert_bloq(component: ReversibleBloq) -> ReversibleBloq:
    return component.adjoint()


# Compare elementary gates with a reference, inverse, and clean workspace [V01]
def verify_reversible_component(
    component: ReversibleBloq,
    reference: Callable[[dict[str, int]], dict[str, int]],
    basis_inputs: Iterable[dict[str, int]], *, atol: float = 1e-12,
) -> dict:
    if atol < 0:
        raise ValueError('Tolerance must be nonnegative')
    cases = list(basis_inputs)
    if not cases:
        raise ValueError('At least one basis input is required')
    if any(gate.kind == 'Z' for gate in component.gates):
        raise ValueError('Use phase-aware verification for phase oracles')

    outputs, phases = component.simulate_batch(cases)
    restored, inverse_phases = invert_bloq(component).simulate_batch(outputs)
    failures = []
    for index, (case, actual, back) in enumerate(zip(cases, outputs, restored)):
        expected = reference(dict(case))
        good = all(actual[name] == expected[name] for name, _ in component.registers)
        clean = actual.get('work', 0) == 0 and back.get('work', 0) == 0
        inverse = all(back[name] == case.get(name, 0) for name, _ in component.registers)
        if not (good and clean and inverse and phases[index] * inverse_phases[index] == 1):
            failures.append(dict(
                index=index,
                input=case,
                expected=expected,
                actual=actual,
                restored=back,
            ))

    return dict(
        passed=not failures, checked_cases=len(cases), failures=failures[:8],
        validation_backend='elementary_gate_bit_parallel', total_qubits=component.total_bits,
        work_qubits=component.work_bits, elementary_gates=component.gate_counts(),
        phase_free=all(gate.kind in ('X', 'CX', 'CCX') for gate in component.gates),
    )
