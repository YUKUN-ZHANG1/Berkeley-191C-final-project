"""Elementary reversible gates, Qualtran/Cirq adapters, and bit-parallel simulation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from qualtran import Bloq, BloqBuilder, QUInt, Register, Signature
from qualtran.bloqs.basic_gates import CNOT, Toffoli, XGate, ZGate

# Boolean constants use negative sentinels, never physical wire indices [D00]
ZERO, ONE = -1, -2


@dataclass(frozen=True, slots=True)
class Gate:
    """One self-adjoint elementary operation on explicit physical wire indices. [D00]"""

    kind: str
    wires: tuple[int, ...]


@dataclass(frozen=True)
class ReversibleBloq(Bloq):
    """A concrete gate decomposition with unsigned, fixed-width register contracts.
    [D00]
    """

    name: str
    registers: tuple[tuple[str, int], ...]
    gates: tuple[Gate, ...]
    work_bits: int = 0

    @cached_property
    # Expose every input/output register and all internal work as THRU wires [D00]
    def signature(self) -> Signature:
        widths = self.registers + ((('work', self.work_bits),) if self.work_bits else ())
        return Signature([Register(name, QUInt(width)) for name, width in widths])

    @property
    # Count named register bits, excluding internal workspace [D00]
    def data_bits(self) -> int:
        return sum(width for _, width in self.registers)

    @property
    # Count all logical wires, including work that must return to zero [D00]
    def total_bits(self) -> int:
        return self.data_bits + self.work_bits

    # Reverse the elementary gate order; every supported gate is self-adjoint [D00]
    def adjoint(self) -> ReversibleBloq:
        return ReversibleBloq(
            self.name + ' inverse', self.registers, tuple(reversed(self.gates)), self.work_bits,
        )

    # Execute X/CX/CCX/Z on basis bit planes, returning registers and phases This is not a general statevector simulator [D00]
    def simulate_batch(self, cases: Sequence[Mapping[str, int]]) -> tuple[list[dict], list[int]]:
        count = len(cases)
        full = (1 << count) - 1
        planes = [0] * self.total_bits
        widths = self.registers + ((('work', self.work_bits),) if self.work_bits else ())
        names = {name for name, _ in widths}
        if any(set(case) - names for case in cases):
            raise ValueError('A basis case contains an unknown register name')

        offset = 0
        for name, width in widths:
            for case_index, case in enumerate(cases):
                value = case.get(name, 0)
                if not isinstance(value, int) or not 0 <= value < 2**width:
                    raise ValueError(f'{name} must be an unsigned {width}-bit integer')
                for bit in range(width):
                    if value >> (width - 1 - bit) & 1:
                        planes[offset + bit] |= 1 << case_index
            offset += width

        negative = 0
        for gate in self.gates:
            wires = gate.wires
            if gate.kind == 'X':
                planes[wires[0]] ^= full
            elif gate.kind == 'CX':
                planes[wires[1]] ^= planes[wires[0]]
            elif gate.kind == 'CCX':
                planes[wires[2]] ^= planes[wires[0]] & planes[wires[1]]
            elif gate.kind == 'Z':
                negative ^= planes[wires[0]]
            else:
                raise ValueError(f'Unsupported elementary gate: {gate.kind}')

        outputs = [dict() for _ in cases]
        offset = 0
        for name, width in widths:
            for case_index, row in enumerate(outputs):
                row[name] = sum(
                    ((planes[offset + bit] >> case_index) & 1) << (width - 1 - bit)
                    for bit in range(width)
                )
            offset += width
        return outputs, [-1 if negative >> k & 1 else 1 for k in range(count)]

    # Support Qualtran classical simulation only for phase-free permutations [D00]
    def on_classical_vals(self, **vals) -> dict:
        if any(gate.kind == 'Z' for gate in self.gates):
            raise ValueError('A phase oracle needs phase-aware simulation, not classical values')
        outputs, _ = self.simulate_batch([vals])
        return outputs[0]

    # Create a real Qualtran decomposition into atomic X/CNOT/Toffoli/Z bloqs [D00]
    def build_composite_bloq(self, bb: BloqBuilder, **soqs):
        wires = []
        for register in self.signature:
            wires.extend(bb.split(soqs[register.name]))

        for gate in self.gates:
            ids = gate.wires
            if gate.kind in ('X', 'Z'):
                operation = XGate() if gate.kind == 'X' else ZGate()
                wires[ids[0]] = bb.add(operation, q=wires[ids[0]])
            elif gate.kind == 'CX':
                wires[ids[0]], wires[ids[1]] = bb.add(
                    CNOT(), ctrl=wires[ids[0]], target=wires[ids[1]],
                )
            else:
                controls, target = bb.add(
                    Toffoli(), ctrl=np.array([wires[ids[0]], wires[ids[1]]]),
                    target=wires[ids[2]],
                )
                wires[ids[0]], wires[ids[1]] = controls
                wires[ids[2]] = target

        outputs = {}
        offset = 0
        for register in self.signature:
            width = int(register.dtype.num_qubits)
            outputs[register.name] = bb.join(
                np.array(wires[offset:offset + width]), dtype=register.dtype,
            )
            offset += width
        return outputs

    # Bind the same elementary gates to explicitly ordered Cirq qubits [D00]
    def to_cirq(self, registers: Mapping[str, Sequence]) -> object:
        import cirq

        wires = []
        for register in self.signature:
            bound = tuple(np.asarray(registers[register.name], dtype=object).flat)
            if len(bound) != register.dtype.num_qubits:
                raise ValueError(f'Wrong width for register {register.name}')
            wires.extend(bound)
        if len(set(wires)) != len(wires):
            raise ValueError('Distinct logical wires must bind to distinct qubits')

        operations = []
        factories = {'X': cirq.X, 'CX': cirq.CNOT, 'CCX': cirq.TOFFOLI, 'Z': cirq.Z}
        for gate in self.gates:
            operations.append(factories[gate.kind](*(wires[index] for index in gate.wires)))
        return cirq.Circuit(operations)

    # Expose Qualtran's Cirq interoperability without hiding a dense unitary [D00]
    def as_cirq_op(self, qubit_manager, **cirq_quregs):
        import cirq

        circuit = self.to_cirq(cirq_quregs)
        return cirq.CircuitOperation(cirq.FrozenCircuit(circuit)), cirq_quregs

    # Count stored elementary operations; Fourier/rotation costs are separate [D00]
    def gate_counts(self) -> dict[str, int]:
        return dict(Counter(gate.kind for gate in self.gates))


class GateBuilder:
    """Assemble elementary gates, with explicit public wires and reusable clean work.
    [D00]
    """

    # Allocate public registers; the arithmetic view of each is LSB first [D00]
    def __init__(self, registers: Mapping[str, int]):
        self.registers = tuple(registers.items())
        if not registers or 'work' in registers or any(
            not isinstance(width, int) or width < 1 for width in registers.values()
        ):
            raise ValueError('Declare positive public widths and reserve the name work')
        self.bits = {}
        offset = 0
        for name, width in self.registers:
            self.bits[name] = list(reversed(range(offset, offset + width)))
            offset += width
        self.public_bits = offset
        self.next_wire = offset
        self.gates = []
        self.scratch = []

    # Reserve zero-initialized work wires, which must be explicitly uncomputed [D00]
    def allocate(self, width: int) -> list[int]:
        if width < 0 or self.next_wire + width > 1_000_000:
            raise ValueError('Circuit workspace exceeds the baseline construction limit')
        wires = list(range(self.next_wire, self.next_wire + width))
        self.next_wire += width
        return wires

    # Append a supported elementary operation, rejecting aliased gate operands [D00]
    def emit(self, kind: str, *wires: int) -> None:
        arity = {'X': 1, 'CX': 2, 'CCX': 3, 'Z': 1}
        if kind not in arity or len(wires) != arity[kind]:
            raise ValueError('Unsupported gate or wrong number of operands')
        if any(not isinstance(wire, int) or not 0 <= wire < self.next_wire for wire in wires):
            raise ValueError('Gate wire index is outside the declared circuit')
        if len(set(wires)) != len(wires):
            raise ValueError('An elementary gate cannot alias its operands')
        self.gates.append(Gate(kind, tuple(wires)))

    # XOR a Boolean value into a physical target, folding literal constants [D00]
    def xor_into(self, source: int, target: int) -> None:
        if source == ONE:
            self.emit('X', target)
        elif source != ZERO:
            self.emit('CX', source, target)

    # Decompose multi-control X through a clean Toffoli conjunction chain [D00]
    def controlled_x(self, controls: Sequence[int], target: int) -> None:
        controls = list(dict.fromkeys(controls))
        if target in controls:
            raise ValueError('The target cannot be a control')
        if len(controls) <= 2:
            self.emit(['X', 'CX', 'CCX'][len(controls)], *controls, target)
            return

        needed = len(controls) - 2
        while len(self.scratch) < needed:
            self.scratch.extend(self.allocate(1))
        chain = self.scratch[:needed]
        start = len(self.gates)
        self.emit('CCX', controls[0], controls[1], chain[0])
        for index in range(1, needed):
            self.emit('CCX', chain[index - 1], controls[index + 1], chain[index])
        compute = self.gates[start:].copy()
        self.emit('CCX', chain[-1], controls[-1], target)
        self.gates.extend(reversed(compute))

    # Swap two wires using three CNOTs [D00]
    def swap(self, left: int, right: int) -> None:
        if left != right:
            self.emit('CX', left, right)
            self.emit('CX', right, left)
            self.emit('CX', left, right)

    # Embed an already decomposed component, reusing its clean work bank [D00]
    def append(self, component: ReversibleBloq, **bindings) -> None:
        mapping = []
        for name, width in component.registers:
            bound = list(bindings[name])
            if len(bound) != width:
                raise ValueError(f'Wrong binding width for {name}')
            mapping.extend(reversed(bound))
        if len(set(mapping)) != len(mapping):
            raise ValueError('Component registers cannot overlap')

        while len(self.scratch) < component.work_bits:
            self.scratch.extend(self.allocate(component.work_bits - len(self.scratch)))
        mapping.extend(self.scratch[:component.work_bits])
        for gate in component.gates:
            self.emit(gate.kind, *(mapping[index] for index in gate.wires))

    # Freeze the actual gate sequence and its derived workspace width [D00]
    def finish(self, name: str) -> ReversibleBloq:
        return ReversibleBloq(
            name, self.registers, tuple(self.gates), self.next_wire - self.public_bits,
        )


class BooleanBuilder:
    """Compile Boolean expressions into fresh Toffoli/CNOT work wires. [D00]"""

    # Start a reversible expression region within an existing gate program [D00]
    def __init__(self, builder: GateBuilder):
        self.builder = builder
        self.start = len(builder.gates)

    # Compute XOR into a fresh wire, simplifying equal/constant operands [D00]
    def xor(self, a: int, b: int) -> int:
        if a == ZERO:
            return b
        if b == ZERO:
            return a
        if a == b:
            return ZERO
        target = self.builder.allocate(1)[0]
        self.builder.xor_into(a, target)
        self.builder.xor_into(b, target)
        return target

    # Return the Boolean complement without changing the source wire [D00]
    def invert(self, bit: int) -> int:
        if bit == ZERO:
            return ONE
        if bit == ONE:
            return ZERO
        return self.xor(bit, ONE)

    # Compute AND with one Toffoli, folding constants and equal inputs [D00]
    def and_(self, a: int, b: int) -> int:
        if ZERO in (a, b):
            return ZERO
        if a == ONE:
            return b
        if b == ONE or a == b:
            return a
        target = self.builder.allocate(1)[0]
        self.builder.emit('CCX', a, b, target)
        return target

    # Compute inclusive OR from XOR and AND [D00]
    def or_(self, a: int, b: int) -> int:
        return self.xor(self.xor(a, b), self.and_(a, b))

    # Select one bit coherently: no XOR (selector AND (yes XOR no)) [D00]
    def mux(self, selector: int, yes: int, no: int) -> int:
        if yes == no:
            return yes
        return self.xor(no, self.and_(selector, self.xor(yes, no)))

    # Apply a selector to two equally sized LSB-first bit vectors [D00]
    def select(self, selector: int, yes: Sequence[int], no: Sequence[int]) -> list[int]:
        if len(yes) != len(no):
            raise ValueError('Selection operands must have equal width')
        return [self.mux(selector, a, b) for a, b in zip(yes, no)]

    # Reduce a bit vector to its nonzero predicate [D00]
    def nonzero(self, bits: Sequence[int]) -> int:
        result = ZERO
        for bit in bits:
            result = self.or_(result, bit)
        return result

    # Compute low bits of a+b+carry with a reversible full-adder network [D00]
    def add(self, a: Sequence[int], b: Sequence[int], carry: int = ZERO) -> list[int]:
        if len(a) != len(b):
            raise ValueError('Adder operands must have equal width')
        result = []
        for left, right in zip(a, b):
            partial = self.xor(left, right)
            result.append(self.xor(partial, carry))
            carry = self.xor(self.and_(left, right), self.and_(partial, carry))
        return result

    # Compute a-b modulo the declared bit width using two's complement [D00]
    def subtract(self, a: Sequence[int], b: Sequence[int]) -> list[int]:
        return self.add(a, [self.invert(bit) for bit in b], ONE)

    # Compute unsigned a<b with a least-to-most-significant borrow recurrence [D00]
    def less(self, a: Sequence[int], b: Sequence[int]) -> int:
        if len(a) != len(b):
            raise ValueError('Comparison operands must have equal width')
        borrow = ZERO
        for left, right in zip(a, b):
            borrow = self.or_(
                self.and_(self.invert(left), right),
                self.and_(self.invert(self.xor(left, right)), borrow),
            )
        return borrow

    # Compute a schoolbook product, retaining exactly width low bits [D00]
    def multiply(self, a: Sequence[int], b: Sequence[int], width: int) -> list[int]:
        result = [ZERO] * width
        for shift, right in enumerate(b):
            partial = [ZERO] * width
            for index, left in enumerate(a):
                if shift + index < width:
                    partial[shift + index] = self.and_(left, right)
            result = self.add(result, partial)
        return result

    # Compute unsigned quotient/remainder through fixed-round restoring division [D00]
    def divide(self, numerator: Sequence[int], denominator: Sequence[int]):
        width = max(len(numerator), len(denominator)) + 1
        divisor = extend(denominator, width)
        remainder = [ZERO] * width
        quotient = [ZERO] * len(numerator)

        for index in reversed(range(len(numerator))):
            remainder = [numerator[index]] + remainder[:-1]
            take = self.invert(self.less(remainder, divisor))
            remainder = self.select(take, self.subtract(remainder, divisor), remainder)
            quotient[index] = take

        valid = self.nonzero(denominator)
        quotient = [self.and_(valid, bit) for bit in quotient]
        remainder = [self.and_(valid, bit) for bit in remainder]
        return quotient, remainder

    # Copy expression bits into XOR targets, then reverse the entire expression region [D00]
    def copy_outputs(self, outputs: Sequence[tuple[Sequence[int], Sequence[int]]]) -> None:
        computation = self.builder.gates[self.start:].copy()
        for values, targets in outputs:
            if len(values) != len(targets):
                raise ValueError('Output expression and target widths differ')
            for value, target in zip(values, targets):
                self.builder.xor_into(value, target)
        self.builder.gates.extend(reversed(computation))


# Encode an integer's low bits as LSB-first Boolean literals [D00]
def constant(value: int, width: int) -> list[int]:
    return [ONE if value >> index & 1 else ZERO for index in range(width)]


# Zero-extend or explicitly truncate an unsigned expression to width bits [D00]
def extend(bits: Sequence[int], width: int) -> list[int]:
    return list(bits[:width]) + [ZERO] * max(0, width - len(bits))
