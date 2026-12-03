"""Concrete gate/space accounting with explicit unresolved rotation costs."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Operation:
    """One logical resource operation on ordered wire indices; CP angles are radians.
    [E01]
    """
    kind: str
    wires: tuple[int, ...]
    angle: float | None = None

    # Reject ambiguous gate arity, aliased wires, and missing rotation angles [E01]
    def __post_init__(self) -> None:
        import math
        arities = {'X': 1, 'Z': 1, 'H': 1, 'T': 1, 'Tdg': 1, 'CX': 2, 'CCX': 3, 'SWAP': 2, 'CP': 2}
        if self.kind not in arities or len(self.wires) != arities[self.kind]:
            raise ValueError('Unsupported resource operation or wrong arity')
        if (
            len(set(self.wires)) != len(self.wires)
            or any(not isinstance(w, int) or w < 0 for w in self.wires)
        ):
            raise ValueError('Resource operations require distinct nonnegative wires')
        if self.kind == 'CP' and (self.angle is None or not math.isfinite(self.angle)):
            raise ValueError('Controlled phase requires a finite angle')
        if self.kind != 'CP' and self.angle is not None:
            raise ValueError('Only CP operations carry a rotation angle')


# Read the actual elementary decomposition, including its uncomputation gates [E01]
def operations_from_bloq(component) -> list[Operation]:
    return [Operation(gate.kind, gate.wires) for gate in component.gates]


# Convert supported Cirq decompositions; reject opaque gates and measurement [E01]
def operations_from_cirq(circuit, *, qubit_order) -> list[Operation]:
    import math
    import cirq

    order = tuple(qubit_order)
    if not order or len(set(order)) != len(order):
        raise ValueError('Use a nonempty distinct qubit_order including all work wires')
    indices = {qubit: index for index, qubit in enumerate(order)}
    gates = {cirq.X: 'X', cirq.Z: 'Z', cirq.H: 'H', cirq.T: 'T', cirq.T** - 1: 'Tdg',
             cirq.CNOT: 'CX', cirq.TOFFOLI: 'CCX', cirq.SWAP: 'SWAP'}
    operations = cirq.decompose(
        circuit,
        keep=lambda op: op.gate in gates or isinstance(op.gate, cirq.CZPowGate),
    )
    result = []
    for op in operations:
        if any(qubit not in indices for qubit in op.qubits):
            raise ValueError('Decomposition uses a qubit missing from qubit_order')
        wires = tuple(indices[qubit] for qubit in op.qubits)
        if isinstance(op.gate, cirq.CZPowGate):
            if op.gate.global_shift != 0 or cirq.is_parameterized(op):
                raise ValueError('Resource conversion requires numeric, unshifted controlled phases')
            result.append(Operation('CP', wires, math.pi * float(op.gate.exponent)))
        else:
            result.append(Operation(gates[op.gate], wires))
    return result


# Lower Toffoli to exact 7T/6CX/2H and SWAP to 3CX when requested [E01]
def lower_operations(operations: Iterable[Operation], gate_basis: str = 'native') -> list[Operation]:
    if gate_basis not in ('native', 'clifford_t'):
        raise ValueError('gate_basis must be native or clifford_t')
    result = []
    for op in operations:
        if gate_basis == 'clifford_t' and op.kind == 'CCX':
            a, b, t = op.wires
            sequence = [
                ('H', (t,)), ('CX', (b, t)), ('Tdg', (t,)), ('CX', (a, t)),
                ('T', (t,)), ('CX', (b, t)), ('Tdg', (t,)), ('CX', (a, t)),
                ('T', (b,)), ('T', (t,)), ('H', (t,)), ('CX', (a, b)),
                ('T', (a,)), ('Tdg', (b,)), ('CX', (a, b)),
            ]
            result.extend(Operation(kind, wires) for kind, wires in sequence)
        elif gate_basis == 'clifford_t' and op.kind == 'SWAP':
            a, b = op.wires
            result.extend([Operation('CX', (a, b)), Operation('CX', (b, a)), Operation('CX', (a, b))])
        else:
            result.append(op)
    return result


# Count a specified decomposition; all declared wires remain live throughout [E01]
def count_gates(operations: Iterable[Operation], total_qubits: int, *, gate_basis: str = 'native') -> dict:
    if not isinstance(total_qubits, int) or total_qubits < 1:
        raise ValueError('total_qubits must be positive')
    original = list(operations)
    if any(max(op.wires) >= total_qubits for op in original):
        raise ValueError('Operation lies outside the declared qubit space')
    lowered = lower_operations(original, gate_basis)
    counts = dict(Counter(op.kind for op in lowered))
    unresolved = counts.get('CP', 0)
    complete = unresolved == 0 and counts.get('CCX', 0) == 0
    known_t = counts.get('T', 0) + counts.get('Tdg', 0)

    return dict(
        gate_basis=gate_basis,
        gate_counts=counts,
        gate_count=sum(counts.values()),
        declared_logical_qubits=total_qubits,
        peak_live_logical_qubits=total_qubits,
        space_model='All signature/work wires allocated for the entire circuit; no lifetime optimization.',
        t_count=known_t if complete else None,
        known_t_count=known_t,
        t_count_complete=complete,
        unresolved_rotation_count=unresolved,
        unresolved_costs=(['Arbitrary-angle CP Clifford+T synthesis and its precision.'] if unresolved else [])
            + (['Native Toffoli has not been lowered to Clifford+T.'] if counts.get('CCX', 0) else []),
        toffoli_decomposition='Exact ancilla-free 7T+6CX+2H when clifford_t is selected.',
        uncomputation_included=True,
    )


# Count a concrete arithmetic component without constructing a dense matrix [E01]
def count_component(component, *, gate_basis: str = 'native') -> dict:
    report = count_gates(operations_from_bloq(component), component.total_bits, gate_basis=gate_basis)
    report.update(component_name=component.name, data_qubits=component.data_bits, work_qubits=component.work_bits)
    return report
