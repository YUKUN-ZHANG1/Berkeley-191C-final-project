"""Dependency scheduling and explicit, bounded nearest-neighbor line routing."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

from .counting import Operation


# Route operands to a contiguous segment with adjacent SWAPs, tracking layout [E01]
def route_line(operations: Iterable[Operation], total_qubits: int, *, restore_layout: bool = True, max_operations: int = 2_000_000):
    if total_qubits < 1 or max_operations < 1:
        raise ValueError('Routing limits must be positive')
    logical_to_physical = list(range(total_qubits))
    physical_to_logical = list(range(total_qubits))
    routed = []
    swaps = 0

    # Append a physical adjacent SWAP and keep both permutation maps consistent
    def swap_at(left: int) -> None:
        nonlocal swaps
        if len(routed) >= max_operations:
            raise ValueError('Line routing exceeds the operation budget')
        routed.append(Operation('SWAP', (left, left + 1)))
        a, b = physical_to_logical[left:left + 2]
        physical_to_logical[left:left + 2] = [b, a]
        logical_to_physical[a], logical_to_physical[b] = left + 1, left
        swaps += 1

    for op in operations:
        if max(op.wires) >= total_qubits:
            raise ValueError('Routing operand outside declared wires')
        if len(op.wires) > 1:
            start = min(logical_to_physical[wire] for wire in op.wires)
            for offset, wire in enumerate(op.wires):
                target = start + offset
                while logical_to_physical[wire] > target:
                    swap_at(logical_to_physical[wire] - 1)
        if len(routed) >= max_operations:
            raise ValueError('Line routing exceeds the operation budget')
        routed.append(Operation(op.kind, tuple(logical_to_physical[w] for w in op.wires), op.angle))

    if restore_layout:
        for logical in range(total_qubits):
            while logical_to_physical[logical] > logical:
                swap_at(logical_to_physical[logical] - 1)
    return routed, dict(routing_swaps=swaps, final_layout=logical_to_physical,
                        layout_restored=logical_to_physical == list(range(total_qubits)))


# ASAP schedule shared-wire dependencies under explicit unit/custom durations [E01]
def estimate_depth(operations: Iterable[Operation], total_qubits: int, *, connectivity: str = 'all_to_all',
                   durations: Mapping[str, int] | None = None, max_routing_operations: int = 2_000_000) -> dict:
    if total_qubits < 1 or connectivity not in ('all_to_all', 'line'):
        raise ValueError('Invalid width or connectivity')
    operations = list(operations)
    routing = dict(routing_swaps=0, final_layout=list(range(total_qubits)), layout_restored=True)
    if connectivity == 'line':
        operations, routing = route_line(operations, total_qubits, max_operations=max_routing_operations)
    durations = dict(durations or {})
    if any(not isinstance(value, int) or value < 1 for value in durations.values()):
        raise ValueError('Gate durations must be positive integers')
    available, t_layers = [0] * total_qubits, [0] * total_qubits

    for op in operations:
        if max(op.wires) >= total_qubits:
            raise ValueError('Scheduling operand outside declared wires')
        finish = max(available[w] for w in op.wires) + durations.get(op.kind, 1)
        t_finish = max(t_layers[w] for w in op.wires) + int(op.kind in ('T', 'Tdg'))
        for wire in op.wires:
            available[wire], t_layers[wire] = finish, t_finish
    complete = not any(op.kind in ('CP', 'CCX') for op in operations)

    return dict(
        logical_depth=max(available, default=0),
        scheduling='ASAP shared-wire dependencies; no commutation optimization.',
        connectivity=connectivity,
        durations=durations or {'all_operations': 1},
        scheduled_operation_count=len(operations),
        t_depth=max(t_layers, default=0) if complete else None,
        known_dependency_t_depth=max(t_layers, default=0),
        t_depth_complete=complete,
        routing_model=('Adjacent SWAP insertion and restored layout; native CCX requires three contiguous wires.'
            if connectivity == 'line' else 'Unrestricted logical connectivity; no routing SWAPs.'),
        **routing,
    )
