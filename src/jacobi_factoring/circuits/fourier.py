"""Shared Cirq inverse QFT for simulation and concrete resource accounting."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from .import configure_quantum_caches

if TYPE_CHECKING:
    import cirq


# Decompose Cirq's inverse QFT into H, controlled phases, and order SWAPs [J04, S04]
def build_negative_qft(data_qubits: Sequence[cirq.Qid]) -> cirq.Circuit:
    configure_quantum_caches()
    import cirq

    if not data_qubits or len(set(data_qubits)) != len(data_qubits):
        raise ValueError('Data qubits must be nonempty and distinct')
    operation = cirq.qft(*data_qubits, inverse=True, without_reverse=False)
    return cirq.Circuit(cirq.decompose(
        operation,
        keep=lambda op: isinstance(op.gate, (cirq.HPowGate, cirq.CZPowGate, cirq.SwapPowGate)),
    ))
