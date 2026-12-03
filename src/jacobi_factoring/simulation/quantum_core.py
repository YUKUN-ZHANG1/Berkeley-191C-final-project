"""Gate-based small quantum core and independent comparisons against group B."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from time import perf_counter
from typing import TYPE_CHECKING, Literal

from ..circuits import configure_quantum_caches
from ..circuits.fourier import build_negative_qft
from ..conventions import FOURIER_SIGN, register_size
from ..oracle import generate_phase_table
from .fourier import fourier_distribution, probabilities_from_amplitudes

if TYPE_CHECKING:
    import cirq


# Validate public experiment parameters without receiving any true factors [B01]
def _validate_core(N: int, bound: int, zero_phase: int, oracle_mode: str,
                   streaming_mode: str = 'baseline') -> tuple[int, int]:
    if not isinstance(N, int) or N <= 0 or N % 2 == 0:
        raise ValueError('N must be positive and odd')
    if zero_phase not in (-1, 1) or oracle_mode not in ('reference', 'arithmetic'):
        raise ValueError('Use a +/-1 zero phase and reference/arithmetic oracle mode')
    if (
        streaming_mode not in ('baseline', 'paper')
        or (streaming_mode == 'paper' and oracle_mode != 'arithmetic')
    ):
        raise ValueError('Paper streaming requires the arithmetic oracle')
    return register_size(bound)


# Allocate named Cirq registers in stable, most-significant-first order [D00]
def allocate_registers(register_widths: Mapping[str, int]) -> dict[str, tuple[cirq.Qid, ...]]:
    configure_quantum_caches()
    import cirq

    if (
        not register_widths
        or any(not isinstance(width, int) or width < 1 for width in register_widths.values())
    ):
        raise ValueError('Register widths must be positive integers')
    if any(not isinstance(name, str) or not name for name in register_widths):
        raise ValueError('Register names must be nonempty strings')

    return {
        name: tuple(cirq.NamedQubit(f'{name}[{bit:06d}]') for bit in range(width))
        for name, width in register_widths.items()
    }


# Prepare the data register from zero with one real Hadamard per qubit [J02]
def build_uniform_preparation(data_qubits: Sequence[cirq.Qid]) -> cirq.Circuit:
    import cirq

    if not data_qubits or len(set(data_qubits)) != len(data_qubits):
        raise ValueError('Data qubits must be nonempty and distinct')
    return cirq.Circuit(cirq.H.on_each(*data_qubits))


# Build the explicitly table-backed reference oracle, not D's arithmetic cost [A01]
def build_reference_phase_oracle(N: int, bound: int, data_qubits: Sequence[cirq.Qid], *, zero_phase: int = 1) -> cirq.Circuit:
    import cirq
    import numpy as np

    ell, M = _validate_core(N, bound, zero_phase, 'reference')
    if len(data_qubits) != ell or M > 65536:
        raise ValueError('Wrong data width or reference table exceeds the small-core limit')
    phases, _ = generate_phase_table(N, bound, zero_phase)

    angles = [0.0 if phase == 1 else float(np.pi) for phase in phases]
    return cirq.Circuit(cirq.DiagonalGate(angles).on(*data_qubits))


# Assemble H -> selected oracle -> negative QFT; expose every work qubit [J03, J04]
def build_quantum_core(
    N: int, bound: int, *, oracle_mode: Literal['reference', 'arithmetic'] = 'reference',
    zero_phase: int = 1, block_bits: int | None = None, streaming_mode: str = 'baseline',
) -> tuple[cirq.Circuit, dict[str, tuple[cirq.Qid, ...]]]:
    import cirq

    ell, _ = _validate_core(N, bound, zero_phase, oracle_mode, streaming_mode)
    if oracle_mode == 'arithmetic':
        from ..circuits.jacobi import build_jacobi_phase_oracle
        oracle = build_jacobi_phase_oracle(
            N,
            bound,
            zero_phase=zero_phase,
            block_bits=block_bits,
            streaming_mode=streaming_mode,
        )
        widths = dict(oracle.registers)
        if oracle.work_bits:
            widths['work'] = oracle.work_bits
    else:
        widths = {'label': ell}
    registers = allocate_registers(widths)

    circuit = cirq.Circuit(build_uniform_preparation(registers['label']))
    if oracle_mode == 'reference':
        circuit += build_reference_phase_oracle(N, bound, registers['label'], zero_phase=zero_phase)
    else:
        circuit += oracle.to_cirq(registers)
    circuit += build_negative_qft(registers['label'])
    return circuit, registers


# Simulate the chosen oracle and negative QFT, rejecting dirty workspace without renormalization [J03, J04]
def simulate_quantum_core(
    N: int, bound: int, *, oracle_mode: Literal['reference', 'arithmetic'] = 'reference',
    zero_phase: int = 1, block_bits: int | None = None, max_qubits: int = 20,
    simulation_backend: Literal['statevector', 'basis_batch'] = 'statevector',
    max_branches: int = 4096,
    streaming_mode: str = 'baseline',
) -> dict:
    configure_quantum_caches()
    import cirq
    import numpy as np

    start = perf_counter()
    ell, M = _validate_core(N, bound, zero_phase, oracle_mode, streaming_mode)
    if (
        max_qubits < 1
        or ell > max_qubits
        or simulation_backend not in ('statevector', 'basis_batch')
    ):
        raise ValueError('Invalid simulation backend or data register exceeds max_qubits')
    if simulation_backend == 'basis_batch' and oracle_mode != 'arithmetic':
        raise ValueError('basis_batch is specialized for the arithmetic oracle')

    if simulation_backend == 'basis_batch' and M > max_branches:
        raise ValueError('Basis-branch count exceeds max_branches before circuit construction')

    oracle = None
    if oracle_mode == 'arithmetic':
        from ..circuits.jacobi import build_jacobi_phase_oracle
        oracle = build_jacobi_phase_oracle(
            N,
            bound,
            zero_phase=zero_phase,
            block_bits=block_bits,
            streaming_mode=streaming_mode,
        )
    total_qubits = oracle.total_bits if oracle is not None else ell

    if simulation_backend == 'statevector':
        if total_qubits > max_qubits:
            raise ValueError(
                f'Dense simulation needs {total_qubits} total qubits, above {max_qubits}. '
                'Use simulation_backend="basis_batch" for the decomposed arithmetic oracle.'
            )
        circuit, registers = build_quantum_core(
            N,
            bound,
            oracle_mode=oracle_mode,
            zero_phase=zero_phase,
            block_bits=block_bits,
            streaming_mode=streaming_mode,
        )
        order = [qubit for register in registers.values() for qubit in register]
        joint = cirq.Simulator(dtype=np.complex128).simulate(circuit, qubit_order=order).final_state_vector
        joint = joint.reshape(M, 2**(total_qubits - ell))
        ancilla_probability = float(np.sum(np.abs(joint[:, 0])**2))
        leakage = float(np.sum(np.abs(joint[:, 1:])**2))
        if leakage > 1e-12:
            raise ArithmeticError(f'Arithmetic workspace was not cleaned: leaked mass {leakage}')
        amplitudes = joint[:, 0].tolist()
        dense_qubits = total_qubits
    else:
        plane_budget = total_qubits * ((M + 7) // 8 + 32)
        if M > max_branches or plane_budget > 512 * 1024**2:
            raise ValueError('Basis-branch count or estimated bit-plane memory exceeds the limit')
        cases = [{'label': label} for label in range(M)]
        outputs, phases = oracle.simulate_batch(cases)
        if any(row['label'] != label or row.get('work', 0) != 0 for label, row in enumerate(outputs)):
            raise ArithmeticError('Oracle changed a label or left a nonzero work branch')

        registers = allocate_registers({'label': ell})
        order = registers['label']
        simulator = cirq.Simulator(dtype=np.complex128)
        prepared = simulator.simulate(build_uniform_preparation(order), qubit_order=order).final_state_vector
        after_oracle = prepared * np.array(phases)
        amplitudes = simulator.simulate(
            build_negative_qft(order), initial_state=after_oracle, qubit_order=order,
        ).final_state_vector.tolist()
        ancilla_probability, leakage, dense_qubits = 1.0, 0.0, ell

    probabilities = probabilities_from_amplitudes(amplitudes)
    total = sum(probabilities)
    return dict(
        N=N,
        B_max=bound,
        zero_phase=zero_phase,
        ell=ell,
        M=M,
        oracle_mode=oracle_mode,
        simulation_backend=simulation_backend,
        streaming_mode=streaming_mode,
        fourier_sign=FOURIER_SIGN,
        input_encoding='label zero represents positive M',
        precision='complex128',
        total_qubits=total_qubits,
        work_qubits=total_qubits - ell,
        dense_statevector_qubits=dense_qubits,
        register_order={name: [str(qubit) for qubit in register] for name, register in registers.items()},
        arithmetic_work_order='after label, MSB first; bit-parallel when basis_batch is selected',
        amplitudes=amplitudes,
        probabilities=probabilities,
        total_probability=total,
        normalization_error=abs(total - 1),
        ancilla_zero_probability=ancilla_probability,
        ancilla_leakage_probability=leakage,
        elementary_oracle_gates=oracle.gate_counts() if oracle is not None else None,
        simulation_seconds=perf_counter() - start,
    )


# Compare raw complex amplitudes, probabilities, normalization, and clean work [V01]
def compare_quantum_core_to_reference(
    N: int, bound: int, *, oracle_mode: Literal['reference', 'arithmetic'] = 'reference',
    zero_phase: int = 1, block_bits: int | None = None,
    reference_backend: Literal['dft', 'fft'] = 'dft', atol: float = 1e-12,
    max_qubits: int = 20, simulation_backend: Literal['statevector', 'basis_batch'] = 'statevector',
    max_branches: int = 4096,
    streaming_mode: str = 'baseline',
) -> dict:
    import cmath
    import math

    if not math.isfinite(atol) or atol < 0:
        raise ValueError('atol must be finite and nonnegative')
    observed = simulate_quantum_core(
        N,
        bound,
        oracle_mode=oracle_mode,
        zero_phase=zero_phase,
        block_bits=block_bits,
        max_qubits=max_qubits,
        simulation_backend=simulation_backend,
        max_branches=max_branches,
        streaming_mode=streaming_mode,
    )
    phases, _ = generate_phase_table(N, bound, zero_phase)
    expected = fourier_distribution(phases, backend=reference_backend)

    amplitude_error = max(abs(a - b) for a, b in zip(observed['amplitudes'], expected.amplitudes))
    probability_error = max(abs(a - b) for a, b in zip(observed['probabilities'], expected.probabilities))
    overlap = sum(a.conjugate() * b for a, b in zip(expected.amplitudes, observed['amplitudes']))
    passed = max(
        amplitude_error,
        probability_error,
        observed['normalization_error'],
        observed['ancilla_leakage_probability'],
    ) <= atol
    metadata = {key: value for key, value in observed.items() if key not in ('amplitudes', 'probabilities')}
    return dict(
        **metadata, reference_backend=reference_backend, absolute_tolerance=atol,
        max_amplitude_difference=amplitude_error, max_probability_difference=probability_error,
        global_phase_offset_radians=cmath.phase(overlap), checks_passed=passed,
    )
