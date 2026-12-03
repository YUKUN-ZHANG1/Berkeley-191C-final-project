"""Standard quantum Shor functional simulation using Cirq's arithmetic-gate pattern."""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import gcd
import random
from time import perf_counter

from ..circuits import configure_quantum_caches
configure_quantum_caches()
import cirq

from ..circuits.fourier import build_negative_qft
from ..postprocess import is_nontrivial_factor
from ._common import validate_workflow, finish_workflow


@lru_cache(maxsize=32768)
# Cache classical unitary-index evaluation only; never search for the period [S03]
def _modular_power(base: int, exponent: int, modulus: int) -> int:
    return pow(base, exponent, modulus)


class ModularExponentiation(cirq.ArithmeticGate):
    """Apply |y,e> -> |y*a**e mod N,e>, with identity for y>=N. This is an opaque
    functional gate, without elementary resource counts. [S03]
    """
    # Validate the finite registers and the public coprime base [S03]
    def __init__(self, target_bits: int, exponent_bits: int, base: int, modulus: int):
        if (
            min(target_bits, exponent_bits) < 1
            or modulus < 3
            or modulus >= 2**target_bits
            or not 1 < base < modulus
            or gcd(base, modulus) != 1
        ):
            raise ValueError('Invalid modular-exponentiation register or base')
        self.target_bits, self.exponent_bits, self.base, self.modulus = target_bits, exponent_bits, base, modulus

    # Expose only target and exponent as quantum registers; base/N stay classical [S03]
    def registers(self):
        return ([2] * self.target_bits, [2] * self.exponent_bits)

    # Preserve the fixed quantum-register contract when Cirq requests an adapter [S03]
    def with_registers(self, *registers):
        if tuple(tuple(r) for r in registers) != tuple(tuple(r) for r in self.registers()):
            raise ValueError('This small-instance gate uses fixed registers')
        return self

    # Evaluate the computational-basis permutation used by Cirq's unitary simulator [S03]
    def apply(self, target, exponent):
        value = (target * _modular_power(self.base, exponent, self.modulus)) % self.modulus if target < self.modulus else target
        return value, exponent


# Reconstruct and verify a candidate order, then use gcd(a**(r/2)+/-1,N) [S05]
def factor_from_frequency(y: int, M: int, base: int, N: int) -> tuple[int, int]:
    if not 0 <= y < M or M < 1 or N < 3 or not 1 < base < N or gcd(base, N) != 1:
        raise ValueError('Invalid measured frequency or coprime base')
    r = Fraction(y, M).limit_denominator(N).denominator
    if r % 2 or pow(base, r, N) != 1:
        return 0, r
    root = pow(base, r // 2, N)
    for value in (gcd(root - 1, N), gcd(root + 1, N)):
        if is_nontrivial_factor(value, N):
            return value, r
    return 0, r


# Simulate one quantum Shor attempt, conditional on the selected base [S01, S02, S03, S04, S05, R01]
def simulate_shor_algorithm(N: int, *, base: int | None = None, shots: int = 1024, seed: int = 191,
        preprocessing: bool = True, max_qubits: int = 20) -> dict:
    validate_workflow(N, shots, seed)
    if (
        (base is not None and (type(base) is not int or base < 2))
        or type(preprocessing) is not bool
    ):
        raise ValueError('Use an integer base>=2 and boolean preprocessing')
    started = perf_counter()
    metadata = dict(
        algorithm='shor',
        base=base,
        base_selection='seeded_uniform' if base is None else 'fixed',
        preprocessing=preprocessing,
        source='https://quantumai.google/cirq/experiments/shor',
        qft_mode='exact functional simulation',
        modular_exponentiation='opaque Cirq ArithmeticGate; no elementary decomposition',
        total_logical_qubits=None,
        decomposed_gate_count=None,
        logical_depth=None,
        scope='one standard quantum Shor attempt; quantum probabilities conditional on the selected base',
    )
    if preprocessing:
        import sympy
        classical_factor = 2 if N > 2 and N % 2 == 0 else 0
        if sympy.isprime(N):
            return finish_workflow(
                N,
                [dict(factor=0, probability=1.0)],
                shots,
                seed,
                **metadata,
                quantum_executed=False,
                logical_quantum_calls=0,
                simulation_qubits=0,
                exit_stage='classical_prime_input',
                worker_compute_seconds=perf_counter() - started,
            )
        power = sympy.perfect_power(N)
        if not classical_factor and power:
            classical_factor = int(power[0])
        if classical_factor:
            return finish_workflow(
                N,
                [dict(factor=classical_factor, probability=1.0)],
                shots,
                seed,
                **metadata,
                quantum_executed=False,
                logical_quantum_calls=0,
                simulation_qubits=0,
                exit_stage='classical_even_or_perfect_power',
                worker_compute_seconds=perf_counter() - started,
            )
    if base is None:
        base = random.Random(seed).randrange(2, N)
        metadata['base'] = base
    if not base < N:
        raise ValueError('Base must be smaller than N')
    divisor = gcd(base, N)
    if is_nontrivial_factor(divisor, N):
        return finish_workflow(
            N,
            [dict(factor=divisor, probability=1.0)],
            shots,
            seed,
            **metadata,
            quantum_executed=False,
            logical_quantum_calls=0,
            simulation_qubits=0,
            exit_stage='classical_gcd',
            worker_compute_seconds=perf_counter() - started,
        )

    n = N.bit_length()
    t = 2 * n
    if max_qubits < 1 or n + t > max_qubits:
        raise ValueError(f'Shor functional statevector needs {n+t} qubits, above {max_qubits}')
    import numpy as np
    exponent = cirq.LineQubit.range(t)
    target = cirq.LineQubit.range(t, t + n)
    circuit = cirq.Circuit(cirq.X(target[-1]), cirq.H.on_each(*exponent),
        ModularExponentiation(n, t, base, N).on(*target, *exponent))
    circuit += build_negative_qft(exponent)
    state = cirq.Simulator(dtype=np.complex128).simulate(circuit, qubit_order=[*exponent, *target]).final_state_vector
    probabilities = np.sum(np.abs(state.reshape(2**t, 2**n))**2, axis=1).tolist()
    outcomes = []
    for y, p in enumerate(probabilities):
        factor, r = factor_from_frequency(y, 2**t, base, N)
        outcomes.append(dict(y=y, candidate_order=r, factor=factor, probability=p))
    return finish_workflow(
        N,
        outcomes,
        shots,
        seed,
        **metadata,
        quantum_executed=True,
        logical_quantum_calls=shots,
        simulation_backend='Cirq statevector with opaque arithmetic',
        simulation_qubits=n + t,
        exponent_qubits=t,
        target_qubits=n,
        ell=t,
        M=2**t,
        exit_stage='quantum_order_finding',
        worker_compute_seconds=perf_counter() - started,
    )
