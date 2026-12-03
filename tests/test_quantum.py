"""Independent arithmetic, elementary-gate, and coherent-core checks for C/D."""
import importlib.util
import itertools
import json
import random
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
HAS_QUANTUM = all(importlib.util.find_spec(name) is not None for name in ['numpy', 'cirq', 'qualtran'])
if HAS_QUANTUM:
    from jacobi_factoring.circuits import configure_quantum_caches
    configure_quantum_caches()
    import cirq
    import numpy as np
    from jacobi_factoring.circuits._gates import GateBuilder
    from jacobi_factoring.circuits.arithmetic import (
        build_modular_add, build_modular_subtract, build_multiply_accumulate,
        build_zero_test, build_less_than, build_inverse_mod_power_of_two,
        build_quotient_xor, build_split_twos, build_signed_jacobi,
        invert_bloq, verify_reversible_component,
    )
    from jacobi_factoring.circuits.streaming import (
        build_streaming_round, build_streaming_reduction,
        verify_streaming_round, verify_streaming_reduction,
    )
    from jacobi_factoring.circuits.jacobi import (
        plan_jacobi_registers, build_positive_input_lift, build_reciprocity_parity,
        build_jacobi_compute, build_jacobi_phase_oracle,
    )
    from jacobi_factoring.conventions import register_size
    from jacobi_factoring.number_theory import jacobi
    from jacobi_factoring.oracle import generate_phase_table
    from jacobi_factoring.streaming import stream_trace
    from jacobi_factoring.simulation.quantum_core import (
        allocate_registers, build_uniform_preparation, build_reference_phase_oracle,
        build_negative_qft, build_quantum_core, simulate_quantum_core,
        compare_quantum_core_to_reference,
    )


# Trial factorization/Euler criterion, independent of the binary gate algorithm
def independent_jacobi(a, n):
    result = 1
    p = 3
    while n > 1:
        if p * p > n:
            p = n
        while n % p == 0:
            residue = pow(a % p, (p - 1) // 2, p)
            result *= -1 if residue == p - 1 else residue
            n //= p
        p += 2
    return result


@unittest.skipUnless(HAS_QUANTUM, 'Use .venv with requirements-quantum.txt')
class ArithmeticTests(unittest.TestCase):
    def check_component(self, component, cases, reference):
        report = verify_reversible_component(component, reference, cases)
        self.assertTrue(report['passed'], report['failures'])
        self.assertTrue(report['phase_free'])

    def test_modular_add_and_subtract_exhaustively(self):
        for m in range(1, 5):
            B = 2**m
            cases = [dict(a=a, b=b) for a in range(B) for b in range(B)]
            for component, sign in [(build_modular_add(m), 1), (build_modular_subtract(m), -1)]:
                self.check_component(component, cases, lambda r: dict(r, b=(r['b'] + sign * r['a']) % B))

    def test_schoolbook_multiply_accumulate_with_target_and_overflow(self):
        for m in range(1, 4):
            for target_bits in [1, m, 2 * m]:
                mask = 2**target_bits - 1
                targets = sorted({0, 1, mask})
                cases = [dict(a=a, b=b, target=t) for a in range(2**m) for b in range(2**m) for t in targets]
                self.check_component(
                    build_multiply_accumulate(m, target_bits), cases,
                    lambda r: dict(r, target=(r['target'] + r['a'] * r['b']) & mask),
                )

    def test_zero_and_less_than_xor_existing_flags(self):
        for m in range(1, 5):
            B = 2**m
            cases = [dict(value=value, flag=flag) for value in range(B) for flag in [0, 1]]
            self.check_component(build_zero_test(m), cases, lambda r: dict(r, flag=r['flag'] ^ int(r['value'] == 0)))
            cases = [dict(a=a, b=b, flag=f) for a in range(B) for b in range(B) for f in [0, 1]]
            self.check_component(build_less_than(m), cases, lambda r: dict(r, flag=r['flag'] ^ int(r['a'] < r['b'])))

    def test_inverse_all_odd_and_even_inputs(self):
        for m in range(1, 6):
            B = 2**m
            cases = [dict(u=u, target=t) for u in range(B) for t in [0, B - 1]]
            self.check_component(
                build_inverse_mod_power_of_two(m), cases,
                lambda r: dict(r, target=r['target'] ^ (pow(r['u'], -1, B) if r['u'] % 2 else 0)),
            )

    def test_unsigned_division_zero_denominator_and_truncation(self):
        for n_bits, d_bits, target_bits in [(1, 1, 1), (3, 2, 1), (4, 3, 4), (5, 2, 3)]:
            mask = 2**target_bits - 1
            cases = [dict(numerator=n, denominator=d, target=t)
                     for n in range(2**n_bits) for d in range(2**d_bits) for t in [0, mask]]
            self.check_component(
                build_quotient_xor(n_bits, d_bits, target_bits), cases,
                lambda r: dict(r, target=r['target'] ^ ((r['numerator'] // r['denominator']) & mask if r['denominator'] else 0)),
            )

    def test_split_twos_including_zero_and_truncated_odd_part(self):
        for width in range(1, 6):
            odd_bits = max(1, width - 1)
            t_bits = max(1, (width - 1).bit_length())
            cases = [dict(x=x, odd=2**odd_bits - 1, exponent=2**t_bits - 1) for x in range(2**width)]

            def reference(row):
                odd, exponent = row['x'], 0
                while odd and odd % 2 == 0:
                    odd //= 2
                    exponent += 1
                return dict(row, odd=row['odd'] ^ (odd % 2**odd_bits), exponent=row['exponent'] ^ exponent)

            self.check_component(build_split_twos(width, odd_bits), cases, reference)

    def test_signed_jacobi_against_factorization_all_small_inputs(self):
        for s_bits, u_bits in [(1, 1), (2, 2), (3, 3), (4, 3), (5, 4)]:
            cases = [dict(s=s, u=u, negative=f, zero=f)
                     for s in range(2**s_bits) for u in range(2**u_bits) for f in [0, 1]]

            def reference(row):
                signed = row['s'] if row['s'] < 2**(s_bits - 1) else row['s'] - 2**s_bits
                value = independent_jacobi(signed, row['u']) if row['u'] % 2 else 0
                return dict(row, negative=row['negative'] ^ int(value < 0), zero=row['zero'] ^ int(value == 0))

            self.check_component(build_signed_jacobi(s_bits, u_bits), cases, reference)

    def test_qualtran_decomposition_matches_elementary_execution(self):
        for component, case in [
            (build_modular_add(2), dict(a=3, b=2)),
            (build_zero_test(3), dict(value=0, flag=0)),
            (build_less_than(1), dict(a=0, b=1, flag=1)),
            (build_quotient_xor(1, 1, 1), dict(numerator=1, denominator=1, target=0)),
            (build_signed_jacobi(1, 1), dict(s=1, u=1, negative=0, zero=0)),
        ]:
            inputs = dict(case)
            if component.work_bits:
                inputs['work'] = 0
            decomposition = component.decompose_bloq()
            actual = decomposition.call_classically(**inputs)
            expected, _ = component.simulate_batch([case])
            self.assertEqual(actual, tuple(expected[0][reg.name] for reg in component.signature))

    def test_cirq_dense_simulation_matches_elementary_gate_execution(self):
        for component, case in [
            (build_modular_add(3), dict(a=5, b=7)),
            (build_multiply_accumulate(2, 4), dict(a=3, b=3, target=15)),
            (build_positive_input_lift(2), dict(label=0, x=0)),
        ]:
            widths = {reg.name: int(reg.dtype.num_qubits) for reg in component.signature}
            registers = allocate_registers(widths)
            order = [q for register in registers.values() for q in register]
            index = 0
            for name, width in widths.items():
                index = index * 2**width + case.get(name, 0)
            state = cirq.Simulator(dtype=np.complex128).simulate(
                component.to_cirq(registers), initial_state=index, qubit_order=order,
            ).final_state_vector
            outputs, phases = component.simulate_batch([case])
            expected = 0
            for name, width in widths.items():
                expected = expected * 2**width + outputs[0][name]
            self.assertAlmostEqual(abs(state[expected] - phases[0]), 0, places=12)
            self.assertAlmostEqual(float(np.sum(np.abs(state)**2)), 1, places=12)

    def test_adder_and_inverse_restore_arbitrary_superposition(self):
        component = build_modular_add(2)
        registers = allocate_registers({'a': 2, 'b': 2})
        order = [q for register in registers.values() for q in register]
        rng = np.random.default_rng(191)
        state = rng.normal(size=16) + 1j * rng.normal(size=16)
        state /= np.linalg.norm(state)
        circuit = component.to_cirq(registers) + invert_bloq(component).to_cirq(registers)
        restored = cirq.Simulator(dtype=np.complex128).simulate(circuit, initial_state=state, qubit_order=order).final_state_vector
        np.testing.assert_allclose(restored, state, rtol=0, atol=1e-12)

    def test_bad_widths_bindings_and_phase_classical_calls_fail(self):
        for function, args in [(build_modular_add, (0,)), (build_quotient_xor, (2, 0, 1)), (build_signed_jacobi, (-1, 2))]:
            with self.assertRaises(ValueError):
                function(*args)
        builder = GateBuilder({'x': 1})
        with self.assertRaises(ValueError):
            builder.emit('CX', 0, 0)
        with self.assertRaises(ValueError):
            builder.emit('H', 0)
        with self.assertRaises(ValueError):
            build_modular_add(1).simulate_batch([{'wrong_name': 0}])
        with self.assertRaises(ValueError):
            build_jacobi_phase_oracle(3, 1).call_classically(label=0, work=0)


@unittest.skipUnless(HAS_QUANTUM, 'Use .venv with requirements-quantum.txt')
class StreamingOracleTests(unittest.TestCase):
    def test_every_small_streaming_round_full_domain(self):
        for m in [1, 2, 3]:
            for block in range(2**m):
                report = verify_streaming_round(block, m)
                self.assertTrue(report['passed'], report['failures'])

    def test_multiround_signed_reductions_against_classical_trace(self):
        for N, m, width in [(45, 2, 6), (45, 3, 6), (45, 4, 8), (175, 3, 9), (5, 3, 3)]:
            report = verify_streaming_reduction(N, m, width, list(range(1, 2**m, 2)))
            self.assertTrue(report['passed'], report['failures'])

    def test_reduction_arbitrary_targets_and_invalid_even_inputs(self):
        component = build_streaming_reduction(45, 3, 6)
        cases = [dict(u=u, s=target) for u in range(8) for target in [0, 7, 15]]

        def reference(row):
            s = stream_trace(45, row['u'], 3, 6)[1] if row['u'] % 2 else 0
            return dict(row, s=row['s'] ^ (s % 16))

        report = verify_reversible_component(component, reference, cases)
        self.assertTrue(report['passed'], report['failures'])

    def test_positive_endpoint_lift_with_nonzero_x_target(self):
        for ell in [1, 2, 3, 5]:
            cases = [dict(label=label, x=target) for label in range(2**ell) for target in [0, 2**(ell + 1) - 1]]
            report = verify_reversible_component(
                build_positive_input_lift(ell), lambda r: dict(r, x=r['x'] ^ (r['label'] or 2**ell)), cases,
            )
            self.assertTrue(report['passed'], report['failures'])

    def test_reciprocity_parity_matches_integer_identity(self):
        for N, m, width in [(45, 3, 6), (63, 3, 9), (175, 4, 8)]:
            cases = [dict(u=u, exponent=t, parity=p) for u in range(1, 2**m, 2) for t in range(8) for p in [0, 1]]

            def reference(row):
                u, t = row['u'], row['exponent']
                e = t * ((N*N - 1)//8) + (u-1)*(N-1)//4 + (width-m)*((u*u-1)//8)
                return dict(row, parity=row['parity'] ^ (e % 2))

            report = verify_reversible_component(build_reciprocity_parity(N, m, width, 3), reference, cases)
            self.assertTrue(report['passed'], report['failures'])

    def test_jacobi_compute_flags_and_workspace_for_every_label(self):
        for N, bound in [(9, 2), (15, 3), (45, 5), (63, 7), (175, 7)]:
            ell, M = register_size(bound)
            cases = [dict(label=r, negative=f, zero=f) for r in range(M) for f in [0, 1]]

            def reference(row):
                value = independent_jacobi(row['label'] or M, N)
                return dict(row, negative=row['negative'] ^ int(value < 0), zero=row['zero'] ^ int(value == 0))

            report = verify_reversible_component(build_jacobi_compute(N, bound), reference, cases)
            self.assertTrue(report['passed'], report['failures'])

    def test_phase_oracle_both_extensions_and_block_widths(self):
        for zero_phase, m in itertools.product([-1, 1], [5, 6]):
            oracle = build_jacobi_phase_oracle(45, 5, zero_phase=zero_phase, block_bits=m)
            outputs, phases = oracle.simulate_batch([{'label':r} for r in range(32)])
            for r, (row, phase) in enumerate(zip(outputs, phases)):
                value = independent_jacobi(r or 32, 45)
                self.assertEqual(row['label'], r)
                self.assertEqual(row['work'], 0)
                self.assertEqual(phase, value if value else zero_phase)
            self.assertEqual(plan_jacobi_registers(45, 5, block_bits=m)['work'], oracle.work_bits)

    def test_arithmetic_oracle_does_not_call_reference_phase_or_jacobi(self):
        build_jacobi_phase_oracle.cache_clear()
        build_jacobi_compute.cache_clear()
        with mock.patch('jacobi_factoring.oracle.generate_phase_table', side_effect=AssertionError('table shortcut')):
            with mock.patch('jacobi_factoring.number_theory.jacobi', side_effect=AssertionError('classical shortcut')):
                oracle = build_jacobi_phase_oracle(77, 3)
                outputs, phases = oracle.simulate_batch([{'label':r} for r in range(16)])
        self.assertTrue(all(row['work'] == 0 for row in outputs))
        self.assertEqual(phases, [independent_jacobi(r or 16, 77) or 1 for r in range(16)])

    def test_invalid_streaming_and_oracle_parameters(self):
        for function, args in [(build_streaming_round, (8, 3)), (build_streaming_reduction, (45, 3, 5)), (build_jacobi_phase_oracle, (4, 5))]:
            with self.assertRaises(ValueError):
                function(*args)
        with self.assertRaises(ValueError):
            build_jacobi_phase_oracle(45, 5, block_bits=2)
        with self.assertRaises(ValueError):
            build_jacobi_phase_oracle(45, 5, zero_phase=0)


@unittest.skipUnless(HAS_QUANTUM, 'Use .venv with requirements-quantum.txt')
class QuantumCoreTests(unittest.TestCase):
    def test_reference_statevector_all_labels_both_phase_extensions(self):
        for N, bound in [(3, 1), (45, 5), (45, 8), (175, 7)]:
            for zero_phase in [-1, 1]:
                report = compare_quantum_core_to_reference(N, bound, zero_phase=zero_phase)
                self.assertTrue(report['checks_passed'], report)
                self.assertEqual(report['simulation_backend'], 'statevector')

    def test_arithmetic_gate_batch_full_distribution_matches_dft_and_fft(self):
        for N, bound in [(3, 1), (45, 5), (45, 8), (175, 7)]:
            for zero_phase in [-1, 1]:
                report = compare_quantum_core_to_reference(
                    N, bound, oracle_mode='arithmetic', zero_phase=zero_phase,
                    simulation_backend='basis_batch', reference_backend='fft',
                )
                self.assertTrue(report['checks_passed'], report)
                self.assertEqual(report['ancilla_zero_probability'], 1)
                self.assertEqual(report['ancilla_leakage_probability'], 0)
                self.assertGreater(report['total_qubits'], report['dense_statevector_qubits'])

    def test_qft_basis_actions_fix_sign_and_bit_order(self):
        qubits = cirq.LineQubit.range(3)
        circuit = build_negative_qft(qubits)
        self.assertTrue(all(len(op.qubits) <= 2 for op in circuit.all_operations()))
        for x in range(8):
            state = cirq.Simulator(dtype=np.complex128).simulate(circuit, initial_state=x, qubit_order=qubits).final_state_vector
            expected = np.exp(-2j*np.pi*x*np.arange(8)/8)/np.sqrt(8)
            np.testing.assert_allclose(state, expected, rtol=0, atol=1e-12)

    def test_reference_oracle_uses_positive_endpoint_at_label_zero(self):
        qubits = cirq.LineQubit.range(5)
        diagonal = np.diag(cirq.unitary(build_reference_phase_oracle(45, 5, qubits)))
        self.assertAlmostEqual(abs(diagonal[0] + 1), 0, places=12)

    def test_core_assembly_binds_actual_arithmetic_gates(self):
        circuit, registers = build_quantum_core(3, 1, oracle_mode='arithmetic')
        self.assertIn('work', registers)
        self.assertGreater(len(list(circuit.all_operations())), 100)
        self.assertEqual(len(registers['work']), plan_jacobi_registers(3, 1)['work'])

    def test_dense_guard_counts_all_arithmetic_workspace(self):
        with self.assertRaisesRegex(ValueError, 'total qubits'):
            simulate_quantum_core(45, 5, oracle_mode='arithmetic')
        with self.assertRaises(ValueError):
            simulate_quantum_core(45, 5, oracle_mode='arithmetic', simulation_backend='basis_batch', max_branches=16)
        with self.assertRaises(ValueError):
            simulate_quantum_core(45, 5, max_qubits=4)

    def test_invalid_core_parameters_and_backend(self):
        for kwargs in [dict(N=4, bound=5), dict(N=45, bound=0), dict(N=45, bound=5, zero_phase=0), dict(N=45, bound=5, oracle_mode='unknown')]:
            with self.assertRaises(ValueError):
                simulate_quantum_core(**kwargs)
        with self.assertRaises(ValueError):
            simulate_quantum_core(45, 5, simulation_backend='basis_batch')
        with self.assertRaises(ValueError):
            allocate_registers({'label': 0})

    def test_cli_reports_both_actual_simulators(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/check_quantum_core.py'
        completed = subprocess.run([sys.executable, str(script)], check=True, capture_output=True, text=True)
        report = json.loads(completed.stdout)
        self.assertTrue(report['checks_passed'])
        self.assertEqual([r['simulation_backend'] for r in report['results']], ['statevector', 'basis_batch'])
        self.assertEqual([r['oracle_mode'] for r in report['results']], ['reference', 'arithmetic'])


if __name__ == '__main__':
    unittest.main()
