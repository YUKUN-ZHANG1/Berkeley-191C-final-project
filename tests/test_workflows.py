"""Checks for full Jacobi preprocessing and standard quantum Shor functional paths."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
AVAILABLE=all(importlib.util.find_spec(name) for name in ['numpy','cirq','qualtran','sympy'])
if AVAILABLE:
    from jacobi_factoring.algorithms.jacobi import small_prime_factor,simulate_jacobi_algorithm
    from jacobi_factoring.algorithms.shor import ModularExponentiation,factor_from_frequency,simulate_shor_algorithm
    from jacobi_factoring.algorithms._common import finish_workflow
    from jacobi_factoring.resources.paper import implementation_complexity
    from jacobi_factoring.circuits.arithmetic import build_multiply_accumulate


@unittest.skipUnless(AVAILABLE,'Use requirements-comparison.txt')
class WorkflowTests(unittest.TestCase):
    def test_paper_preprocessing_finishes_without_calling_the_quantum_core(self):
        self.assertEqual(small_prime_factor(45),(3,6))
        self.assertEqual(small_prime_factor(1009**2*1013)[0],None)
        with mock.patch('jacobi_factoring.simulation.quantum_core.simulate_quantum_core',side_effect=AssertionError('unexpected quantum execution')):
            result=simulate_jacobi_algorithm(45,5,shots=16)
        self.assertFalse(result['quantum_executed'])
        self.assertEqual(result['sampled_candidates'],[3]*16)
        self.assertEqual(result['logical_quantum_calls'],0)

    def test_jacobi_explicit_quantum_only_path_matches_reference_probability(self):
        result=simulate_jacobi_algorithm(45,5,shots=128,preprocessing=False)
        self.assertTrue(result['quantum_executed'])
        self.assertEqual(result['streaming_mode'],'paper')
        self.assertAlmostEqual(result['factor_probability'],0.6383160342666161,places=12)
        self.assertEqual(result['ancilla_leakage_probability'],0)
        self.assertIsNone(result['recovery_probability'])
        again=simulate_jacobi_algorithm(45,5,shots=128,preprocessing=False)
        self.assertEqual(result['sampled_candidates'],again['sampled_candidates'])

    def test_full_paper_quantum_branch_after_preprocessing(self):
        # An undersized public bound exercises the branch, without promising success
        result=simulate_jacobi_algorithm(1009**2*1013,3,shots=8)
        self.assertTrue(result['preprocessing'])
        self.assertTrue(result['quantum_executed'])
        self.assertEqual(result['exit_stage'],'measured_frequency_reconstruction')

    def test_modular_exponentiation_is_the_correct_full_basis_unitary(self):
        import cirq
        import numpy as np
        gate=ModularExponentiation(3,2,2,5)
        matrix=cirq.unitary(gate)
        for target in range(8):
            for exponent in range(4):
                expected=(target*pow(2,exponent,5))%5 if target<5 else target
                column=target*4+exponent
                self.assertAlmostEqual(abs(matrix[expected*4+exponent,column]-1),0,places=12)
                self.assertAlmostEqual(float(np.sum(np.abs(matrix[:,column])**2)),1,places=12)
        self.assertIs(gate.with_registers(*gate.registers()),gate)

    def test_shor_order_reconstruction_does_not_search_or_use_known_factors(self):
        self.assertEqual(factor_from_frequency(64,256,2,15),(3,4))
        self.assertEqual(factor_from_frequency(128,256,2,15),(0,2))
        self.assertEqual(factor_from_frequency(0,256,2,15),(0,1))
        with self.assertRaises(ValueError):factor_from_frequency(1,0,2,15)

    def test_shor_quantum_distribution_matches_the_known_small_order_case(self):
        result=simulate_shor_algorithm(15,base=2,shots=128)
        self.assertTrue(result['quantum_executed'])
        self.assertAlmostEqual(result['factor_probability'],0.5,places=12)
        peaks=[row['y'] for row in result['outcomes'] if row['probability']>1e-10]
        self.assertEqual(peaks,[0,64,128,192])
        self.assertIsNone(result['decomposed_gate_count'])
        self.assertIsNone(result['total_logical_qubits'])
        self.assertEqual(result['simulation_qubits'],12)
        self.assertEqual(result['base_selection'],'fixed')

    def test_shor_classical_exits_and_statevector_guard(self):
        for N,base,stage in [(21,3,'classical_gcd'),(27,2,'classical_even_or_perfect_power'),
                              (14,2,'classical_even_or_perfect_power'),(13,2,'classical_prime_input')]:
            result=simulate_shor_algorithm(N,base=base,shots=8)
            self.assertEqual(result['exit_stage'],stage)
            self.assertFalse(result['quantum_executed'])
        with self.assertRaisesRegex(ValueError,'24 qubits'):
            simulate_shor_algorithm(175,base=2,max_qubits=20)
        with self.assertRaises(ValueError):ModularExponentiation(3,2,5,5)

    def test_unknown_probability_mass_is_not_silently_normalized(self):
        with self.assertRaises(ArithmeticError):finish_workflow(15,[dict(factor=3,probability=0.9)],8,191)

    def test_source_derived_multiply_formula_matches_actual_compilation(self):
        for m in range(1,6):
            model=implementation_complexity(30,m,m)
            self.assertFalse(model['tight_bounds_claimed'])
            self.assertEqual(build_multiply_accumulate(m,2*m).gate_counts(),{'CCX':model['multiply_accumulate_exact_ccx']})


if __name__=='__main__':unittest.main()
