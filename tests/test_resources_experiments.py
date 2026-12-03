"""Independent decomposition, routing, configuration, and managed-run checks for E/F."""
import copy
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jacobi_factoring.experiments.config import ExperimentConfig, Instance, Limits, load_config, validate_config, expand_cases
from jacobi_factoring.experiments.runner import preflight_case, run_experiment, _postprocess_distribution, _run_worker
from jacobi_factoring.resources.counting import Operation, lower_operations, count_gates, operations_from_cirq
from jacobi_factoring.resources.depth import route_line, estimate_depth
from jacobi_factoring.resources.models import negative_qft_operations, estimate_core_resources, estimate_operation_resources, compare_resource_reports, paper_scaling_proxies

HAS_QUANTUM=all(importlib.util.find_spec(name) for name in ['cirq','qualtran','numpy'])
ROOT=Path(__file__).resolve().parents[1]


def circuit(operations,width):
    import cirq
    import numpy as np
    qubits=cirq.LineQubit.range(width)
    gates={'X':cirq.X,'Z':cirq.Z,'H':cirq.H,'T':cirq.T,'Tdg':cirq.T**-1,
           'CX':cirq.CNOT,'CCX':cirq.TOFFOLI,'SWAP':cirq.SWAP}
    result=cirq.Circuit(cirq.I.on_each(*qubits))
    result.append((cirq.CZPowGate(exponent=op.angle/np.pi) if op.kind=='CP' else gates[op.kind]).on(*(qubits[w] for w in op.wires)) for op in operations)
    return result


@unittest.skipUnless(HAS_QUANTUM,'Use requirements-quantum.txt')
class ResourcesTests(unittest.TestCase):
    def test_cirq_adapter_preserves_unitary_wire_order_and_idle_space(self):
        import cirq
        import numpy as np
        q=cirq.LineQubit.range(4)
        original=cirq.Circuit(cirq.H(q[2]),cirq.CNOT(q[2],q[0]),cirq.SWAP(q[0],q[1]),
                              cirq.T(q[1])**-1,cirq.CZ(q[0],q[2])**-0.25)
        operations=operations_from_cirq(original,qubit_order=q)
        expected=original.unitary(qubit_order=q)
        np.testing.assert_allclose(circuit(operations,4).unitary(qubit_order=q),expected,atol=1e-14,rtol=0)
        self.assertEqual(count_gates(operations,4)['peak_live_logical_qubits'],4)
        with self.assertRaises(ValueError):
            operations_from_cirq(original,qubit_order=q[1:])

    def test_opaque_arithmetic_measurement_and_unknown_rotations_are_not_free(self):
        import cirq

        class OpaquePermutation(cirq.ArithmeticGate):
            def registers(self):
                return ([2],)

            def with_registers(self,*registers):
                return self

            def apply(self,value):
                return value^1

        q=cirq.LineQubit(0)
        for operation in [OpaquePermutation().on(q),cirq.measure(q),cirq.reset(q),cirq.Z(q)**0.125]:
            with self.subTest(operation=str(operation)),self.assertRaises((ValueError,TypeError)):
                operations_from_cirq(cirq.Circuit(operation),qubit_order=[q])

    def test_generic_accounting_does_not_construct_a_jacobi_oracle(self):
        operations=[Operation('H',(0,)),Operation('CCX',(0,1,2))]
        with mock.patch('jacobi_factoring.circuits.jacobi.build_jacobi_phase_oracle',side_effect=AssertionError('algorithm coupling')):
            report=estimate_operation_resources(operations,3)
        self.assertEqual(report['counts']['t_count'],7)
        self.assertEqual(report['counts']['gate_count'],16)

    def test_exact_seven_t_toffoli(self):
        import numpy as np
        import cirq
        lowered=lower_operations([Operation('CCX',(0,1,2))],'clifford_t')
        np.testing.assert_allclose(cirq.unitary(circuit(lowered,3)),cirq.unitary(cirq.TOFFOLI),atol=1e-14,rtol=0)
        report=count_gates(lowered,3)
        self.assertEqual((report['gate_count'],report['t_count']),(15,7))

    def test_inverse_qft_order_and_sign(self):
        import numpy as np
        import cirq
        for width in range(1,5):
            np.testing.assert_allclose(cirq.unitary(circuit(negative_qft_operations(width),width)),
                                      cirq.unitary(cirq.qft(*cirq.LineQubit.range(width),inverse=True)),atol=1e-14,rtol=0)

    def test_line_route_preserves_unitary_and_layout(self):
        import numpy as np
        import cirq
        operations=[Operation('H',(3,)),Operation('CX',(3,0)),Operation('CCX',(3,0,2)),Operation('CP',(0,3),0.3),Operation('SWAP',(2,0))]
        routed,report=route_line(operations,4)
        np.testing.assert_allclose(cirq.unitary(circuit(routed,4)),cirq.unitary(circuit(operations,4)),atol=1e-14,rtol=0)
        self.assertTrue(report['layout_restored'])
        self.assertGreater(report['routing_swaps'],0)
        self.assertTrue(all(max(op.wires)-min(op.wires)==len(op.wires)-1 for op in routed))
        with self.assertRaises(ValueError):
            route_line(operations,4,max_operations=1)

    def test_cost_and_depth_do_not_hide_unresolved_rotations(self):
        ops=[Operation('H',(0,)),Operation('H',(1,)),Operation('CX',(0,1)),Operation('T',(0,)),Operation('CP',(0,1),0.1)]
        count=count_gates(ops,4,gate_basis='clifford_t')
        depth=estimate_depth(ops,4)
        self.assertEqual(depth['logical_depth'],4)
        self.assertEqual(count['known_t_count'],1)
        self.assertIsNone(count['t_count'])
        self.assertIsNone(depth['t_depth'])
        self.assertEqual(count['peak_live_logical_qubits'],4)
        self.assertEqual(estimate_depth(ops[:3],4,durations={'CX':3})['logical_depth'],4)

    def test_actual_core_comparison_rejects_mixed_assumptions(self):
        report=estimate_core_resources(9,2)
        self.assertTrue(report['uncomputation_included'])
        self.assertGreater(report['counts']['gate_count'],0)
        self.assertEqual(compare_resource_reports(report,report)['left_to_right_ratios']['depth'],1)
        other=copy.deepcopy(report)
        other['depth']['connectivity']='line'
        with self.assertRaises(ValueError):
            compare_resource_reports(report,other)
        other=copy.deepcopy(report)
        other['N']=15
        with self.assertRaises(ValueError):
            compare_resource_reports(report,other)
        other=copy.deepcopy(report)
        del other['counts']['space_model']
        with self.assertRaises(ValueError):
            compare_resource_reports(other,other)
        self.assertFalse(paper_scaling_proxies(100,10)['concrete_counts'])
        line=estimate_core_resources(3,1,connectivity='line')
        self.assertEqual(line['depth']['connectivity'],'line')
        self.assertIn('SWAP',line['depth']['routing_model'])
        self.assertEqual(line['depth']['scheduled_operation_count'],line['counts']['gate_count'])


class ConfigTests(unittest.TestCase):
    def test_shared_evaluation_accepts_selected_factor_fields_and_unknown_truth(self):
        from jacobi_factoring.evaluation import evaluate_outcomes,summarize_outcomes
        original=[dict(factor=3,probability=0.25),dict(factor=5,probability=0.75)]
        unknown=evaluate_outcomes(original,15,candidate_key='factor')
        self.assertTrue(all(row['recover_Q'] is None for row in unknown))
        self.assertEqual(summarize_outcomes(unknown)['factor_probability'],1)
        self.assertIsNone(summarize_outcomes(unknown)['recovery_probability'])
        known=evaluate_outcomes(original,15,5,candidate_key='factor')
        self.assertEqual(summarize_outcomes(known)['recovery_probability'],0.75)
        self.assertEqual(original,[dict(factor=3,probability=0.25),dict(factor=5,probability=0.75)])

    def test_plot_grouping_separates_algorithms(self):
        from jacobi_factoring.experiments.plotting import _groups
        rows=[dict(N=45,B_max=5,algorithm='jacobi',zero_phase=1),
              dict(N=45,B_max=5,algorithm='shor')]
        groups=list(_groups(rows,'bound'))
        self.assertEqual(len(groups),2)
        self.assertTrue(groups[1][0].startswith('shor,'))

    def test_source_comment_policy_keeps_runtime_text_english(self):
        spec=importlib.util.spec_from_file_location('shared_policy',ROOT/'scripts/check_shared_files.py')
        policy=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(policy)
        chinese=chr(0x4e2d)
        self.assertTrue(policy.has_disallowed_chinese('src/example.py','# '+chinese+'\nx=1\n'))
        self.assertFalse(policy.has_disallowed_chinese('src/example.py','# Input encoding. [C01]\nx=1\n'))
        self.assertTrue(policy.has_disallowed_chinese('src/example.py','x="'+chinese+'"\n'))
        self.assertTrue(policy.has_disallowed_chinese('notes.txt','# '+chinese))

    def test_examples_and_separate_axes(self):
        for name,count in [('probability',4),('quantum',2),('resources',3),('instances',3)]:
            self.assertEqual(len(expand_cases(load_config(ROOT/f'configs/examples/{name}.toml'))),count)
        config=load_config(ROOT/'configs/examples/resources.toml')
        with self.assertRaises(ValueError):
            validate_config(replace(config,sweep='bound'))
        with self.assertRaises(ValueError):
            validate_config(replace(config,instances=(Instance(45,(5,8),5),)))

    def test_invalid_toml_types_and_unknown_keys(self):
        base='[experiment]\nname="test"\nkind="probability"\nsweep="bound"\n[[instances]]\nN=45\nbounds=[5]\n'
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'config.toml'
            for text in [base.replace('bounds=[5]','bounds=5'),base+'wrong=1\n',base.replace('kind="probability"','kind="other"')]:
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_preflight_dft_and_memory_budgets(self):
        config=load_config(ROOT/'configs/examples/probability.toml')
        case=expand_cases(config)[0]
        settings=config.to_dict()
        settings['fourier_backend']='dft'
        settings['limits']['max_dft_size']=8
        with self.assertRaises(ValueError):
            preflight_case(case,settings)
        settings['fourier_backend']='fft'
        settings['limits']['memory_mib']=1
        with self.assertRaises(ValueError):
            preflight_case(case,settings)

    def test_unknown_truth_and_invalid_normalization(self):
        rows,metrics,_=_postprocess_distribution(45,5,None,[1,0],[1,0])
        self.assertIsNone(metrics['recovery_probability'])
        self.assertEqual(metrics['total_probability'],1)
        with self.assertRaises(ArithmeticError):
            _postprocess_distribution(45,5,5,[1,0],[0.9,0])

    def test_protected_dataset(self):
        config=load_config(ROOT/'configs/examples/probability.toml')
        with self.assertRaises(ValueError):
            run_experiment(config,output_root=ROOT/'results/math-example')


@unittest.skipUnless(importlib.util.find_spec('psutil') and importlib.util.find_spec('numpy'),'Use requirements-experiments.txt')
class RunnerTests(unittest.TestCase):
    def test_reproducible_managed_run_and_failure_retention(self):
        config=ExperimentConfig('test','probability','bound',(Instance(45,(5,),5),),plot=False,shots=500,
                                limits=Limits(memory_mib=512,case_seconds=20,wall_seconds=40))
        with tempfile.TemporaryDirectory() as temporary, mock.patch('psutil.virtual_memory') as memory:
            memory.return_value.available=4*1024**3
            first=run_experiment(config,output_root=temporary)
            second=run_experiment(config,output_root=temporary)
            self.assertEqual(first['status'],'complete')
            from jacobi_factoring.experiments.statistics import read_statistics
            self.assertEqual(first['statistics_file'],second['statistics_file'])
            self.assertNotEqual(first['run_id'],second['run_id'])
            rows=read_statistics(first['statistics_file'])
            self.assertEqual(len(rows),2)
            a,b=rows
            self.assertEqual(a['sampled_factor_frequency'],b['sampled_factor_frequency'])
            self.assertAlmostEqual(a['recovery_probability'],0.500440137827352,places=10)
            self.assertTrue(a['source_hash'])
            self.assertGreater(a['peak_rss_bytes'],0)
            self.assertEqual(first['plot_status'],'manual_only')
            rejected=run_experiment(replace(config,plot=True,save_distributions=True,
                limits=replace(config.limits,memory_mib=1)),output_root=temporary)
            row=read_statistics(rejected['statistics_file'])[-1]
            self.assertEqual(row['status'],'preflight_rejected')
            self.assertEqual(rejected['status'],'partial')
            self.assertEqual(sorted(p.name for p in Path(temporary).iterdir()),['probability.csv'])

    def test_expired_worker_is_stopped(self):
        from time import monotonic
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            result=_run_worker({'task':'invalid'},root/'worker',Limits(),monotonic()-1,root,root)
            self.assertEqual(result['status'],'timeout')
            self.assertTrue((root/'worker/input.json').exists())


if __name__=='__main__':
    unittest.main()
