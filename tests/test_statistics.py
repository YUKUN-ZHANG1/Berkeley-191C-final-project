"""Statistics-only persistence, concurrent append, planning, and manual plotting."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jacobi_factoring.experiments.statistics import append_statistic,read_statistics,compact_result
from jacobi_factoring.experiments.workflows import WorkflowSpec,load_workflow_batch,plan_workflow,run_workflows
from jacobi_factoring.experiments.config import Limits

PROVENANCE=dict(source_hash='test-source',python='test',software={},git_commit='test',git_dirty=False)
AVAILABLE=all(importlib.util.find_spec(name) for name in ['numpy','cirq','qualtran','sympy','psutil'])


class StatisticsTests(unittest.TestCase):
    def append(self,directory,index=0,**values):
        row=dict(algorithm='jacobi',N=45,status='complete',shots=100,factor_probability=0.5,
                 sampled_factor_frequency=0.5,sampled_successes=50,**values)
        return append_statistic(directory,'jacobi',row,parameters={},run_id=f'run-{index}',case_id='0',provenance=PROVENANCE)

    def test_compact_output_keeps_unknown_costs_and_drops_raw_arrays(self):
        raw=dict(status='complete',total_logical_qubits=None,outcomes=[{'factor':3}],
                 sampled_candidates=[3,3],probabilities=[1.0],amplitudes=[1j],candidate_histogram={3:2})
        compact=compact_result(raw)
        self.assertEqual(compact,dict(status='complete',total_logical_qubits=None,candidate_histogram={3:2}))
        self.assertEqual(compact_result(dict(logical_qubits=12))['total_logical_qubits'],12)

    def test_repeated_and_concurrent_runs_append_to_one_file(self):
        with tempfile.TemporaryDirectory() as directory:
            with ThreadPoolExecutor(max_workers=6) as executor:
                files=list(executor.map(lambda index:self.append(directory,index),range(24)))
            self.assertEqual(len(set(files)),1)
            rows=read_statistics(files[0])
            self.assertEqual(len(rows),24)
            self.assertEqual(len({row['run_id'] for row in rows}),24)
            self.assertTrue(all(row['factor_probability']==0.5 and row['git_dirty'] is False for row in rows))
            self.assertEqual([p.name for p in Path(directory).iterdir()],['jacobi.csv'])

    def test_schema_errors_preserve_existing_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'jacobi.csv';path.write_text('old,schema\n1,2\n')
            before=path.read_bytes()
            with self.assertRaises(ValueError):self.append(directory)
            self.assertEqual(path.read_bytes(),before)

    def test_batch_plans_reveal_exponential_scale_without_constructing_circuits(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'batch.toml'
            path.write_text('[defaults]\nshots=32\npreprocessing=false\n[[cases]]\nalgorithm="jacobi"\nN=45\nbound=5\n[[cases]]\nalgorithm="shor"\nN=175\nbase=2\n')
            specs=load_workflow_batch(path)
            self.assertEqual(specs[0].shots,32)
            self.assertEqual(plan_workflow(specs[0])['basis_branches'],32)
            self.assertEqual(plan_workflow(specs[1])['statevector_qubits'],24)
            self.assertFalse(plan_workflow(specs[1])['quantum_path_fits'])
            path.write_text('[[cases]]\nalgorithm="shor"\nN=15\nwrong=1\n')
            with self.assertRaises(ValueError):load_workflow_batch(path)


@unittest.skipUnless(AVAILABLE,'Use requirements-comparison.txt')
class ManagedStatisticsTests(unittest.TestCase):
    def test_batch_and_single_calls_share_files_and_never_plot(self):
        specs=[WorkflowSpec('jacobi',45,bound=5,shots=32),WorkflowSpec('shor',15,base=2,shots=32)]
        with tempfile.TemporaryDirectory() as directory,mock.patch('psutil.virtual_memory') as memory:
            memory.return_value.available=4*1024**3
            with mock.patch('jacobi_factoring.experiments.plotting.plot_statistics',side_effect=AssertionError('automatic plotting')):
                first=run_workflows(specs,statistics_dir=directory,limits=Limits(memory_mib=512,case_seconds=30,wall_seconds=60))
                second=run_workflows(specs[:1],statistics_dir=directory,limits=Limits(memory_mib=512,case_seconds=30,wall_seconds=60))
            self.assertEqual(first['status'],'complete')
            self.assertEqual(second['status'],'complete')
            self.assertEqual(first['plotting'],'manual_only')
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()),['jacobi.csv','shor.csv'])
            self.assertEqual(len(read_statistics(Path(directory)/'jacobi.csv')),2)
            shor=read_statistics(Path(directory)/'shor.csv')[0]
            self.assertAlmostEqual(shor['factor_probability'],0.5,places=12)
            self.assertIsNone(shor['total_logical_qubits'])
            self.assertNotIn('outcomes',shor['details'])
            self.assertNotIn('sampled_candidates',shor['details'])

    def test_rejected_large_quantum_case_is_recorded_without_launching(self):
        with tempfile.TemporaryDirectory() as directory,mock.patch('psutil.virtual_memory') as memory:
            memory.return_value.available=4*1024**3
            with mock.patch('jacobi_factoring.experiments.runner._run_worker',side_effect=AssertionError('large allocation')):
                result=run_workflows([WorkflowSpec('shor',175,base=2,preprocessing=False)],statistics_dir=directory)
            self.assertEqual(result['status'],'partial')
            self.assertEqual(read_statistics(Path(directory)/'shor.csv')[0]['status'],'preflight_rejected')

    def test_plotting_reads_statistics_without_simulating_or_mutating_csv(self):
        from jacobi_factoring.experiments.plotting import plot_statistics
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            path=append_statistic(root,'jacobi',dict(algorithm='jacobi',N=45,status='complete',shots=100,
                factor_probability=0.5,sampled_factor_frequency=0.6,sampled_successes=60,worker_wall_seconds=1.0,
                peak_rss_bytes=10*1024**2,quantum_executed=True),parameters={},run_id='0',case_id='0',provenance=PROVENANCE)
            before=hashlib.sha256(path.read_bytes()).hexdigest()
            with mock.patch('jacobi_factoring.algorithms.jacobi.simulate_jacobi_algorithm',side_effect=AssertionError('simulator called')):
                figures=plot_statistics([path],root/'plots')
            self.assertTrue(all(p.exists() for p in figures))
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),before)


if __name__=='__main__':unittest.main()
