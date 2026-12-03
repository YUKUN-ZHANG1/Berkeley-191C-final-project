"""Independent stage, quotient, inverse, workspace, and paper-model checks."""
import importlib.util
import random
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
HAS_QUANTUM=all(importlib.util.find_spec(name) for name in ['numpy','cirq','qualtran'])
if HAS_QUANTUM:
    from jacobi_factoring.circuits.paper_streaming import (
        build_fixed_reciprocal,build_reciprocal_quotient,build_paper_streaming_round,
        build_paper_streaming_reduction,paper_round_stage_trace,
    )
    from jacobi_factoring.circuits.streaming import build_streaming_reduction
    from jacobi_factoring.circuits.jacobi import build_jacobi_phase_oracle
    from jacobi_factoring.number_theory import jacobi
    from jacobi_factoring.streaming import stream_trace
    from jacobi_factoring.simulation.quantum_core import compare_quantum_core_to_reference
    from jacobi_factoring.resources.paper import (
        SubroutineCost,theorem41_model,measured_subroutine_costs,profile_paper_round,compare_streaming_reductions,
    )
    from jacobi_factoring.experiments.config import ExperimentConfig,Instance,validate_config,load_config


@unittest.skipUnless(HAS_QUANTUM,'Use the isolated quantum environment')
class PaperStreamingTests(unittest.TestCase):
    def test_reciprocal_all_divisors_and_arbitrary_targets(self):
        for m in range(1,6):
            mask=2**(2*m+1)-1
            cases=[dict(u=u,reciprocal=t) for u in range(2**m) for t in [0,mask]]
            actual,phases=build_fixed_reciprocal(m).simulate_batch(cases)
            for old,new,phase in zip(cases,actual,phases):
                value=2**(2*m)//old['u'] if old['u'] else 0
                self.assertEqual(new['reciprocal'],old['reciprocal']^value)
                self.assertEqual(new['u'],old['u'])
                self.assertEqual((new['work'],phase),(0,1))

    def test_reciprocal_quotient_including_exact_divisibility_correction(self):
        for m in range(1,5):
            B=2**m
            cases=[dict(u=u,reciprocal=B*B//u,z=z,control=t)
                   for u in range(1,B) for z in range(B*u) for t in [0,B-1]]
            actual,phases=build_reciprocal_quotient(m).simulate_batch(cases)
            for old,new,phase in zip(cases,actual,phases):
                self.assertEqual(new['control'],old['control']^(old['z']//old['u']))
                self.assertTrue(all(new[k]==old[k] for k in ['u','reciprocal','z']))
                self.assertEqual((new['work'],phase),(0,1))
        self.assertEqual((3*(64//3))//64,0)
        self.assertEqual(3//3,1)

    def test_every_small_round_stage_invariant(self):
        for m in range(1,4):
            B=2**m
            cases=[dict(u=u,carry=z) for u in range(1,B,2) for z in range(u)]
            for block in range(B):
                for row in paper_round_stage_trace(block,m,cases):
                    old=cases[row['case']]
                    ctrl=pow(old['u'],-1,B)*(block-old['carry'])%B
                    updated=old['carry']+ctrl*old['u']
                    expected_z=old['carry'] if row['stage']=='compute_control' else updated
                    expected_ctrl=ctrl if row['stage'] in ('compute_control','multiply_accumulate') else 0
                    if row['stage']=='recycle_low_block':expected_z=updated//B
                    self.assertEqual((row['z'],row['control']),(expected_z,expected_ctrl))
                    self.assertEqual((row['work'],row['phase']),(0,1))
                    if row['stage'] in ('multiply_accumulate','clear_control'):
                        self.assertEqual(row['z']%B,block)
                    if row['stage']=='recycle_low_block':self.assertLess(row['z'],old['u'])

    def test_round_inverse_on_off_domain_register_values(self):
        rng=random.Random(191)
        for m in [1,2,3]:
            component=build_paper_streaming_round(1,m)
            cases=[{name:rng.randrange(2**width) for name,width in component.registers} for _ in range(50)]
            outputs,phases=component.simulate_batch(cases)
            restored,inverse_phases=component.adjoint().simulate_batch(outputs)
            for old,new,phase,back_phase in zip(cases,restored,phases,inverse_phases):
                self.assertTrue(all(new[k]==v for k,v in old.items()))
                self.assertEqual((new['work'],phase*back_phase),(0,1))

    def test_reduction_matches_integer_trace_and_clean_target_xor(self):
        for N,m,width in [(45,1,6),(45,2,6),(45,3,6),(175,3,9),(175,4,8),(5,3,3)]:
            component=build_paper_streaming_reduction(N,m,width)
            cases=[dict(u=u,s=t) for u in range(2**m) for t in [0,2**(m+1)-1]]
            actual,_=component.simulate_batch(cases)
            for old,new in zip(cases,actual):
                value=stream_trace(N,old['u'],m,width)[1]%2**(m+1) if old['u']%2 else 0
                self.assertEqual(new['s'],old['s']^value)
                self.assertEqual((new['u'],new['work']),(old['u'],0))

    def test_loop_does_not_call_general_division(self):
        from jacobi_factoring.circuits.paper_streaming import _paper_round_parts
        from jacobi_factoring.circuits._gates import BooleanBuilder
        _paper_round_parts.cache_clear()
        build_reciprocal_quotient.cache_clear()
        with mock.patch.object(BooleanBuilder,'divide',side_effect=AssertionError('division inside loop')):
            component=build_paper_streaming_round(3,3)
        self.assertGreater(len(component.gates),0)

    def test_fixed_block_workspace_reused_as_round_count_grows(self):
        m=3
        circuits=[build_paper_streaming_reduction(2**width-1,m,width) for width in [6,9,12,18]]
        self.assertEqual(len({component.work_bits for component in circuits}),1)
        lengths=[len(c.gates) for c in circuits]
        self.assertEqual(lengths[1]-lengths[0],lengths[2]-lengths[1])
        self.assertEqual(lengths[3]-lengths[2],2*(lengths[1]-lengths[0]))

    def test_arithmetic_phase_table_and_full_quantum_distribution(self):
        for N,bound in [(45,5),(175,7)]:
            for phase in [-1,1]:
                component=build_jacobi_phase_oracle(N,bound,zero_phase=phase,streaming_mode='paper')
                M=2**((bound*bound).bit_length())
                outputs,actual=component.simulate_batch([dict(label=r) for r in range(M)])
                self.assertEqual(actual,[jacobi(r or M,N) or phase for r in range(M)])
                self.assertTrue(all(r['label']==i and r['work']==0 for i,r in enumerate(outputs)))
                result=compare_quantum_core_to_reference(N,bound,zero_phase=phase,oracle_mode='arithmetic',
                    simulation_backend='basis_batch',streaming_mode='paper',reference_backend='fft')
                self.assertTrue(result['checks_passed'])
                self.assertEqual(result['streaming_mode'],'paper')

    def test_resource_profile_uses_actual_stages_and_separate_model_labels(self):
        report=profile_paper_round(3,3)
        component=build_paper_streaming_round(3,3)
        self.assertEqual(sum(r['elementary_gates'] for r in report['stages']),len(component.gates))
        self.assertTrue(report['concrete_counts'])
        comparison=compare_streaming_reductions(45,3,6)
        self.assertEqual(set(comparison['implementations']),{'baseline','paper'})
        self.assertIs(build_streaming_reduction(45,3,6,mode='paper'),build_paper_streaming_reduction(45,3,6))

    def test_conditional_model_keeps_unknown_costs_and_constants_explicit(self):
        mult=SubroutineCost(3,10,2,12,'native','test multiplication contract')
        symbol=SubroutineCost(3,20,5,18,'native','test Jacobi contract')
        model=theorem41_model(10,3,mult,symbol)
        self.assertEqual(model['substituted_growth_terms'],dict(gates=66,depth=21,qubits=18))
        self.assertFalse(model['concrete_counts'])
        unknown=theorem41_model(10,3,SubroutineCost(3,None,None,None,'native','unknown'),symbol)
        self.assertTrue(all(value is None for value in unknown['substituted_growth_terms'].values()))
        self.assertFalse(theorem41_model(10,3)['fast_instantiation']['implemented'])
        measured=theorem41_model(10,3,*measured_subroutine_costs(3))
        self.assertGreater(measured['substituted_growth_terms']['gates'],0)
        with self.assertRaises(ValueError):theorem41_model(10,2,mult,symbol)
        with self.assertRaises(ValueError):theorem41_model(10,3,mult,SubroutineCost(3,1,1,1,'clifford_t','other basis'))

    def test_mode_validation_and_example_configs(self):
        root=Path(__file__).resolve().parents[1]
        for name in ['paper-streaming','paper-resources']:
            self.assertEqual(load_config(root/f'configs/examples/{name}.toml').streaming_mode,'paper')
        with self.assertRaises(ValueError):
            validate_config(ExperimentConfig('bad','probability','bound',(Instance(45,(5,),5),),streaming_mode='paper'))
        with self.assertRaises(ValueError):build_streaming_reduction(45,3,6,mode='unknown')
        with self.assertRaises(ValueError):build_paper_streaming_round(8,3)
        with self.assertRaises(ValueError):paper_round_stage_trace(1,3,[dict(u=2,carry=0)])


if __name__=='__main__':
    unittest.main()
