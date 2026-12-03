"""Budgeted, isolated experiments with compact results and immutable source snapshots."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, perf_counter, sleep

from .config import ExperimentConfig, Limits, expand_cases, load_config, validate_config

PROJECT_ROOT = Path(__file__).resolve().parents[3]


# Atomically replace a compact UTF-8 JSON artifact, rejecting NaN/Infinity [B03]
def _write_json(path: Path, data) -> None:
    temporary = path.with_suffix(path.suffix +'.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


# Measure regular files owned by an output tree without following symlinks [B03]
def _directory_bytes(directory: Path) -> int:
    return sum(path.stat().st_size for path in directory.rglob('*') if path.is_file() and not path.is_symlink())


# Reject oversized in-memory distributions and obvious runtime/storage hazards [B02]
def preflight_case(case: dict, settings: dict) -> dict:
    limits = Limits(**settings['limits'])
    ell = (case['B_max']**2).bit_length()
    M = 2**ell
    baseline_mib = 256 if case['kind'] == 'probability' else 512
    estimate = baseline_mib * 1024**2 + 4096 * M
    if ell > limits.max_register_qubits:
        raise ValueError('Register exceeds configured qubit limit')
    uses_dft = (case['kind'] == 'probability' or (case['kind'] == 'quantum' and settings['verify_quantum'])) and settings['fourier_backend'] == 'dft'
    if uses_dft and M > limits.max_dft_size:
        raise ValueError('Direct DFT size exceeds its explicit runtime limit')
    if (
        case['kind'] == 'quantum'
        and settings['simulation_backend'] == 'basis_batch'
        and M > limits.max_branches
    ):
        raise ValueError('Arithmetic batch exceeds max_branches')
    if estimate > limits.memory_mib * 1024**2:
        raise ValueError('Conservative preflight memory estimate exceeds budget')
    if settings['save_distributions'] and M * 256 > limits.disk_mib * 1024**2:
        raise ValueError('Estimated distribution export exceeds run storage budget')
    return dict(ell=ell, M=M, estimated_memory_bytes=estimate)


# Select candidates before introducing truth, returning full and sampled-ready rows [R01]
def _postprocess_distribution(N: int, bound: int, Q: int | None, amplitudes, probabilities):
    from ..postprocess import reconstruct
    from ..evaluation import evaluate_outcomes, summarize_outcomes
    start = perf_counter()
    M = len(probabilities)
    if len(amplitudes) != M or abs(sum(probabilities) - 1) > 1e-10:
        raise ArithmeticError('Invalid distribution length or normalization')
    rows = []
    for y, (amplitude, probability) in enumerate(zip(amplitudes, probabilities)):
        fraction = reconstruct(y, M, bound)
        rows.append(dict(
            y=y,
            amplitude_real=amplitude.real,
            amplitude_imag=amplitude.imag,
            probability=probability,
            numerator=fraction.numerator,
            denominator=fraction.denominator,
        ))
    reconstruction_seconds = perf_counter() - start

    start = perf_counter()
    rows = evaluate_outcomes(rows, N, Q)
    metrics = summarize_outcomes(rows)
    timing = dict(reconstruction_seconds=reconstruction_seconds, evaluation_seconds=perf_counter() - start)
    return rows, metrics, timing


# Execute one configured numerical/quantum/resource case in a worker process [B03]
def _execute_case(case: dict, settings: dict, directory: Path) -> dict:
    preflight = preflight_case(case, settings)
    N, bound, Q = case['N'], case['B_max'], case['Q_for_evaluation']
    row = dict(case, **preflight, algorithm='jacobi', streaming_mode=settings['streaming_mode'],
             status='complete', bound_covers_Q=None if Q is None else Q <= bound)
    start = perf_counter()

    if case['kind'] == 'resources':
        from ..resources.models import estimate_core_resources
        report = estimate_core_resources(
            N, bound, block_bits=case['block_bits'], zero_phase=case['zero_phase'],
            gate_basis=settings['gate_basis'], connectivity=settings['connectivity'],
            max_routing_operations=settings['limits']['max_routing_operations'],
            streaming_mode=settings['streaming_mode'],
        )
        _write_json(directory / 'resource-details.json', report)
        count, depth = report['counts'], report['depth']
        row.update(
            block_bits=report['block_bits'],
            gate_basis=settings['gate_basis'],
            connectivity=settings['connectivity'],
            gate_count=count['gate_count'],
            logical_qubits=count['peak_live_logical_qubits'],
            work_qubits=report['arithmetic_work_qubits'],
            logical_depth=depth['logical_depth'],
            t_count=count['t_count'],
            known_t_count=count['known_t_count'],
            t_count_complete=count['t_count_complete'],
            unresolved_rotation_count=count['unresolved_rotation_count'],
            construction_seconds=report['construction_seconds'],
            rotation_precision=report['rotation_precision'],
            implementation=report['implementation'],
            resource_details='resource-details.json',
        )
    else:
        from ..oracle import generate_phase_table
        from ..simulation.fourier import fourier_distribution
        if case['kind'] == 'probability':
            phase_start = perf_counter()
            phases, phase_rows = generate_phase_table(N, bound, case['zero_phase'])
            row['phase_generation_seconds'] = perf_counter() - phase_start
            distribution = fourier_distribution(phases, backend=settings['fourier_backend'])
            amplitudes, probabilities = distribution.amplitudes, distribution.probabilities
            row.update(
                transform_seconds=distribution.transform_seconds,
                probability_seconds=distribution.probability_seconds,
                fourier_backend=settings['fourier_backend'],
                noncoprime_fraction=sum(r['gcd'] > 1 for r in phase_rows) / len(phase_rows),
            )
        else:
            from ..simulation.quantum_core import simulate_quantum_core
            result = simulate_quantum_core(
                N,
                bound,
                oracle_mode=settings['oracle_mode'],
                zero_phase=case['zero_phase'],
                block_bits=case['block_bits'],
                simulation_backend=settings['simulation_backend'],
                max_qubits=settings['limits']['max_dense_qubits'],
                max_branches=settings['limits']['max_branches'],
                streaming_mode=settings['streaming_mode'],
            )
            amplitudes, probabilities = result['amplitudes'], result['probabilities']
            for key in ['oracle_mode', 'simulation_backend', 'total_qubits', 'work_qubits', 'dense_statevector_qubits',
                        'ancilla_zero_probability', 'ancilla_leakage_probability']:
                row[key] = result[key]
            row['quantum_core_seconds'] = result['simulation_seconds']
            if settings['verify_quantum']:
                phases, _ = generate_phase_table(N, bound, case['zero_phase'])
                expected = fourier_distribution(phases, backend=settings['fourier_backend'])
                error = max(abs(a - b) for a, b in zip(amplitudes, expected.amplitudes))
                row['validation_max_amplitude_error'] = error
                if error > 1e-12:
                    raise ArithmeticError('Quantum distribution disagrees with numerical reference')

        outcomes, metrics, timings = _postprocess_distribution(
            N,
            bound,
            Q,
            amplitudes,
            probabilities,
        )
        row.update(metrics, **timings, normalization_error=abs(metrics['total_probability'] - 1))
        if case['shots']:
            import numpy as np
            mass = sum(probabilities)
            rng = np.random.default_rng(case['seed'])
            sampled = rng.choice(len(probabilities), size=case['shots'], p=np.asarray(probabilities) / mass)
            row.update(
                sampled_recovery_frequency=None if Q is None else sum(outcomes[y]['recover_Q'] for y in sampled) / case['shots'],
                sampled_factor_frequency=sum(outcomes[y]['nontrivial_factor'] for y in sampled) / case['shots'],
                sampled_successes=sum(outcomes[y]['nontrivial_factor'] for y in sampled),
                sampling_normalization_applied=True,
            )

    row.update(worker_compute_seconds=perf_counter() - start, fourier_sign=-1,
               input_encoding='label zero represents positive M', precision='complex128/float64')
    return row


# Terminate only the process group launched for the current managed worker [B03]
def _terminate_worker(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == 'posix':
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            if os.name == 'posix':
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        process.wait()


# Monitor a fresh process for elapsed time, aggregate RSS, and owned disk usage [B03]
def _run_worker(payload: dict, directory: Path, limits: Limits, deadline: float, run_dir: Path, output_root: Path) -> dict:
    import psutil
    directory.mkdir(parents=True, exist_ok=False)
    _write_json(directory / 'input.json', payload)
    env = os.environ.copy()
    env['PYTHONPATH'] = str(PROJECT_ROOT / 'src')
    for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        env[variable] = '1'
    start = monotonic()
    peak = 0
    status = 'complete'
    message = None

    with (directory / 'worker.log').open('w', encoding='utf-8') as log:
        process = subprocess.Popen(
            [sys.executable, '-m', 'jacobi_factoring.experiments.runner', '--worker', str(directory / 'input.json')],
            cwd=directory,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=os.name == 'posix',
        )
        try:
            while process.poll() is None:
                try:
                    managed  = psutil.Process(process.pid)
                    rss = managed.memory_info().rss + sum(child.memory_info().rss for child in managed.children(recursive=True) if child.is_running())
                    peak = max(peak, rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    rss = 0
                if monotonic() >= deadline or monotonic() - start > limits.case_seconds:
                    status, message = 'timeout', 'Worker or whole-run time budget exceeded'
                elif rss > limits.memory_mib * 1024**2:
                    status, message = 'memory_limit', 'Worker aggregate RSS exceeded budget'
                elif (
                    _directory_bytes(run_dir) > limits.disk_mib * 1024**2
                    or _directory_bytes(output_root) > limits.total_disk_mib * 1024**2
                ):
                    status, message = 'storage_limit', 'Owned output storage exceeded budget'
                if status != 'complete':
                    _terminate_worker(process)
                    break
                sleep(0.05)
        except BaseException:
            _terminate_worker(process)
            raise
    if status == 'complete' and process.returncode != 0:
        status, message = 'failed', 'Worker failed; inspect worker.log'
    path = directory / 'output.json'
    result = json.loads(path.read_text()) if status == 'complete' and path.exists() else {}
    if status == 'complete' and not path.exists():
        status, message = 'failed', 'Worker did not produce its result'
    result.update(
        status=status,
        peak_rss_bytes=peak,
        worker_wall_seconds=monotonic() - start,
        returncode=process.returncode,
    )
    if message:
        result['error'] = message
    return result


# Run a sequential TOML sweep, appending compact statistics without plotting [B03, R02]
def run_experiment(config: ExperimentConfig, *, output_root: str | Path | None = None) -> dict:
    from .statistics import append_statistic, new_run_id, provenance_record
    from .workflows import statistics_directory, managed_statistic
    import psutil
    config = validate_config(config)
    settings = config.to_dict()
    root = Path(output_root or config.output_root).expanduser()
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    root = statistics_directory(root)
    if _directory_bytes(root) > config.limits.total_disk_mib * 1024**2:
        raise ValueError('Existing statistics exceed the storage budget')
    if psutil.virtual_memory().available < 768 * 1024**2:
        raise MemoryError('Insufficient available RAM with OS headroom')
    run_id = new_run_id()
    provenance = provenance_record()
    deadline = monotonic() + config.limits.wall_seconds
    completed = 0
    rows = []
    for case in expand_cases(config):
        if monotonic() >= deadline:
            result = dict(status='not_run_budget', error='Whole-run time budget exhausted')
        else:
            try:
                preflight_case(case, settings)
                result = managed_statistic(dict(task='case', case=case, settings=settings),
                    directory=root, limits=config.limits, deadline=deadline)
            except (ValueError, MemoryError) as error:
                result = dict(status='preflight_rejected', error=str(error))
        row = dict(case, **result)
        path = append_statistic(root, config.kind, row, parameters=settings, run_id=run_id,
            case_id=case['case_id'], provenance=provenance)
        rows.append(row)
        completed += int(row['status'] == 'complete')
    return dict(
        status='complete' if completed == len(rows) else 'partial',
        run_id=run_id,
        completed_cases=completed,
        total_cases=len(rows),
        statistics_file=str(path),
        plot_status='manual_only',
    )


# Private subprocess entry; libraries and caches remain isolated to this project [B03]
def _worker_main(path: Path) -> None:
    from ..circuits import configure_quantum_caches
    configure_quantum_caches()
    payload = json.loads(path.read_text())
    if payload['task'] == 'case':
        result = _execute_case(payload['case'], payload['settings'], path.parent)
    elif payload['task'] == 'plot':
        from .plotting import plot_results
        result = dict(figures=[str(path) for path in plot_results(payload['metrics'])])
    elif payload['task'] == 'workflow':
        from ..algorithms.jacobi import simulate_jacobi_algorithm
        from ..algorithms.shor import simulate_shor_algorithm
        implementations = {'jacobi': simulate_jacobi_algorithm, 'shor': simulate_shor_algorithm}
        if payload['algorithm'] not in implementations:
            raise ValueError('Unsupported factoring workflow')
        result = implementations[payload['algorithm']](**payload['parameters'])
        if (
            payload['algorithm'] == 'jacobi'
            and result['quantum_executed']
            and payload.get('include_resources', False)
        ):
            from ..resources.models import estimate_core_resources
            result['resource_report'] = estimate_core_resources(
                result['N'],
                result['B_max'],
                streaming_mode='paper',
                block_bits=result['block_bits'],
                zero_phase=result['zero_phase'],
            )
    else:
        raise ValueError('Unknown managed worker task')
    if payload.get('statistics_only'):
        from .statistics import compact_result
        result = compact_result(result)
    _write_json(path.parent / 'output.json', result)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=Path, required=True)
    _worker_main(parser.parse_args().worker)
