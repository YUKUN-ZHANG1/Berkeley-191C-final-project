"""Locked append-only CSV statistics, shared by single runs, batches, and plots."""
from __future__ import annotations

import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_STATISTICS_DIR = ROOT / '.scratch/statistics'
KINDS = {'jacobi', 'shor', 'probability', 'quantum', 'resources'}
FIELDS = (
    'schema_version', 'run_id', 'case_id', 'timestamp_utc', 'kind', 'algorithm', 'status', 'N', 'B_max',
    'block_bits', 'ell', 'M', 'shots', 'seed', 'preprocessing', 'quantum_executed', 'base', 'base_selection',
    'zero_phase', 'streaming_mode', 'oracle_mode', 'simulation_backend', 'scope', 'exit_stage',
    'factor_probability', 'sampled_factor_frequency', 'sampled_successes', 'recovery_probability',
    'sampled_recovery_frequency', 'total_probability', 'normalization_error', 'logical_quantum_calls',
    'simulation_qubits', 'total_logical_qubits', 'work_qubits', 'gate_count', 'logical_depth', 't_count',
    'known_t_count', 't_count_complete', 'gate_basis', 'connectivity', 'qft_mode',
    'peak_rss_bytes', 'worker_wall_seconds', 'worker_compute_seconds', 'error',
    'source_hash', 'git_commit', 'git_dirty', 'python', 'software', 'parameters', 'candidate_histogram', 'details',
)
JSON_FIELDS = {'software', 'parameters', 'candidate_histogram', 'details'}
NUMBER_FIELDS = {'schema_version', 'N', 'B_max', 'block_bits', 'ell', 'M', 'shots', 'seed', 'base', 'zero_phase',
    'factor_probability', 'sampled_factor_frequency', 'sampled_successes', 'recovery_probability',
    'sampled_recovery_frequency', 'total_probability', 'normalization_error', 'logical_quantum_calls',
    'simulation_qubits', 'total_logical_qubits', 'work_qubits', 'gate_count', 'logical_depth', 't_count',
    'known_t_count', 'peak_rss_bytes', 'worker_wall_seconds', 'worker_compute_seconds'}
BOOL_FIELDS = {'preprocessing', 'quantum_executed', 't_count_complete', 'git_dirty'}


# Keep scalar statistics and the candidate histogram; discard raw arrays [R02]
def compact_result(result: dict) -> dict:
    compact = {
        key: value
        for key, value in result.items()
        if value is None or isinstance(value, (str, int, float, bool))
    }
    for source, target in [
        ('logical_qubits', 'total_logical_qubits'),
        ('total_qubits', 'total_logical_qubits'),
        ('dense_statevector_qubits', 'simulation_qubits'),
    ]:
        if source in compact:
            compact.setdefault(target, compact.pop(source))
    if 'candidate_histogram' in result:
        compact['candidate_histogram'] = result['candidate_histogram']
    report = result.get('resource_report')
    if report:
        counts, depth = report['counts'], report['depth']
        compact.update(
            gate_count=counts['gate_count'],
            total_logical_qubits=counts['peak_live_logical_qubits'],
            work_qubits=report['arithmetic_work_qubits'],
            logical_depth=depth['logical_depth'],
            t_count=counts['t_count'],
            known_t_count=counts['known_t_count'],
            t_count_complete=counts['t_count_complete'],
            gate_basis=counts['gate_basis'],
            connectivity=depth['connectivity'],
        )
    if compact.get('quantum_executed') is False:
        compact.setdefault('total_logical_qubits', 0)
    return compact


# Record source hashes, Git state and package versions [R02]
def provenance_record() -> dict:
    digest = hashlib.sha256()
    for folder in ('src', 'scripts'):
        for path in sorted((ROOT / folder).rglob('*.py')):
            digest.update(str(path.relative_to(ROOT)).encode())
            digest.update(path.read_bytes())
    versions = {}
    for package in ('numpy', 'cirq-core', 'qualtran', 'matplotlib', 'psutil', 'sympy'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    record = dict(source_hash=digest.hexdigest(), python=sys.version.split()[0], software=versions)
    try:
        record['git_commit'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        record['git_dirty'] = bool(
            subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True)
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        record.update(git_commit=None, git_dirty=None)
    return record


@contextmanager
# Lock the CSV so readers and writers see complete rows [R02]
def _locked_file(path: Path, *, write: bool):
    import fcntl
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+' if write else 'r', newline='', encoding='utf-8') as file:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        try:
            yield file
        finally:
            fcntl.flock(file.fileno(), fcntl.LOCK_UN)


# Append one execution record to the fixed CSV for its simulation type [R02]
def append_statistic(
    directory: str | Path,
    kind: str,
    result: dict,
    *,
    parameters: dict,
    run_id: str,
    case_id: str,
    provenance: dict,
) -> Path:
    if kind not in KINDS:
        raise ValueError('Unknown statistics kind')
    path = Path(directory) /f'{kind}.csv'
    compact = compact_result(result)
    row = dict(
        schema_version=1,
        run_id=run_id,
        case_id=case_id,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        kind=kind,
        parameters=parameters,
        **provenance,
    )
    row.update({key: value for key, value in compact.items() if key in FIELDS})
    row['details'] = {key: value for key, value in compact.items() if key not in FIELDS}
    encoded = {}
    for key in FIELDS:
        value = row.get(key)
        if value is None:
            encoded[key] = ''
        elif isinstance(value, str):
            encoded[key] = value
        else:
            encoded[key] = json.dumps(value, allow_nan=False, sort_keys=True)
    with _locked_file(path, write=True) as file:
        file.seek(0)
        header = next(csv.reader(file), None)
        if header and tuple(header) != FIELDS:
            raise ValueError('Statistics CSV schema does not match; choose a new directory')
        file.seek(0, 2)
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if header is None:
            writer.writeheader()
        writer.writerow(encoded)
        file.flush()
    return path


# Read a locked CSV snapshot, preserving unknown costs as None [R02]
def read_statistics(path: str | Path) -> list[dict]:
    with _locked_file(Path(path), write=False) as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError('Unsupported statistics CSV schema')
        rows = []
        for raw in reader:
            row = {}
            for key,  value in raw.items():
                if value in ('', None):
                    row[key] = None
                elif key in JSON_FIELDS | NUMBER_FIELDS | BOOL_FIELDS:
                    row[key] = json.loads(value)
                else:
                    row[key] = value
            rows.append(row)
    return rows


# Return a unique identifier for one single/batch invocation [R02]
def new_run_id() -> str:
    return uuid.uuid4().hex
