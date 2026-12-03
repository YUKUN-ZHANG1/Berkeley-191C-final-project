"""Small single/batch workflow plans and sequential statistics-only execution."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile
from time import monotonic
import tomllib

from ..conventions import register_size
from .config import Limits
from .statistics import (
    DEFAULT_STATISTICS_DIR,
    ROOT,
    append_statistic,
    compact_result,
    new_run_id,
    provenance_record,
)


@dataclass(frozen=True)
class WorkflowSpec:
    """Parameters for one factoring attempt. [B01]"""
    algorithm: str
    N: int
    bound: int | None = None
    base: int | None = None
    shots: int = 1024
    seed: int = 191
    preprocessing: bool = True
    block_bits: int | None = None
    max_qubits: int = 20
    max_branches: int = 4096
    zero_phase: int = 1
    resources: bool = False

    # Pass only relevant public parameters to the selected workflow [B01]
    def parameters(self) -> dict:
        values = asdict(self)
        for key in ('algorithm', 'resources'):
            values.pop(key)
        irrelevant = (
            ('base',)
            if self.algorithm == 'jacobi'
            else ('bound', 'block_bits', 'max_branches', 'zero_phase')
        )
        for key in irrelevant:
            values.pop(key)
        return values


# Validate a case without building its circuit [B01]
def validate_spec(spec: WorkflowSpec) -> WorkflowSpec:
    from ..algorithms._common import validate_workflow
    validate_workflow(spec.N, spec.shots, spec.seed)
    if (
        spec.algorithm not in ('jacobi', 'shor')
        or type(spec.preprocessing) is not bool
        or type(spec.resources) is not bool
    ):
        raise ValueError('Choose jacobi/shor and boolean preprocessing/resources')
    if type(spec.max_qubits) is not int or not 1 <= spec.max_qubits <= 22:
        raise ValueError('max_qubits must lie in 1..22')
    if type(spec.max_branches) is not int or not 1 <= spec.max_branches <= 65536:
        raise ValueError('max_branches must lie in 1..65536')
    if spec.algorithm == 'jacobi':
        if type(spec.bound) is not int or not 1 <= spec.bound <= spec.N or spec.base is not None:
            raise ValueError('Jacobi requires 1<=bound<=N and no Shor base')
        ell, _ = register_size(spec.bound)
        if spec.block_bits is not None and (
            type(spec.block_bits) is not int or spec.block_bits < ell
        ):
            raise ValueError('block_bits must cover the label width')
        if type(spec.zero_phase) is not int or spec.zero_phase not in (-1, 1):
            raise ValueError('zero_phase must be +/-1')
    elif spec.bound is not None or spec.block_bits is not None or spec.zero_phase != 1:
        raise ValueError('Shor does not use bound, block_bits, or a Jacobi zero phase')
    elif spec.base is not None and (type(spec.base) is not int or not 2 <= spec.base < spec.N):
        raise ValueError('Shor base must lie in 2..N-1')
    return spec


# Read and validate TOML defaults and cases [B01]
def load_workflow_batch(path: str | Path) -> list[WorkflowSpec]:
    document = tomllib.loads(Path(path).read_text(encoding='utf-8'))
    if set(document) - {'defaults', 'cases'} or not isinstance(document.get('defaults', {}), dict):
        raise ValueError('Batch TOML uses [defaults] and [[cases]] only')
    cases = document.get('cases')
    if not isinstance(cases, list) or not 1 <= len(cases) <= 128:
        raise ValueError('A batch needs 1..128 [[cases]] tables')
    try:
        specs = [WorkflowSpec(**(document.get('defaults', {}) | case)) for case in cases]
    except (TypeError, ValueError) as error:
        raise ValueError(f'Invalid batch setting: {error}') from error
    return [validate_spec(spec) for spec in specs]


# Preview simulator size without constructing circuits [B02]
def plan_workflow(spec: WorkflowSpec) -> dict:
    validate_spec(spec)
    n = spec.N.bit_length()
    if spec.algorithm == 'shor':
        qubits = 3 * n
        fits = qubits <= spec.max_qubits
        scale = dict(
            statevector_qubits=qubits,
            statevector_complex_entries= f'2^{qubits}',
            statevector_bytes_lower_bound=16 * 2**qubits if qubits <= 62 else None,
            quantum_path_fits=fits,
            full_decomposed_workspace_known=False,
        )
    else:
        ell, M = register_size(spec.bound)
        m = spec.block_bits or ell
        fits = ell <= spec.max_qubits and M <= spec.max_branches and m <= 12
        scale = dict(
            ell=ell,
            M=M,
            block_bits=m,
            basis_branches=M,
            data_statevector_bytes_lower_bound=16 * M,
            quantum_path_fits=fits,
            oracle_workspace='Requires construction; baseline Boolean workspace can grow as O(m^3).',
        )
    return dict(
        algorithm=spec.algorithm,
        N=spec.N,
        shots=spec.shots,
        preprocessing=spec.preprocessing,
        may_exit_classically=spec.preprocessing,
        **scale,
        note='Lower bounds exclude interpreter, gates, temporary arrays and work planes. Shots reuse one ideal distribution.',
    )


# Choose a statistics directory outside shared results and documents [R02]
def statistics_directory(directory: str | Path) -> Path:
    path = Path(directory).expanduser().resolve()
    for protected in (ROOT / 'results', ROOT / 'docs'):
        if path == protected or protected in path.parents:
            raise ValueError('Use a scratch or external statistics directory')
    path.mkdir(parents=True, exist_ok=True)
    return path


# Run an isolated worker and clean its temporary files [B03]
def managed_statistic(
    payload: dict, *, directory: Path, limits: Limits, deadline: float
) -> dict:
    from .runner import _run_worker
    with tempfile.TemporaryDirectory(prefix='.simulation-', dir=directory.parent) as temporary:
        run = Path(temporary)
        try:
            result = _run_worker(
                dict(payload, statistics_only=True),
                run / 'worker',
                limits,
                deadline,
                run,
                directory,
            )
        except (ValueError, MemoryError) as error:
            result = dict(status='preflight_rejected', error=str(error))
        if result.get('status') == 'failed':
            log = run / 'worker/worker.log'
            if log.exists():
                with log.open('rb') as file:
                    file.seek(max(0, log.stat().st_size - 1600))
                    result['error'] = (
                        result.get('error', '')
                        + '\n'
                        + file.read().decode('utf-8', errors='replace')
                    )
        return compact_result(result)


# Run sequential cases and append statistics, without plotting [B03, R02]
def run_workflows(
    specs: list[WorkflowSpec],
    *,
    statistics_dir: str | Path = DEFAULT_STATISTICS_DIR,
    limits: Limits | None = None,
    on_result=None,
) -> dict:
    if not specs or len(specs) > 128:
        raise ValueError('Use 1..128 workflow cases')
    for spec in specs:
        validate_spec(spec)
    limits = limits or Limits(memory_mib=1024, case_seconds=120, wall_seconds=120 * len(specs))
    if any(type(value) is not int or value < 1 for value in asdict(limits).values()):
        raise ValueError('Execution limits must be positive integers')
    if (
        limits.memory_mib > 8192
        or limits.wall_seconds > 86400
        or limits.disk_mib > limits.total_disk_mib
        or limits.total_disk_mib > 45 * 1024
    ):
        raise ValueError('Execution limits exceed the local memory/time/storage budget')
    directory = statistics_directory(statistics_dir)
    from .runner import _directory_bytes
    if _directory_bytes(directory) > limits.total_disk_mib * 1024**2:
        raise ValueError('Existing statistics exceed the storage budget')
    import psutil
    if psutil.virtual_memory().available < 768 * 1024**2:
        raise MemoryError('Insufficient available RAM with OS headroom')
    provenance = provenance_record()
    run_id = new_run_id()
    deadline = monotonic() + limits.wall_seconds
    completed = 0
    files = set()
    for index, spec in enumerate(specs):
        plan = plan_workflow(spec)
        if monotonic() >= deadline:
            result = dict(status='not_run_budget', error='Batch time budget exhausted')
        elif not spec.preprocessing and not plan['quantum_path_fits']:
            result = dict(
                status='preflight_rejected',
                error='Quantum path exceeds configured state/branch/block-width limits',
            )
        else:
            parameters = spec.parameters()
            payload = dict(
                task='workflow',
                algorithm=spec.algorithm,
                parameters=parameters,
                include_resources=spec.resources,
            )
            result = managed_statistic(
                payload, directory=directory, limits=limits, deadline=deadline
            )
        result = {
            **dict(
                algorithm=spec.algorithm,
                N=spec.N,
                B_max=spec.bound,
                shots=spec.shots,
                seed=spec.seed,
                preprocessing=spec.preprocessing,
                zero_phase=spec.zero_phase if spec.algorithm == 'jacobi' else None,
                block_bits=plan.get('block_bits'),
            ),
            **result,
        }
        case_id = f'case-{index:04d}'
        statistics_file = append_statistic(
            directory,
            spec.algorithm,
            result,
            parameters=dict(case=asdict(spec), limits=asdict(limits)),
            run_id=run_id,
            case_id=case_id,
            provenance=provenance,
        )
        completed += int(result['status'] == 'complete')
        files.add(str(statistics_file))
        if on_result:
            on_result(
                dict(result, statistics_file=str(statistics_file), run_id=run_id, case_id=case_id)
            )
    return dict(
        run_id=run_id,
        status='complete' if completed == len(specs) else 'partial',
        completed_cases=completed,
        total_cases=len(specs),
        statistics_files=sorted(files),
        plotting='manual_only',
    )
