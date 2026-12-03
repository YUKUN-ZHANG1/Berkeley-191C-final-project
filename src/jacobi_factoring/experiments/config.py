"""Strict TOML configuration and separate bound/instance/block-width sweeps."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
import tomllib


@dataclass(frozen=True)
class Limits:
    """Conservative local execution budgets; RSS enforcement uses a polling monitor.
    [C03]
    """
    memory_mib: int = 2048
    wall_seconds: int = 3600
    case_seconds: int = 300
    disk_mib: int = 64
    total_disk_mib: int = 45 * 1024
    max_register_qubits: int = 18
    max_dft_size: int = 2048
    max_branches: int = 4096
    max_dense_qubits: int = 20
    max_routing_operations: int = 2_000_000
    max_cases: int = 128


@dataclass(frozen=True)
class Instance:
    """Public N/bounds and optional truth Q used only after candidates are selected.
    [B01]
    """
    N: int
    bounds: tuple[int, ...]
    Q: int | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    """Resolved experiment settings, independent of their TOML source spelling. [B01]"""
    name: str
    kind: str
    sweep: str
    instances: tuple[Instance, ...]
    zero_phases: tuple[int, ...] = (1,)
    block_bits: tuple[int, ...] = ()
    fourier_backend: str = 'fft'
    oracle_mode: str = 'reference'
    simulation_backend: str = 'statevector'
    streaming_mode: str = 'baseline'
    gate_basis: str = 'clifford_t'
    connectivity: str = 'all_to_all'
    save_distributions: bool = False
    verify_quantum: bool = True
    plot: bool = False
    shots: int = 0
    seed: int = 191
    output_root: str = '.scratch/statistics'
    limits: Limits = field(default_factory=Limits)
    source_path: str | None = None

    # Return JSON-serializable resolved settings for provenance and workers [B01]
    def to_dict(self) -> dict:
        return asdict(self)


# Validate integer settings without accidentally accepting bool as int [B01]
def _integer(value, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


# Reject inconsistent axes, unused settings, unsupported modes, and unsafe budgets [B01]
def validate_config(config: ExperimentConfig) -> ExperimentConfig:
    if not re.fullmatch(r'[A-Za-z0-9_-]+', config.name):
        raise ValueError('Use an ASCII experiment name without path separators')
    if (
        config.kind not in ('probability', 'quantum', 'resources')
        or config.sweep not in ('bound', 'instance', 'block_width')
    ):
        raise ValueError('Invalid experiment kind or sweep axis')
    if not config.instances:
        raise ValueError('At least one instance is required')
    if config.sweep in ('bound', 'block_width') and len(config.instances) != 1:
        raise ValueError('A bound/block-width sweep must hold N fixed')
    if (
        config.sweep == 'instance'
        and any(len(instance.bounds) != 1 for instance in config.instances)
    ):
        raise ValueError('An instance sweep uses one supplied bound per instance')
    if (
        config.sweep == 'block_width'
        and (config.kind != 'resources' or not config.block_bits or len(config.instances[0].bounds) != 1)
    ):
        raise ValueError('Block-width sweeps require resources, one bound, and explicit block_bits')
    if (
        config.fourier_backend not in ('dft', 'fft')
        or config.oracle_mode not in ('reference', 'arithmetic')
    ):
        raise ValueError('Invalid Fourier backend or oracle mode')
    if (
        config.simulation_backend not in ('statevector', 'basis_batch')
        or (config.oracle_mode == 'reference' and config.simulation_backend == 'basis_batch')
    ):
        raise ValueError('basis_batch requires the arithmetic oracle')
    if (
        config.gate_basis not in ('native', 'clifford_t')
        or config.connectivity not in ('all_to_all', 'line')
    ):
        raise ValueError('Invalid resource basis or connectivity')
    if config.streaming_mode not in ('baseline', 'paper'):
        raise ValueError('Streaming mode must be baseline or paper')
    if config.streaming_mode == 'paper' and (config.kind == 'probability' or
            (config.kind == 'quantum' and config.oracle_mode != 'arithmetic')):
        raise ValueError('Paper streaming requires a resource experiment or arithmetic oracle')
    if (
        not config.zero_phases
        or len(set(config.zero_phases)) != len(config.zero_phases)
        or any(type(p) is not int or p not in (-1, 1) for p in config.zero_phases)
    ):
        raise ValueError('zero_phases must contain distinct +/-1 integers')
    if config.block_bits and config.kind == 'probability':
        raise ValueError('Probability experiments do not use arithmetic block_bits')
    if config.block_bits and config.kind == 'quantum' and config.oracle_mode == 'reference':
        raise ValueError('Reference-table experiments do not use arithmetic block_bits')
    if len(set(config.block_bits)) != len(config.block_bits):
        raise ValueError('block_bits must be distinct')
    if config.sweep != 'block_width' and len(config.block_bits) > 1:
        raise ValueError('Vary block_bits only in a block_width sweep')
    for m in config.block_bits:
        _integer(m, 'block_bits')
    for name in ('save_distributions', 'verify_quantum', 'plot'):
        if type(getattr(config, name)) is not bool:
            raise ValueError(f'{name} must be boolean')
    _integer(config.shots, 'shots', 0)
    _integer(config.seed, 'seed', 0)
    if config.shots > 1_000_000 or (config.kind == 'resources' and config.shots):
        raise ValueError('Sampling is limited to 1,000,000 shots and is not a resource experiment')
    if not isinstance(config.output_root, str) or not config.output_root:
        raise ValueError('output_root must be a nonempty path string')

    for name, value in asdict(config.limits).items():
        _integer(value,f'limits.{name}')
    if config.limits.memory_mib > 8192 or config.limits.wall_seconds > 86400:
        raise ValueError('Keep memory <=8 GiB and wall time <=24 hours for this local baseline')
    if (
        config.limits.disk_mib > config.limits.total_disk_mib
        or config.limits.total_disk_mib > 45 * 1024
    ):
        raise ValueError('Keep per-run storage within a total budget <=45 GiB')
    if config.limits.max_register_qubits > 24 or config.limits.max_dense_qubits > 26:
        raise ValueError('Requested in-memory register limit is too large')

    for instance in config.instances:
        _integer(instance.N, 'N', 3)
        if (
            instance.N % 2 == 0
            or not instance.bounds
            or len(set(instance.bounds)) != len(instance.bounds)
        ):
            raise ValueError('Use odd N and nonempty distinct bounds')
        if instance.Q is not None:
            _integer(instance.Q, 'Q', 2)
            if not 1 < instance.Q < instance.N or instance.N % instance.Q:
                raise ValueError('Evaluation Q must be a nontrivial divisor of N')
        for bound in instance.bounds:
            _integer(bound, 'bound')
            ell = (bound * bound).bit_length()
            if ell > config.limits.max_register_qubits:
                raise ValueError('Bound exceeds max_register_qubits')
            if any(m < ell for m in config.block_bits):
                raise ValueError('Arithmetic block_bits must cover the Fourier input width')
    if len(expand_cases(config)) > config.limits.max_cases:
        raise ValueError('Sweep exceeds max_cases')
    return config


# Read TOML, reject unknown keys, normalize defaults, and validate the result [B01]
def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path).resolve()
    document = tomllib.loads(path.read_text(encoding='utf-8'))
    if set(document) - {'experiment', 'limits', 'instances'}:
        raise ValueError('Unknown top-level TOML key')
    if (
        not isinstance(document.get('experiment', {}), dict)
        or not isinstance(document.get('limits', {}), dict)
    ):
        raise ValueError('experiment and limits must be TOML tables')
    settings = dict(document.get('experiment', {}))
    if not isinstance(document.get('instances'), list):
        raise ValueError('Use [[instances]] TOML tables')
    default_bounds = settings.pop('bounds', [])
    allowed = set(ExperimentConfig.__dataclass_fields__) - {'instances', 'limits', 'source_path'}
    if (
        set(settings) - allowed
        or set(document.get('limits', {})) - set(Limits.__dataclass_fields__)
    ):
        raise ValueError('Unknown experiment or limit setting')
    instances = []
    for raw in document['instances']:
        if not isinstance(raw, dict) or set(raw) - {'N', 'Q', 'bounds'} or 'N' not in raw:
            raise ValueError('Invalid instance setting')
        bounds = raw.get('bounds', default_bounds)
        if not isinstance(bounds, list):
            raise ValueError('bounds must be an array of integers')
        instances.append(Instance(raw['N'], tuple(bounds), raw.get('Q')))
    for name in ('zero_phases', 'block_bits'):
        if name in settings:
            if not isinstance(settings[name], list):
                raise ValueError(f'{name} must be an array of integers')
            settings[name] = tuple(settings[name])
    try:
        config = ExperimentConfig(
            instances=tuple(instances),
            limits=Limits(**document.get('limits', {})),
            source_path=str(path),
            **settings,
        )
    except TypeError as error:
        raise ValueError(f'Missing or invalid configuration: {error}') from error
    return validate_config(config)


# Expand a deterministic sweep while keeping truth factors separate from decisions [B01]
def expand_cases(config: ExperimentConfig) -> list[dict]:
    cases = []
    widths = config.block_bits or (None,)
    for instance in config.instances:
        for bound in instance.bounds:
            for zero_phase in config.zero_phases:
                for block_bits in widths:
                    cases.append(dict(
                        case_id= f'case-{len(cases):04d}',
                        kind=config.kind,
                        sweep=config.sweep,
                        N=instance.N,
                        B_max=bound,
                        Q_for_evaluation=instance.Q,
                        zero_phase=zero_phase,
                        block_bits=block_bits,
                        seed=config.seed + len(cases),
                        shots=config.shots,
                    ))
    return cases
