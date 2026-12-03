"""Compose concrete core costs, labeled scaling proxies, and consistent comparisons."""
from __future__ import annotations

from time import perf_counter

from ..conventions import register_size
from .counting import Operation, count_gates, lower_operations, operations_from_bloq, operations_from_cirq
from .depth import estimate_depth, route_line


# Construct canonical inverse-QFT operations, including output-order SWAPs [J04, S04, E01]
def negative_qft_operations(ell: int) -> list[Operation]:
    if not isinstance(ell, int) or ell < 1:
        raise ValueError('ell must be positive')
    from ..circuits.fourier import build_negative_qft
    import cirq
    qubits = cirq.LineQubit.range(ell)
    return operations_from_cirq(build_negative_qft(qubits), qubit_order=qubits)


# Analyze actual operations independently of the factoring algorithm that built them [E01]
def estimate_operation_resources(operations, total_qubits: int, *, gate_basis: str = 'clifford_t',
                                 connectivity: str = 'all_to_all', max_routing_operations: int = 2_000_000) -> dict:
    lowered = lower_operations(operations, gate_basis)
    routing = dict(routing_swaps=0, layout_restored=True)
    if connectivity == 'line':
        lowered, routing = route_line(lowered, total_qubits, max_operations=max_routing_operations)
        lowered = lower_operations(lowered, gate_basis)
    elif connectivity != 'all_to_all':
        raise ValueError('connectivity must be all_to_all or line')
    count = count_gates(lowered, total_qubits, gate_basis=gate_basis)
    depth = estimate_depth(lowered, total_qubits)
    depth.update(connectivity=connectivity, **routing)
    if connectivity == 'line':
        depth['routing_model'] = 'Adjacent SWAP insertion, restored layout, followed by the selected gate lowering.'
    return dict(counts=count, depth=depth)


# Count one actual H/arithmetic-oracle/QFT call with all uncomputation present [E01]
def estimate_core_resources(N: int, bound: int, *, block_bits: int | None = None, zero_phase: int = 1,
                            gate_basis: str = 'clifford_t', connectivity: str= 'all_to_all',
                            max_routing_operations: int = 2_000_000, streaming_mode: str = 'baseline') -> dict:
    from ..circuits.jacobi import build_jacobi_phase_oracle
    start = perf_counter()
    ell, _ = register_size(bound)
    oracle = build_jacobi_phase_oracle(
        N,
        bound,
        zero_phase=zero_phase,
        block_bits=block_bits,
        streaming_mode=streaming_mode,
    )
    native = [Operation('H', (i,)) for i in range(ell)] + operations_from_bloq(oracle) + negative_qft_operations(ell)
    resources = estimate_operation_resources(native, oracle.total_bits, gate_basis=gate_basis,
        connectivity=connectivity, max_routing_operations=max_routing_operations)
    return dict(
        N=N,
        n=N.bit_length(),
        B_max=bound,
        ell=ell,
        block_bits=ell if block_bits is None else block_bits,
        zero_phase=zero_phase,
        streaming_mode=streaming_mode,
        scope='one ideal quantum core call',
        algorithm='jacobi',
        implementation='concrete_schoolbook_decomposition',
        qft_mode='exact_arbitrary_angle_CP',
        rotation_precision=None,
        uncomputation_included=True,
        arithmetic_data_qubits=ell,
        arithmetic_work_qubits=oracle.work_bits,
        **resources,
        construction_seconds=perf_counter() - start,
    )


# Evaluate concrete block-width trade-offs at a fixed N and supplied bound [E01]
def sweep_resources(N: int, bound: int, block_widths, **options) -> list[dict]:
    widths = list(block_widths)
    if not widths or len(set(widths)) != len(widths):
        raise ValueError('Use a nonempty list of distinct block widths')
    return [estimate_core_resources(N, bound, block_bits=m, **options) for m in widths]


# Return asymptotic proxies with polylog factors/constants explicitly unresolved [T02]
def paper_scaling_proxies(n: int, block_bits: int) -> dict:
    if min(n, block_bits) < 1 or block_bits > n:
        raise ValueError('Require 1 <= block_bits <= n')
    return dict(
        model_type='asymptotic_proxies_only',
        input_bits=n,
        block_bits=block_bits,
        gate_proxy=n,
        space_proxy=block_bits,
        depth_proxy=n / block_bits + block_bits,
        concrete_counts=False,
        unresolved='Polylogarithmic factors, constants, arithmetic subroutines, and rotation synthesis.',
        source='https://arxiv.org/abs/2412.12558v4',
    )


# Compare supplied concrete reports, requiring matched cost/scope assumptions [T03]
def compare_resource_reports(left: dict, right: dict) -> dict:
    if left.get('implementation') != 'concrete_schoolbook_decomposition' and not left.get('source'):
        raise ValueError('External report requires a source')
    if (
        right.get('implementation') != 'concrete_schoolbook_decomposition'
        and not right.get('source')
    ):
        raise ValueError('External report requires a source')
    for key in ['N', 'scope', 'qft_mode', 'rotation_precision', 'uncomputation_included']:
        if key not in left or key not in right or left[key] != right[key]:
            raise ValueError(f'Unmatched comparison assumption: {key}')
    for section, key in [('counts', 'gate_basis'), ('counts', 'space_model'), ('depth', 'connectivity'), ('depth', 'scheduling'), ('depth', 'durations')]:
        if (
            key not in left[section]
            or key not in right[section]
            or left[section][key] != right[section][key]
        ):
            raise ValueError(f'Unmatched comparison assumption: {section}.{key}')

    metrics = [('gate_count', 'counts', 'gate_count'), ('qubits', 'counts', 'peak_live_logical_qubits'), ('depth', 'depth', 'logical_depth')]
    ratios = {name: (left[section][key] / right[section][key] if right[section][key] else None) for name, section, key in metrics}
    complete = bool(left['counts']['t_count_complete'] and right['counts']['t_count_complete'])
    return dict(
        left_to_right_ratios=ratios,
        full_t_cost_comparable=complete,
        unresolved_left=left['counts']['unresolved_costs'],
        unresolved_right=right['counts']['unresolved_costs'],
        algorithmic_advantage_claim=False,
        note='Matched logical per-call comparison; success amplification and classical preprocessing are not compared.',
    )
