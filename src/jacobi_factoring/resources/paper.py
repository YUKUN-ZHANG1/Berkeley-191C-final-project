"""Measured streaming costs and explicitly conditional Theorem 4.1 growth models."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from ..circuits._gates import ReversibleBloq
from ..circuits.arithmetic import build_multiply_accumulate, build_signed_jacobi
from ..circuits.paper_streaming import _paper_round_parts
from ..circuits.streaming import build_streaming_reduction
from .counting import operations_from_bloq
from .models import estimate_operation_resources

PAPER_SOURCE = 'https://arxiv.org/html/2412.12558v4#S4'


@dataclass(frozen=True)
class SubroutineCost:
    """A sourced subroutine cost at one block width, with unknown fields left None.
    [T02]
    """
    block_bits: int
    gates: int | None
    depth: int | None
    qubits: int | None
    gate_basis: str
    source: str

    # Reject unsourced, negative, or mixed-unit subroutine records [E01]
    def __post_init__(self) -> None:
        if (
            type(self.block_bits) is not int
            or self.block_bits < 1
            or not self.source
            or self.gate_basis not in ('native', 'clifford_t')
        ):
            raise ValueError('Subroutine width, basis and source are required')
        if any(value is not None and (type(value) is not int or value < 0)
               for value in (self.gates, self.depth, self.qubits)):
            raise ValueError('Subroutine costs must be nonnegative integers or None')


# Evaluate conditional big-O growth terms, not concrete resource counts [T02]
def theorem41_model(n: int, block_bits: int, multiplication: SubroutineCost | None = None,
                    jacobi: SubroutineCost | None = None) -> dict:
    m = block_bits
    if type(n) is not int or type(m) is not int or not 1 <= m <= n:
        raise ValueError('Require integer 1 <= block_bits <= n')
    if any(cost is not None and cost.block_bits != m for cost in (multiplication, jacobi)):
        raise ValueError('Subroutine costs must use the requested block width')
    if multiplication and jacobi and multiplication.gate_basis != jacobi.gate_basis:
        raise ValueError('Do not mix gate bases in one growth model')
    log_m = (m - 1).bit_length()
    blocks = (n + m - 1) // m
    growth = dict(gates=None, depth=None, qubits=None)
    if multiplication and jacobi:
        if multiplication.gates is not None and jacobi.gates is not None:
            growth['gates'] = blocks * multiplication.gates + jacobi.gates + m * log_m
        if multiplication.depth is not None and jacobi.depth is not None:
            growth['depth'] = (blocks + log_m) * multiplication.depth + jacobi.depth + log_m**2
        if multiplication.qubits is not None and jacobi.qubits is not None:
            growth['qubits'] = max(multiplication.qubits, jacobi.qubits)
    return dict(
        model_type='conditional_inside_big_O_terms',
        concrete_counts=False,
        source=PAPER_SOURCE,
        n=n,
        block_bits=m,
        formulas=dict(gates='O((n/m)*G_mult(m)+G_Jac(m)+m*log(m))',
            depth='O((n/m+log(m))*D_mult(m)+D_Jac(m)+log(m)^2)',
            qubits='O(max(S_mult(m),S_Jac(m)))'),
        rounding='Growth values use ceil(n/m) and ceil(log2(m)); no hidden constant is fixed.',
        substituted_growth_terms=growth,
        multiplication=asdict(multiplication) if multiplication else None,
        jacobi=asdict(jacobi) if jacobi else None,
        fast_instantiation=dict(gates='O-tilde(n)', depth='O-tilde(n/m+m)', qubits='O-tilde(m)',
            implemented=False, source='https://arxiv.org/html/2412.12558v4#S4.SS2'),
        unresolved=['Hidden constants and polylogarithmic factors.',
            'Concrete fast reversible multiplication/Jacobi and reciprocal implementations.',
            'Full-core QFT approximation/rotation-synthesis error budget.'],
    )


# Measure our actual baseline primitives as sourced inputs to the conditional model [E01]
def measured_subroutine_costs(block_bits: int, *, gate_basis: str = 'native') -> tuple[SubroutineCost, SubroutineCost]:
    m = block_bits
    result = []
    for component, name in [(build_multiply_accumulate(m, 2 * m), 'build_multiply_accumulate(m,2*m)'),
                            (build_signed_jacobi(m + 1, m), 'build_signed_jacobi(m+1,m)')]:
        report = estimate_operation_resources(operations_from_bloq(component), component.total_bits, gate_basis=gate_basis)
        result.append(SubroutineCost(
            m,
            report['counts']['gate_count'],
            report['depth']['logical_depth'],
            report['counts']['peak_live_logical_qubits'],
            gate_basis,
            'Measured project circuits/arithmetic.py:' + name + '; schoolbook baseline; includes uncomputation.',
        ))
    return tuple(result)


# Count actual stage operations and expose the reusable window/control contract [E01]
def profile_paper_round(N_block: int, block_bits: int, *, gate_basis: str = 'native') -> dict:
    component, stages = _paper_round_parts(N_block, block_bits)
    previous, rows = 0, []
    for name, end in stages:
        part = ReversibleBloq(
            name,
            component.registers,
            component.gates[previous:end],
            component.work_bits,
        )
        report = estimate_operation_resources(operations_from_bloq(part), part.total_bits, gate_basis=gate_basis)
        rows.append(dict(stage=name, elementary_gates=end - previous, **report))
        previous = end
    return dict(
        N_block=N_block,
        block_bits=block_bits,
        source=PAPER_SOURCE,
        model_type='measured_gate_decomposition',
        concrete_counts=True,
        total_qubits=component.total_bits,
        scratch_qubits=component.work_bits,
        window_qubits=2 * block_bits,
        control_qubits=block_bits,
        stages=rows,
        stage_depths_are_not_additive='Independent stage schedules; full depth is scheduled on the complete sequence.',
        cleanup='Valid domain: control and high half are zero after every round; no measurements or reset.',
        arithmetic='Schoolbook; scratch depends on block width, not the number of streamed blocks.',
    )


# Measure both implementations at identical input, padded width and gate basis [T03]
def compare_streaming_reductions(N: int, block_bits: int, width: int, *, gate_basis: str = 'native') -> dict:
    implementations = {}
    for mode in ('baseline', 'paper'):
        component = build_streaming_reduction(N, block_bits, width, mode=mode)
        report = estimate_operation_resources(operations_from_bloq(component), component.total_bits, gate_basis=gate_basis)
        implementations[mode] = dict(work_qubits=component.work_bits, **report)
    return dict(
        N=N,
        block_bits=block_bits,
        width=width,
        gate_basis=gate_basis,
        scope='one reversible signed-remainder reduction, including cleanup',
        model_type='measured_gate_decompositions',
        concrete_counts=True,
        implementations=implementations,
    )


# Return conservative bounds for the implemented arithmetic, not the fast theory [T01]
def implementation_complexity(n: int, block_bits: int, ell: int) -> dict:
    if any(type(v) is not int or v < 1 for v in (n, block_bits, ell)) or ell > block_bits:
        raise ValueError('Require positive widths with ell<=block_bits')
    m = block_bits
    padded = max(m, ((n + m - 1) // m) * m)
    return dict(
        model_type='source_derived_conservative_upper_bounds',
        tight_bounds_claimed=False,
        n=n,
        padded_bits=padded,
        block_bits=m,
        ell=ell,
        rounds=padded // m - 1,
        multiply_accumulate_exact_ccx=sum((2 * m - i - j)**2 for i in range(m) for j in range(m)),
        quantum_gate_upper='O((ceil(n/m)-1)*m^4 + m^3 + ell^2)',
        quantum_space_upper='O(m^3) logical qubits with retained Boolean expression history',
        quantum_depth_upper='At most gate count; same conservative polynomial upper bound',
        inverse_precomputation='O(m^3) Boolean gates/work nodes; performed once per oracle computation',
        short_binary_jacobi='O(m^2) Boolean gates/work nodes',
        loop_round='O(m^4) gates, dominated by the explicitly compiled multiply-accumulate',
        qft='Exact QFT: O(ell^2) operations; Fourier approximation optimization is not implemented',
        classical_basis_simulation=dict(M='2^ell',
            time='O(G*ceil(M/w) + Q*M + ell^2*M), ignoring integer-index bookkeeping',
            memory='O(G + Q*ceil(M/w) + M), where w is the Python-integer limb width',
            warning='Classical simulation is exponential in ell; this is not a polynomial-time classical factoring claim'),
        source='Current circuits/arithmetic.py, circuits/_gates.py and simulation/quantum_core.py; audit in external report',
    )
