"""Import the isolated quantum dependencies and check a few basic library APIs."""

import argparse
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# Check isolated imports, gate conventions, and Qualtran/Cirq interoperability
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        parser.error('Use the project virtual environment: .venv/bin/python')

    cache = ROOT / '.scratch/quantum-environment'
    for variable, directory in [
        ('MPLCONFIGDIR', 'matplotlib'),
        ('NUMBA_CACHE_DIR', 'numba'),
        ('XDG_CACHE_HOME', 'cache'),
    ]:
        path = cache / directory
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    os.environ['MPLBACKEND'] = 'Agg'

    import numpy as np
    import cirq
    import qualtran
    from qualtran.bloqs.basic_gates import CNOT

    imports = {}
    for distribution, module in [('numpy', np), ('cirq-core', cirq), ('qualtran', qualtran)]:
        module_path = Path(module.__file__).resolve()
        if not module_path.is_relative_to(Path(sys.prefix).resolve()):
            raise RuntimeError(f'{distribution} was loaded from outside the virtual environment')
        imports[distribution] = dict(
            version=importlib.metadata.version(distribution),
            import_name=module.__name__,
            module_file=str(module_path.relative_to(ROOT)),
        )

    q0, q1 = cirq.LineQubit.range(2)
    simulator = cirq.Simulator(dtype=np.complex128)
    qubit_order = [q0, q1]

    h_state = simulator.simulate(
        cirq.Circuit(cirq.H(q0)), qubit_order=qubit_order,
    ).final_state_vector
    h_error = float(np.max(np.abs(h_state - np.array([1, 0, 1, 0]) / np.sqrt(2))))

    qft_state = simulator.simulate(
        cirq.Circuit(cirq.qft(q0, q1, inverse=True, without_reverse=False)),
        initial_state=1, qubit_order=qubit_order,
    ).final_state_vector
    expected_qft = np.exp(-2j * np.pi * np.arange(4) / 4) / 2
    qft_error = float(np.max(np.abs(qft_state - expected_qft)))

    cnot =CNOT()
    classical_ok = cnot.call_classically(ctrl=1, target=0) == (1, 1)
    adjoint_ok = cnot.adjoint().call_classically(ctrl=1, target=1) == (1, 0)
    operation, output_registers = cnot.as_cirq_op(
        qubit_manager=cirq.SimpleQubitManager(),
        ctrl=np.array([q0]), target=np.array([q1]),
    )
    cnot_state = simulator.simulate(
        cirq.Circuit(operation), initial_state=2, qubit_order=qubit_order,
    ).final_state_vector
    interop_error = float(np.max(np.abs(cnot_state - np.array([0, 0, 0, 1]))))
    wires_ok = (
        list(output_registers['ctrl']) == [q0]
        and list(output_registers['target']) == [q1]
    )
    tolerance = 1e-12
    checks = dict(
        hadamard_max_error=h_error,
        negative_qft_max_error=qft_error,
        qualtran_classical_cnot=bool(classical_ok),
        qualtran_adjoint_cnot=bool(adjoint_ok),
        qualtran_cirq_max_error=interop_error,
        qualtran_cirq_wire_mapping=bool(wires_ok),
    )
    passed = (
        max(h_error, qft_error, interop_error) <= tolerance
        and classical_ok and adjoint_ok and wires_ok
    )
    report = dict(
        python_version=platform.python_version(),
        platform=platform.system(), machine=platform.machine(),
        environment=str(Path(sys.prefix).resolve().relative_to(ROOT)),
        imports=imports, checks=checks, absolute_tolerance=tolerance,
        checks_passed=bool(passed),
        scope='Dependency/API smoke checks only; run check_quantum_core.py for C/D verification.',
    )
    encoded = json.dumps(report, indent=2) + '\n'
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding='utf-8')
    print(encoded, end='')
    return 0 if passed else 1

if __name__ == '__main__':
    raise SystemExit(main())
