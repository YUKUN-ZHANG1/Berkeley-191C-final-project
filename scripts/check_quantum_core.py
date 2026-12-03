"""Verify the C quantum core, including D's decomposed arithmetic oracle."""

import argparse
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jacobi_factoring.simulation.quantum_core import compare_quantum_core_to_reference


# Run selected circuit/reference comparisons and expose the actual simulator
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modulus', type=int, default=45)
    parser.add_argument('--bound',type=int, default=5)
    parser.add_argument('--zero-phase', type=int, choices=[-1, 1], default=1)
    parser.add_argument('--oracle-mode', choices=['reference', 'arithmetic', 'both'], default='both')
    parser.add_argument('--simulation-backend', choices=['auto', 'statevector', 'basis_batch'], default='auto')
    parser.add_argument('--block-bits', type=int, default=None)
    parser.add_argument('--streaming-mode', choices=['baseline', 'paper'], default='baseline')
    parser.add_argument('--max-qubits', type=int, default=20)
    parser.add_argument('--max-branches', type=int, default=4096)
    parser.add_argument('--reference-backend', choices=['dft', 'fft'], default='dft')
    args = parser.parse_args()
    modes = ['reference', 'arithmetic'] if args.oracle_mode == 'both' else [args.oracle_mode]

    results = []
    try:
        for mode in modes:
            backend = args.simulation_backend
            if backend == 'auto':
                backend = 'statevector' if mode == 'reference' else 'basis_batch'
            results.append(compare_quantum_core_to_reference(
                args.modulus, args.bound, oracle_mode=mode, zero_phase=args.zero_phase,
                block_bits=args.block_bits, simulation_backend=backend,
                max_qubits=args.max_qubits, max_branches=args.max_branches,
                reference_backend=args.reference_backend,
                streaming_mode=args.streaming_mode if mode == 'arithmetic' else 'baseline',
            ))
    except (ValueError, ArithmeticError, ModuleNotFoundError) as error:
        parser.error(str(error))

    report = dict(
        python_version=platform.python_version(),
        libraries={name: importlib.metadata.version(name) for name in ['numpy', 'cirq-core', 'qualtran']},
        implementation='Elementary schoolbook baseline; not the paper optimized circuit.',
        results=results,
        checks_passed=all(result['checks_passed'] for result in results),
    )
    print(json.dumps(report, indent=2))
    return 0 if report['checks_passed'] else 1

if __name__ == '__main__':
    raise SystemExit(main())
