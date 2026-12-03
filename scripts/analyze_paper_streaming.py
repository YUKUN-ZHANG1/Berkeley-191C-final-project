"""Measure bounded streaming-component sweeps and append statistics without plotting."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jacobi_factoring.resources.paper import compare_streaming_reductions
from jacobi_factoring.experiments.statistics import DEFAULT_STATISTICS_DIR, append_statistic, new_run_id, provenance_record
from jacobi_factoring.experiments.workflows import statistics_directory


# Compare small real component circuits; store only scalar metrics in resources.csv
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--block-bits', type=int, default=3)
    parser.add_argument('--blocks', type=int, nargs='+', default=[2, 3, 4, 6])
    parser.add_argument(
        '--statistics-dir',
        '--output-root',
        dest='statistics_dir',
        type=Path,
        default=DEFAULT_STATISTICS_DIR,
    )
    args = parser.parse_args()
    if (
        not 1 <= args.block_bits <= 5
        or not args.blocks
        or any(not 2 <= b <= 8 for b in args.blocks)
        or len(set(args.blocks)) != len(args.blocks)
    ):
        parser.error('Use block_bits in 1..5 and distinct block counts in 2..8')
    directory = statistics_directory(args.statistics_dir)
    provenance = provenance_record()
    run_id = new_run_id()
    m = args.block_bits
    for index, blocks in enumerate(sorted(args.blocks)):
        width = blocks * m
        started = perf_counter()
        comparison = compare_streaming_reductions(2**width - 1, m, width)
        for mode, report in comparison['implementations'].items():
            row = dict(
                status='complete',
                algorithm='jacobi',
                N=comparison['N'],
                block_bits=m,
                streaming_mode=mode,
                scope='streaming reduction only; N=2^width-1; includes cleanup',
                gate_basis='native',
                connectivity='all_to_all',
                gate_count=report['counts']['gate_count'],
                total_logical_qubits=report['counts']['peak_live_logical_qubits'],
                work_qubits=report['work_qubits'],
                logical_depth=report['depth']['logical_depth'],
                worker_compute_seconds=perf_counter() - started,
            )
            file = append_statistic(
                directory,
                'resources',
                row,
                parameters=dict(block_bits=m, width=width),
                run_id=run_id,
                case_id= f'{index}-{mode}',
                provenance=provenance,
            )
            print(json.dumps(dict(row, statistics_file=str(file))))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
