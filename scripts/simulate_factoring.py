"""Single/batch factoring simulation; append statistics only, never auto-plot."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jacobi_factoring.experiments.config import Limits
from jacobi_factoring.experiments.statistics import DEFAULT_STATISTICS_DIR
from jacobi_factoring.experiments.workflows import (
    WorkflowSpec,
    load_workflow_batch,
    plan_workflow,
    run_workflows,
    validate_spec,
)


# Run or preview a single case or batch [B01, B02, B03, R02]
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('algorithm', nargs='?', choices=['jacobi', 'shor'])
    parser.add_argument('--batch', type=Path, help='TOML [defaults] and [[cases]]')
    parser.add_argument('--N', type=int)
    parser.add_argument('--bound', type=int)
    parser.add_argument('--base', type=int)
    parser.add_argument('--shots', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--skip-preprocessing', action='store_true')
    parser.add_argument('--block-bits', type=int)
    parser.add_argument('--max-qubits', type=int)
    parser.add_argument('--max-branches', type=int)
    parser.add_argument('--zero-phase', type=int, choices=[-1, 1])
    parser.add_argument('--resources', action='store_true')
    parser.add_argument('--memory-mib', type=int, default=1024)
    parser.add_argument('--time-seconds', type=int, default=120, help='Per-case budget')
    parser.add_argument('--batch-seconds', type=int, help='Whole invocation budget; default per-case budget times cases')
    parser.add_argument(
        '--statistics-dir',
        '--output-root',
        dest='statistics_dir',
        type=Path,
        default=DEFAULT_STATISTICS_DIR,
    )
    parser.add_argument('--dry-run', action='store_true', help='Show simulator scale without running or writing results')
    args = parser.parse_args()
    names = ('N', 'bound', 'base', 'shots', 'seed', 'block_bits', 'max_qubits', 'max_branches', 'zero_phase')
    try:
        if args.batch:
            if (
                args.algorithm
                or any(getattr(args, name) is not None for name in names)
                or args.skip_preprocessing
                or args.resources
            ):
                parser.error('Set per-case parameters in batch TOML; CLI budget/output flags still apply')
            specs = load_workflow_batch(args.batch)
        else:
            if args.algorithm is None or args.N is None:
                parser.error('Choose an algorithm and --N, or use --batch')
            values = {name: getattr(args, name) for name in names if getattr(args, name) is not None}
            specs = [
                validate_spec(
                    WorkflowSpec(
                        algorithm=args.algorithm,
                        preprocessing=not args.skip_preprocessing,
                        resources=args.resources,
                        **values,
                    )
                )
            ]
        if args.dry_run:
            print(json.dumps(dict(cases=[plan_workflow(spec) for spec in specs]), indent=2))
            return 0
        total = args.batch_seconds if args.batch_seconds is not None else args.time_seconds * len(specs)
        if (
            not 256 <= args.memory_mib <= 8192
            or not 1 <= args.time_seconds <= 3600
            or not 1 <= total <= 86400
        ):
            parser.error('Use 256..8192 MiB, 1..3600 seconds per case and 1..86400 seconds per batch')
        limits = Limits(memory_mib=args.memory_mib, case_seconds=args.time_seconds, wall_seconds=total)

        # Print one compact JSON statistics line after each case
        def show(row):
            keys = ('algorithm', 'N', 'status', 'quantum_executed', 'factor_probability', 'sampled_factor_frequency',
                  'worker_wall_seconds', 'peak_rss_bytes', 'statistics_file', 'error')
            print(json.dumps({key: row[key] for key in keys if key in row}), flush=True)

        summary = run_workflows(
            specs,
            statistics_dir=args.statistics_dir,
            limits=limits,
            on_result=show,
        )
    except (ValueError, MemoryError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(summary))
    return 0 if summary['status'] == 'complete' else 1

if __name__ == '__main__':
    raise SystemExit(main())
