"""Manually plot saved simulation statistics; this command never runs simulations."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jacobi_factoring.experiments.statistics import DEFAULT_STATISTICS_DIR, KINDS
from jacobi_factoring.experiments.plotting import plot_statistics


# Select existing type CSVs and export separate PNG/PDF figures on demand
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--statistics-dir', type=Path, default=DEFAULT_STATISTICS_DIR)
    parser.add_argument('--types', '--type', nargs='+', choices=sorted(KINDS))
    parser.add_argument('--files', type=Path, nargs='+')
    parser.add_argument('--x', choices=['N', 'B_max', 'block_bits', 'shots'], default='N')
    parser.add_argument('--quantum-only', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.files and args.types:
        parser.error('Choose --files or --types')
    paths = args.files or [args.statistics_dir /f'{kind}.csv' for kind in (args.types or sorted(KINDS))
                       if (args.statistics_dir /f'{kind}.csv').exists()]
    if not paths:
        parser.error('No statistics CSV exists; run simulations first')
    output = args.output_dir or args.statistics_dir.parent / 'plots'
    try:
        figures = plot_statistics(paths, output, x=args.x, quantum_only=args.quantum_only)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(dict(figures=[str(path) for path in figures]), indent=2))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
