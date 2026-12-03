"""Run a TOML sweep with budgets, provenance, compact metrics, and optional figures."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jacobi_factoring.experiments.config import load_config
from jacobi_factoring.experiments.runner import run_experiment


# Validate a configuration, run it, and print the final manifest location/status
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--output-root', type=Path, default=None)
    args = parser.parse_args()
    try:
        manifest = run_experiment(load_config(args.config), output_root=args.output_root)
    except (ValueError, MemoryError) as error:
        parser.error(str(error))
    print(json.dumps(manifest, indent=2))
    return 0 if manifest['status'] == 'complete' else 1

if __name__ == '__main__':
    raise SystemExit(main())
