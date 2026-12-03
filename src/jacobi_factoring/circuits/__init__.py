"""Elementary reversible arithmetic and Jacobi oracle components."""

import os
from pathlib import Path


# Keep default plotting/JIT import caches in the project's disposable area [D00]
def configure_quantum_caches() -> None:
    root = Path(__file__).resolve().parents[3] / '.scratch/quantum-environment'
    for variable, name in [
        ('MPLCONFIGDIR', 'matplotlib'), ('NUMBA_CACHE_DIR', 'numba'), ('XDG_CACHE_HOME', 'cache'),
    ]:
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(variable, str(directory))
    os.environ.setdefault('MPLBACKEND', 'Agg')

configure_quantum_caches()
