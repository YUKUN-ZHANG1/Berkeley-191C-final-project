"""Check the files Git would share, including visible untracked files."""
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 10 * 1024 * 1024
TEXT_SUFFIXES = {'.py', '.tex', '.md', '.json', '.csv', '.toml', '.txt', '.yml', '.yaml'}
INTERMEDIATE_SUFFIXES = {
    '.aux', '.log', '.out', '.toc', '.fls', '.xdv', '.dvi', '.pyc', '.pyo',
    '.npy', '.npz', '.memmap', '.checkpoint', '.dat', '.bbl', '.blg', '.bcf',
}


# Reject Chinese in shared text, including source comments
def has_disallowed_chinese(name: str, content: str) -> bool:
    return bool(re.search(r'[\u3400-\u9fff]', content))


def main() -> int:
    result = subprocess.run(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'],
        cwd=ROOT, check=True, stdout=subprocess.PIPE,
    )
    names = sorted(set(result.stdout.decode('utf-8').split('\0')) - {''})
    errors = []
    for name in names:
        path = ROOT / name
        if not path.is_file():
            continue
        if path.is_symlink():
            errors.append(f'{name}: shared files must be regular files')
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            errors.append(f'{name}: exceeds the 10 MiB shared-file limit')
        if re.search(r'[\u3400-\u9fff]', name) or '-zh.' in name or '_zh.' in name:
            errors.append(f'{name}: use the English shared edition')
        if path.suffix.lower() in {'.tex', '.sty', '.cls', '.bib', '.bst', '.zip'}:
            errors.append(f'{name}: document source and Overleaf bundles belong outside this repository')
        if name.startswith('docs/') and path.suffix.lower() != '.pdf':
            errors.append(f'{name}: docs contains reviewed PDF exports only')
        if (
            path.suffix.lower() in INTERMEDIATE_SUFFIXES
            or name.endswith(('.synctex.gz', '.fdb_latexmk', '.run.xml'))
        ):
            errors.append(f'{name}: build or simulation intermediate')
        if any(part in {'.scratch', 'tmp', '__pycache__', '.venv'} for part in path.parts):
            errors.append(f'{name}: temporary workspace or cache')
        if name.startswith('results/') and not name.startswith(
            ('results/math-example/', 'results/simulations-2026-12-03/')
        ):
            errors.append(f'{name}: additional results need an explicit inclusion policy')
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in {'README.md', 'LICENSE'}:
            try:
                content = path.read_text(encoding='utf-8')
            except UnicodeDecodeError:
                errors.append(f'{name}: expected UTF-8 text')
            else:
                if has_disallowed_chinese(name, content):
                    errors.append(f'{name}: shared text must use the English edition')
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        return 1
    print(f'Shared-file checks passed for {len(names)} files.')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
