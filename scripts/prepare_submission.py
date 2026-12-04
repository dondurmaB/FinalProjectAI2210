#!/usr/bin/env python3
"""Build submission.zip from an explicit list of project paths, without changing source files.

Uses only the Python standard library. Raw data, private workspace settings, study material,
cached predictions and model weights are intentionally outside the package allowlist.
"""
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    'README.md', 'SUBMISSION.md', 'requirements.txt', '.gitignore',
    'run_local.sh', 'run_all.sh', 'run_all.sbatch',
    'DECISIONS.md', 'REPORT_NUMBERS.md', 'GENERATION_NOTES.md', 'PLAN.md',
    'data/CHECKSUMS.sha256',
)
DIRECTORIES = (
    'src', 'configs', 'tests', 'notebooks', 'jobs', 'scripts', 'docs',
    'experiments', 'results/tables', 'results/figures', 'data/splits',
)
SKIP_PARTS = {'__pycache__', '.ipynb_checkpoints', '.pytest_cache', '.DS_Store'}
SKIP_SUFFIXES = {'.pyc', '.pyo', '.lock'}


def project_files():
    paths = [ROOT / name for name in FILES]
    for name in DIRECTORIES:
        folder = ROOT / name
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        paths.extend(p for p in folder.rglob('*') if p.is_file())
    selected = []
    for path in sorted(set(paths)):
        relative = path.relative_to(ROOT)
        if SKIP_PARTS.intersection(relative.parts) or path.suffix in SKIP_SUFFIXES:
            continue
        if path.is_symlink():
            raise ValueError(f'Refusing to bundle a symlink: {relative}')
        if not path.is_file():
            raise FileNotFoundError(path)
        selected.append(path)
    return selected


def main():
    output = ROOT / 'submission.zip'
    temporary = output.with_suffix('.zip.tmp')
    files = project_files()
    manifest = ''.join(
        f'{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n'
        for p in files
    )
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            archive.write(path, 'EventFlow/' + path.relative_to(ROOT).as_posix())
        archive.writestr('EventFlow/PACKAGE_MANIFEST.sha256', manifest)
    with ZipFile(temporary) as archive:
        corrupt = archive.testzip()
        if corrupt is not None:
            raise RuntimeError(f'Corrupt archive entry: {corrupt}')
        assert len(archive.namelist()) == len(files) + 1
        for line in manifest.splitlines():
            digest, relative = line.split('  ', 1)
            if sha256(archive.read('EventFlow/' + relative)).hexdigest() != digest:
                raise RuntimeError(f'Hash mismatch: {relative}')
    temporary.replace(output)
    digest = sha256(output.read_bytes()).hexdigest()
    output.with_suffix('.zip.sha256').write_text(f'{digest}  {output.name}\n')
    print(f'Created {output.name}: {len(files)} project files + manifest, '
          f'{output.stat().st_size / 1024**2:.2f} MiB')
    print(f'SHA-256: {digest}')


if __name__ == '__main__':
    main()
