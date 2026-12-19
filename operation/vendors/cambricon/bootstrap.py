# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Load the Cambricon image's site packages after the -S identity boundary."""
import json
import hashlib
from importlib import metadata
import os
from pathlib import Path
import platform
import runpy
import sys

PROFILE = Path(__file__).parent / 'profiles/torch210-mlu.json'
CPU_PHASES = ('reference', 'reference-check', 'diagnose')


def configure(phase):
    if not sys.flags.no_site:
        raise RuntimeError('Cambricon worker requires -S before site hooks')
    if any(n == 'torch' or n.startswith(('torch.', 'torch_mlu')) for n in sys.modules):
        raise RuntimeError('Cambricon bootstrap started after backend import')
    profile = json.loads(PROFILE.read_text())
    if platform.python_version() != profile['python']:
        raise RuntimeError('Cambricon Python version differs from runtime profile')
    if os.environ.get('LD_PRELOAD'):
        raise RuntimeError('Cambricon does not accept a reviewed or unreviewed LD_PRELOAD')
    # The locked image's torch/torch_mlu live in the venv tree
    # /torch/venv3/pytorch/lib/python3.12/site-packages. Under -S the venv
    # prefix is not detected (sys.prefix resolves to /usr — probed
    # 2026-12-14), so the executable-relative venv base joins the standard
    # search bases; both site/dist spellings are covered.
    version_dir = 'lib/python%d.%d' % sys.version_info[:2]
    search = []
    bases = (Path(sys.prefix), Path('/usr/local'), Path(sys.executable).parent.parent)
    for leaf in ('site-packages', 'dist-packages'):
        for base in bases:
            candidate_dir = base / version_dir / leaf
            if candidate_dir.is_dir() and str(candidate_dir) not in search:
                search.append(str(candidate_dir))
    site_path = search[0] if search else Path(sys.prefix) / version_dir / 'site-packages'
    site_path = Path(site_path)
    for path in sorted(site_path.glob('*.pth')):
        for line in path.read_text().splitlines():
            if line.strip() and not line.startswith(('#', 'import ', 'import\t')):
                candidate = (site_path / line.strip()).resolve()
                if candidate.is_dir():
                    search.append(str(candidate))
    packages = {d.metadata.get('Name', '').lower().replace('_', '-'): d.version
                for d in metadata.distributions(path=search)}
    if any(packages.get(name) != version for name, version in profile['packages'].items()):
        raise RuntimeError('Cambricon package versions differ from locked Operation profile')
    sys.path.extend(p for p in search if p not in sys.path)
    cpu = phase in CPU_PHASES
    os.environ.update(USE_FLAGGEMS='0', TORCH_DEVICE_BACKEND_AUTOLOAD='0')
    if cpu:
        os.environ['MLU_VISIBLE_DEVICES'] = ''
    else:
        import site
        site.main()
    return {'python': platform.python_version(), 'executable': str(Path(sys.executable).resolve()),
            'phase': phase, 'cpu_isolated': cpu, 'site_hooks_executed': not cpu,
            'reviewed_preload': None,
            'profile_sha256': hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
            'packages': {k: packages[k] for k in profile['packages']}}


def main():
    phase = sys.argv[sys.argv.index('--phase') + 1]
    root = Path(sys.argv[sys.argv.index('--root') + 1])
    control = root / sys.argv[sys.argv.index('--serve') + 1] if '--serve' in sys.argv else root
    control.mkdir(parents=True, exist_ok=True)
    try:
        record = configure(phase)
    except Exception as exc:
        error = {'type': type(exc).__name__, 'error': str(exc)}
        if phase == 'profile-target' and os.environ.get('LD_PRELOAD'):
            error['ld_preload'] = os.environ['LD_PRELOAD']
        (control / 'bootstrap-error.json').write_text(json.dumps(error) + '\n')
        raise
    (control / 'bootstrap.json').write_text(json.dumps(record, indent=2) + '\n')
    os.environ['CAMBRICON_OPERATION_BOOTSTRAP_RECORD'] = str(control / 'bootstrap.json')
    runpy.run_path(str(Path(__file__).parents[2] / 'runtime/worker.py'), run_name='__main__')


if __name__ == '__main__':
    main()
