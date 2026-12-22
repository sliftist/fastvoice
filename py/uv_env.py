"""Run uv against this project with the right virtualenv for the OS: `python py/uv_env.py <uv args>`.

The checkout can be shared between Windows and Linux on a dual-boot machine. Windows keeps the default py/.venv; Linux puts its venv on the local disk, because a venv cannot serve both systems and uv would otherwise wipe the Windows one. Set UV_PROJECT_ENVIRONMENT to override. Runs with the system python, before any venv exists.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
REPO_DIR = PROJECT_DIR.parent


def venv_dir() -> Path:
    override = os.environ.get('UV_PROJECT_ENVIRONMENT')
    if override:
        return Path(override)
    if sys.platform == 'win32':
        return PROJECT_DIR / '.venv'
    data_home = os.environ.get('XDG_DATA_HOME') or Path.home() / '.local' / 'share'
    return Path(data_home) / 'fastvoice' / 'venv'


def site_packages() -> Path:
    if sys.platform == 'win32':
        return venv_dir() / 'Lib' / 'site-packages'
    return next(venv_dir().glob('lib/python3*/site-packages'), venv_dir() / 'lib' / 'site-packages')


def uv_call(args: list[str]) -> int:
    """Run `uv --project py <args>`, preferring a uv binary and falling back to the pip-installed module."""
    uv = shutil.which('uv')
    base = [uv] if uv else [sys.executable, '-m', 'uv']
    env = {**os.environ, 'UV_PROJECT_ENVIRONMENT': str(venv_dir())}
    return subprocess.call([*base, '--project', str(PROJECT_DIR), *args], env=env)


if __name__ == '__main__':
    try:
        sys.exit(uv_call(sys.argv[1:]))
    except KeyboardInterrupt:
        sys.exit(130)
