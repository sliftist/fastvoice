"""`yarn sync` — install the venv for whichever GPU is in this machine.

The CUDA and DirectML dependency sets are mutually exclusive extras (see pyproject), so something has to pick one. Runs with the *system* python, before the venv exists, which is why the choice comes from the adapter names in the registry rather than from importing cuda-python or onnxruntime.

Pass an explicit extra to override: `yarn sync cuda` / `yarn sync directml`. Any further arguments go through to `uv sync`.

`ensure_extra` is the same install driven from a run command instead of by hand — see voice_launch.py. Which extra a venv currently holds is read off the files in site-packages rather than a marker this module writes, so a `uv sync` run from anywhere still gives the right answer.
"""
import subprocess
import sys
from pathlib import Path

from gpu_arch import EXTRA_CUDA, EXTRA_DIRECTML, detect_install_extra

PROJECT_DIR = Path(__file__).resolve().parent
SITE_PACKAGES = PROJECT_DIR / '.venv' / 'Lib' / 'site-packages'

# A package only the winning extra installs. `cuda` is cuda-python's import name; onnxruntime is common to both
# extras, so DirectML is identified by the native library its wheel alone ships.
EXTRA_FINGERPRINTS = {
    EXTRA_CUDA: SITE_PACKAGES / 'tensorrt',
    EXTRA_DIRECTML: SITE_PACKAGES / 'onnxruntime' / 'capi' / 'DirectML.dll',
}


def current_extra() -> str | None:
    """Which extra the venv holds right now, or None when it holds neither (or both, mid-failure)."""
    found = [extra for extra, path in EXTRA_FINGERPRINTS.items() if path.exists()]
    return found[0] if len(found) == 1 else None


def sync(extra: str, passthrough: list[str] | None = None) -> int:
    cmd = [sys.executable, '-m', 'uv', 'sync',
           '--project', str(PROJECT_DIR), '--extra', extra, *(passthrough or [])]
    print(f'+ {" ".join(cmd)}')
    return subprocess.call(cmd)


def ensure_extra(extra: str) -> None:
    """Install `extra` if the venv isn't already on it. Raises SystemExit when the install fails."""
    present = current_extra()
    if present == extra:
        return
    print(f'[gpu] venv extra {present or "none"} -> {extra}: the two are mutually exclusive, so switching '
          f'uninstalls the other one. Syncing...')
    code = sync(extra)
    if code != 0:
        raise SystemExit(code)


def main() -> int:
    args = sys.argv[1:]
    if args and args[0] in (EXTRA_CUDA, EXTRA_DIRECTML):
        extra, passthrough = args[0], args[1:]
        print(f'[gpu] extra={extra} (explicit)')
    else:
        extra, passthrough = detect_install_extra(), args

    return sync(extra, passthrough)


if __name__ == '__main__':
    sys.exit(main())
