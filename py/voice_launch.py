"""`yarn voice` — run the transcriber, installing whatever the requested GPU path needs first.

The CUDA and DirectML dependency sets can't coexist in one venv (see pyproject), and the engine files are built per architecture and precision, so a bare `voice.py` can fail two ways that have nothing to do with speech: the wrong extra is installed, or the encoder for the requested precision was never built. Both are recoverable without asking anything, so this runs with the *system* python (the venv may be about to be replaced), fixes them, and then hands off.

Everything on the command line goes through to voice.py untouched; --gpu and --precision are read here only to know which extra and which engine are wanted.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from gpu_arch import (
    AUTO,
    BACKEND_TENSORRT,
    EXTRA_CUDA,
    EXTRA_DIRECTML,
    PRECISION_FP8,
    PRECISION_FP16,
    add_gpu_argument,
    add_precision_argument,
    arch_by_name,
    detect_install_extra,
    engine_candidates,
    resolve_precision,
)
from sync import ensure_extra

PROJECT_DIR = Path(__file__).resolve().parent
VOICE_PY = PROJECT_DIR / 'voice.py'
BUILD_ENGINE_PY = PROJECT_DIR / 'build_engine.py'

# Same defaults voice.py resolves models against.
MODEL_DIR = os.environ.get('FASTVOICE_MODEL_DIR', 'D:/repos/fastvoice/model')
RESULTS_DIR = os.environ.get('FASTVOICE_RESULTS_DIR', 'D:/repos/fastvoice/results')

# How build_engine.py is invoked for each encoder precision. FP8 reads the quantized graph and stays
# strongly-typed so TRT honours its Q/DQ nodes; FP16 hands TRT the unquantized graph and lets its own builder
# do the lowering.
ENCODER_BUILD_ARGS = {
    PRECISION_FP8: ['--onnx', 'encoder_fp8.onnx'],
    PRECISION_FP16: ['--onnx', 'encoder.onnx', '--output', 'encoder_fp16.engine',
                     '--fp16', '--no-strongly-typed'],
}


def required_extra(gpu_value: str) -> str:
    if gpu_value == AUTO:
        return detect_install_extra()
    arch = arch_by_name(gpu_value)
    return EXTRA_CUDA if arch.backend == BACKEND_TENSORRT else EXTRA_DIRECTML


def venv_run(script: Path, args: list[str]) -> int:
    cmd = [sys.executable, '-m', 'uv', '--project', str(PROJECT_DIR), 'run',
           'python', '-u', str(script), *args]
    return subprocess.call(cmd)


def ensure_encoder(gpu_value: str, precision_value: str) -> None:
    """Build the encoder engine for this precision if it isn't on disk yet.

    Only the encoder: it is the one artefact that varies with --precision, and the one a new precision leaves
    missing. A missing decoder/joiner is a fresh checkout, which voice.py reports with the build command.
    """
    if gpu_value == AUTO:
        # Which engine file is wanted depends on the arch, and detecting that needs the CUDA stack that was
        # just installed — so the build is left to voice.py's own error path in the auto case.
        return
    arch = arch_by_name(gpu_value)
    if arch.backend != BACKEND_TENSORRT:
        return
    precision = resolve_precision(arch, precision_value)
    name = arch.encoder_model_for(precision)
    searched = [Path(d) / c for c in engine_candidates(name, arch) for d in (RESULTS_DIR, MODEL_DIR)]
    if any(p.exists() for p in searched):
        return
    print(f'[gpu] {precision} encoder for {arch.name} not built yet (looked at {searched}); building it once '
          f'now — this takes a few minutes.')
    code = venv_run(BUILD_ENGINE_PY, [
        '--model-dir', MODEL_DIR, '--results-dir', RESULTS_DIR,
        '--profile', 'encoder', '--gpu', gpu_value, *ENCODER_BUILD_ARGS[precision],
    ])
    if code != 0:
        raise SystemExit(code)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, add_help=False)
    add_gpu_argument(ap)
    add_precision_argument(ap)
    known, _ = ap.parse_known_args()

    ensure_extra(required_extra(known.gpu))
    ensure_encoder(known.gpu, known.precision)
    return venv_run(VOICE_PY, sys.argv[1:])


if __name__ == '__main__':
    sys.exit(main())
