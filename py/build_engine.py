"""Build a TensorRT engine (.engine == .plan, just file-extension convention)
from an ONNX file via the tensorrt Python API.

We don't shell out to trtexec because the PyPI `tensorrt` wheel doesn't ship
that binary on Windows — only the Python bindings + native libs. The Python
API gives us the same result with one codepath that works both inside the
docker (Linux) image and on native Windows under uv.

Strongly-typed mode is on by default so any FP8 Q/DQ ops in the ONNX are
honoured instead of falling back to FP16/FP32. Turn it off for unquantized
FP32 ONNX where we want plain --fp16 mixed mode.

Profiles pick the right shape ranges for each ONNX in the parakeet TDT
pipeline:
  encoder  → audio_signal:1x128x{64..4096}, length:1
  decoder  → targets:1x1, target_length:1, states.1:2x1x640, onnx::Slice_3:2x1x640
  joiner   → encoder_outputs:1x1024x1, decoder_outputs:1x640x1

Engines are written with the target architecture in the filename (see gpu_arch)
because a plan built for one arch cannot be deserialized on another.

Usage:
  python3 build_engine.py --profile encoder --onnx encoder_fp8.onnx --gpu 5000
  python3 build_engine.py --profile encoder --onnx encoder.onnx --output encoder_fp16.engine --fp16 --no-strongly-typed
  python3 build_engine.py --profile decoder --onnx decoder.onnx --fp16 --no-strongly-typed
  python3 build_engine.py --profile joiner  --onnx joiner.onnx  --fp16 --no-strongly-typed
"""
import argparse
import os
import sys
import time
from pathlib import Path

from gpu_arch import (
    BACKEND_TENSORRT,
    add_gpu_argument,
    require_backend,
    resolve_gpu_arch,
    tagged_engine_name,
)


# Mel-frame bounds for the encoder. ~64 ≈ 0.64s of audio, ~4096 ≈ 41s.
ENCODER_T_MIN, ENCODER_T_OPT, ENCODER_T_MAX = 64, 512, 4096
MIN_WORKSPACE_MB = 512
VRAM_HEADROOM_MB = 768


def profile_shapes(profile: str) -> list[tuple[str, tuple, tuple, tuple]]:
    """Returns a list of (input_name, min_shape, opt_shape, max_shape)."""
    if profile == 'encoder':
        return [
            ('audio_signal',
             (1, 128, ENCODER_T_MIN),
             (1, 128, ENCODER_T_OPT),
             (1, 128, ENCODER_T_MAX)),
            ('length', (1,), (1,), (1,)),
        ]
    if profile == 'decoder':
        return [
            ('targets',         (1, 1),       (1, 1),       (1, 1)),
            ('target_length',   (1,),         (1,),         (1,)),
            ('states.1',        (2, 1, 640),  (2, 1, 640),  (2, 1, 640)),
            ('onnx::Slice_3',   (2, 1, 640),  (2, 1, 640),  (2, 1, 640)),
        ]
    if profile == 'joiner':
        return [
            ('encoder_outputs', (1, 1024, 1), (1, 1024, 1), (1, 1024, 1)),
            ('decoder_outputs', (1, 640, 1),  (1, 640, 1),  (1, 640, 1)),
        ]
    raise ValueError(f'unknown profile: {profile}')


def build(onnx_path: Path, out_path: Path, profile: str,
          strongly_typed: bool, fp16: bool, workspace_mb: int) -> None:
    # Imported here rather than at module scope so the arch check below produces the real error on a machine
    # with no TensorRT installed, instead of an ImportError that names neither the card nor the alternative.
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    flags = 0
    if strongly_typed:
        flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)

    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read(), path=str(onnx_path)):
            for i in range(parser.num_errors):
                print(parser.get_error(i), file=sys.stderr)
            raise RuntimeError(f'failed to parse {onnx_path}')

    config = builder.create_builder_config()
    effective_workspace_bytes = workspace_mb * 1024 * 1024
    try:
        from cuda.bindings import runtime as cudart
        err, free_bytes, _ = cudart.cudaMemGetInfo()
        if err == cudart.cudaError_t.cudaSuccess:
            budget_bytes = max(
                MIN_WORKSPACE_MB * 1024 * 1024,
                int(free_bytes) - VRAM_HEADROOM_MB * 1024 * 1024,
            )
            effective_workspace_bytes = min(effective_workspace_bytes, budget_bytes)
    except Exception:
        pass
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, effective_workspace_bytes)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    opt_profile = builder.create_optimization_profile()
    for name, mn, opt, mx in profile_shapes(profile):
        opt_profile.set_shape(name, mn, opt, mx)
    config.add_optimization_profile(opt_profile)

    print(f'building {profile} engine from {onnx_path}...')
    t0 = time.time()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError('build_serialized_network returned None — check the logger output above')
    elapsed = time.time() - t0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as f:
        f.write(plan)
    print(f'engine saved: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, built in {elapsed:.1f}s)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', choices=['encoder', 'decoder', 'joiner'], default='encoder')
    ap.add_argument('--onnx', default='encoder_fp8.onnx',
                    help='ONNX filename (resolved against --results-dir / --model-dir) or absolute path.')
    ap.add_argument('--output', default=None,
                    help='Engine filename (resolved against --results-dir) or absolute path. '
                         'Defaults to <onnx-stem>.engine.')
    ap.add_argument('--results-dir', default=os.environ.get('FASTVOICE_RESULTS_DIR', '/app/results'),
                    help='Where to look for custom artefacts (FP8 ONNX) and write engines.')
    ap.add_argument('--model-dir', default=os.environ.get('FASTVOICE_MODEL_DIR', '/app/model'),
                    help='Where to look for the original encoder/decoder/joiner ONNX.')
    ap.add_argument('--strongly-typed', dest='strongly_typed', action='store_true', default=True)
    ap.add_argument('--no-strongly-typed', dest='strongly_typed', action='store_false')
    ap.add_argument('--fp16', action='store_true',
                    help='Allow FP16 tactics. Use for unquantized FP32 ONNX (decoder/joiner) '
                         'together with --no-strongly-typed.')
    ap.add_argument('--workspace-mb', type=int, default=4096)
    add_gpu_argument(ap)
    args = ap.parse_args()

    # The plan is only loadable on the arch it is built on, so the arch goes in
    # the filename and the build refuses to run on a card it doesn't match.
    arch = resolve_gpu_arch(args.gpu)
    require_backend(arch, BACKEND_TENSORRT,
                    'building a TensorRT engine (the DirectML backend runs the ONNX graphs directly, '
                    'so there is nothing to build)')

    results_dir = Path(args.results_dir)
    model_dir = Path(args.model_dir)

    onnx_arg = Path(args.onnx)
    if onnx_arg.is_absolute():
        onnx_path = onnx_arg
    else:
        candidates = [results_dir / onnx_arg, model_dir / onnx_arg]
        onnx_path = next((p for p in candidates if p.exists()), candidates[0])

    if args.output:
        out_arg = Path(tagged_engine_name(args.output, arch))
        out_path = out_arg if out_arg.is_absolute() else results_dir / out_arg
    else:
        out_path = results_dir / tagged_engine_name(onnx_path.stem + '.engine', arch)

    if not onnx_path.exists():
        print(f'ERROR: ONNX not found: {onnx_path}', file=sys.stderr)
        sys.exit(2)

    build(onnx_path, out_path, args.profile,
          strongly_typed=args.strongly_typed, fp16=args.fp16,
          workspace_mb=args.workspace_mb)


if __name__ == '__main__':
    main()
