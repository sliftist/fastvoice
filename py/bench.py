"""Backend diagnostics for the ONNX Runtime path — the measurements the DirectML tuning is based on.

Every mode that varies the encoder's input shape runs each shape in a fresh child process, because a DirectML
session only ever gets a fast plan for the first shape it sees; measuring several shapes in one process
measures that quirk instead of the shape.

  yarn bench windows    encoder cost per fixed input window, one session per window
  yarn bench limit      largest padded window the encoder still produces valid output for
  yarn bench pipeline   per-stage timings (mel / encoder / greedy decode) over testdata
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from gpu_arch import BACKEND_DIRECTML, DML_DEVICE, add_gpu_argument, resolve_gpu_arch
from run_trt import (
    ENCODER_MAX_T_FRAMES,
    ENCODER_WINDOW_FRAMES,
    GRAPH_OPT_LEVELS,
    HOP_LEN,
    OrtDeviceDecoder,
    SAMPLE_RATE,
    encoder_steps,
    encoder_window,
    load_tokens,
    make_session,
    mel_features,
    mel_frame_count,
    tdt_greedy_decode,
    tokens_to_words,
)

REPO_DIR = Path(__file__).resolve().parent.parent

WINDOWS = (128, 256, 512, 768, 1024, 1536, 1920, 2048, 4096)
LIMIT_WINDOWS = (1024, 1408, 1536, 1792, 1920, 1984, 2016, 2048, 2560, 3072, 4096)
RUNS_PER_WINDOW = 6
WARMUP_RUNS = 3
PIPELINE_CLIPS = 12
# A clip long enough that a hypothesis is obviously right or obviously garbage.
PROBE_CLIP = 'audio0.wav'
# Greedy decoding caps at max_symbols_per_step symbols per encoder step; hitting that on every step is what a
# NaN encoder output looks like from the decoder's side.
GARBAGE_TOKENS_PER_STEP = 10

# FP8 probe: the encoder's own matmul shape (one conformer feed-forward), big enough that kernel choice, not
# dispatch overhead, decides the time.
FP8_PROBE_M, FP8_PROBE_K, FP8_PROBE_N = 1024, 1024, 4096
FP8_PROBE_RUNS = 20
FP8_PROBE_SCALE = 0.05
FP8_PROBE_BYTE = 0x38   # ~1.0 in e4m3
FP8_PROBE_OPSET = 21    # first opset with float8 QuantizeLinear/DequantizeLinear


def repo_paths(args):
    return Path(args.model_dir), Path(args.data_dir), Path(args.results_dir)


def resolve_model(args, name: str) -> Path:
    model_dir, _, results_dir = repo_paths(args)
    for candidate in (model_dir / name, results_dir / name, Path(name)):
        if candidate.exists():
            return candidate
    raise SystemExit(f'{name!r} not found under {model_dir} or {results_dir}')


def load_sessions(args, *, decoder=True):
    _, _, results_dir = repo_paths(args)
    cache = results_dir / 'ort_cache'
    opt = args.graph_opt
    encoder = make_session(str(resolve_model(args, args.encoder)), args.provider, 'bench/encoder', cache, opt)
    if not decoder:
        return encoder, None, None
    return (encoder,
            make_session(str(resolve_model(args, 'decoder.onnx')), args.provider, 'bench/decoder', cache, opt),
            make_session(str(resolve_model(args, 'joiner.onnx')), args.provider, 'bench/joiner', cache, opt))


def read_clip(data_dir: Path, name: str):
    import soundfile as sf
    samples, sr = sf.read(data_dir / name, dtype='float32')
    assert sr == SAMPLE_RATE, f'expected {SAMPLE_RATE} Hz, got {sr}'
    return samples


def run_child(args, mode: str, window: int) -> str:
    """Run one shape in its own process and return its RESULT line."""
    cmd = [sys.executable, '-u', os.path.abspath(__file__), mode,
           '--child-window', str(window),
           '--encoder', args.encoder, '--provider', args.provider,
           '--model-dir', args.model_dir, '--data-dir', args.data_dir, '--results-dir', args.results_dir]
    if args.graph_opt:
        cmd += ['--graph-opt', args.graph_opt]
    done = subprocess.run(cmd, capture_output=True, text=True)
    for line in done.stdout.splitlines():
        if line.startswith('RESULT '):
            return line[len('RESULT '):]
    tail = (done.stderr.strip().splitlines() or ['no output'])[-1]
    return f'FAILED ({tail})'


def bench_windows(args):
    if args.child_window:
        encoder, _, _ = load_sessions(args, decoder=False)
        T = args.child_window
        feats = mel_features(np.zeros(SAMPLE_RATE, dtype=np.float32), pad_to_frames=T)
        feed = {'audio_signal': feats[np.newaxis, :, :], 'length': np.array([T], dtype=np.int64)}
        for _ in range(WARMUP_RUNS):
            encoder.run(None, feed)
        times = []
        for _ in range(RUNS_PER_WINDOW):
            start = time.perf_counter()
            encoder.run(None, feed)
            times.append((time.perf_counter() - start) * 1000)
        times.sort()
        print(f'RESULT median={times[len(times) // 2]:7.1f}ms  min={times[0]:7.1f}ms')
        return

    print(f'encoder={args.encoder} provider={args.provider}: cost per fixed window, one session each')
    for window in WINDOWS:
        seconds = window * HOP_LEN / SAMPLE_RATE
        print(f'  T={window:5} ({seconds:5.1f}s)  {run_child(args, "windows", window)}')


def bench_limit(args):
    _, data_dir, _ = repo_paths(args)
    if args.child_window:
        encoder, decoder, joiner = load_sessions(args)
        tokens = load_tokens(resolve_model(args, 'tokens.txt'))
        samples = read_clip(data_dir, PROBE_CLIP)
        real_T = mel_frame_count(samples.size)
        feats = mel_features(samples, pad_to_frames=args.child_window)
        out = encoder.run(None, {
            'audio_signal': feats[np.newaxis, :, :],
            'length': np.array([feats.shape[1]], dtype=np.int64),
        })
        steps = encoder_steps(real_T)
        emitted = tdt_greedy_decode(out[0], steps, decoder, joiner)
        text, _ = tokens_to_words(emitted, tokens)
        finite = np.isfinite(out[0])
        verdict = ('all-nan' if not finite.any() else
                   'nan' if not finite.all() else
                   'garbage' if len(emitted) >= steps * GARBAGE_TOKENS_PER_STEP else 'ok')
        print(f'RESULT {verdict:<8} steps={steps:4} tokens={len(emitted):5} :: {text[:52]}')
        return

    samples = read_clip(data_dir, PROBE_CLIP)
    print(f'encoder={args.encoder} provider={args.provider}: padding {PROBE_CLIP} '
          f'({mel_frame_count(samples.size)} real frames) out to each window')
    for window in LIMIT_WINDOWS:
        print(f'  T={window:5}  {run_child(args, "limit", window)}')


def bench_pipeline(args):
    _, data_dir, _ = repo_paths(args)
    encoder, decoder, joiner = load_sessions(args)
    tokens = load_tokens(resolve_model(args, 'tokens.txt'))
    windowed = args.provider == 'dml'
    greedy = OrtDeviceDecoder(decoder, joiner, DML_DEVICE) if windowed else None

    window = args.child_window or ENCODER_WINDOW_FRAMES
    if windowed:
        warm = mel_features(np.zeros(SAMPLE_RATE, dtype=np.float32), pad_to_frames=window)
        encoder.run(None, {'audio_signal': warm[np.newaxis, :, :],
                           'length': np.array([window], dtype=np.int64)})
        print(f'warmed encoder window {window} ({window * HOP_LEN / SAMPLE_RATE:.2f}s)')

    clips = sorted(data_dir.glob('*.wav'))[:PIPELINE_CLIPS]
    print(f'{"clip":<10} {"audio":>6} {"realT":>6} {"padT":>6} {"mel":>7} {"enc":>8} {"decode":>8} {"tokens":>7}')
    totals = np.zeros(4)
    for clip in clips:
        samples = read_clip(data_dir, clip.name)
        real_T = mel_frame_count(samples.size)
        pad_to = max(window, encoder_window(real_T)) if windowed else 0

        start = time.perf_counter()
        feats = mel_features(samples, pad_to_frames=pad_to)
        t_mel = time.perf_counter() - start

        start = time.perf_counter()
        out = encoder.run(None, {
            'audio_signal': feats[np.newaxis, :, :],
            'length': np.array([feats.shape[1] if windowed else real_T], dtype=np.int64),
        })
        t_enc = time.perf_counter() - start

        enc_len = encoder_steps(real_T) if windowed else int(out[1][0])
        start = time.perf_counter()
        emitted = (greedy.run(out[0], enc_len) if greedy is not None
                   else tdt_greedy_decode(out[0], enc_len, decoder, joiner))
        t_dec = time.perf_counter() - start

        audio_s = samples.size / SAMPLE_RATE
        totals += (audio_s, t_mel, t_enc, t_dec)
        print(f'{clip.stem:<10} {audio_s:5.1f}s {real_T:6} {feats.shape[1]:6} '
              f'{t_mel*1000:6.1f}m {t_enc*1000:7.1f}m {t_dec*1000:7.1f}m {len(emitted):7}')
        del emitted

    audio_s, mel_s, enc_s, dec_s = totals
    proc_s = mel_s + enc_s + dec_s
    print(f'\ntotal {audio_s:.1f}s audio in {proc_s*1000:.0f}ms '
          f'(mel {mel_s*1000:.0f}ms, encoder {enc_s*1000:.0f}ms, decode {dec_s*1000:.0f}ms)  '
          f'RTF {proc_s/audio_s:.4f} = {audio_s/proc_s:.0f}x realtime')


def bench_fp8(args):
    """Does this backend have a real FP8 matmul, or does it just dequantize and run FP16?

    Builds the two graphs a quantized encoder is made of — a plain FP16 matmul, and the FP8 Q/DQ pattern a
    backend with FP8 support is supposed to fuse into a native FP8 matmul — and times them side by side at the
    encoder's own shapes. Native FP8 should be visibly faster than FP16; equal or slower means the Q/DQ pair is
    being executed literally, and quantizing the encoder would only cost accuracy.
    """
    import onnx
    from onnx import TensorProto, helper

    _, _, results_dir = repo_paths(args)
    scratch = results_dir / 'fp8probe'
    scratch.mkdir(parents=True, exist_ok=True)

    def build(path: Path, fp8: bool):
        w_shape = [FP8_PROBE_K, FP8_PROBE_N]
        nodes = []
        scale = helper.make_tensor('scale', TensorProto.FLOAT, [], [FP8_PROBE_SCALE])
        inits = [scale]
        if fp8:
            zero = helper.make_tensor('zero', TensorProto.FLOAT8E4M3FN, [], vals=b'\x00', raw=True)
            # Weights as raw FP8 bytes; the exact values don't matter for timing, only the type does.
            weights = helper.make_tensor(
                'w_q', TensorProto.FLOAT8E4M3FN, w_shape,
                vals=bytes([FP8_PROBE_BYTE]) * (FP8_PROBE_K * FP8_PROBE_N), raw=True)
            inits += [zero, weights]
            nodes += [
                helper.make_node('QuantizeLinear', ['x', 'scale', 'zero'], ['x_q']),
                helper.make_node('DequantizeLinear', ['x_q', 'scale', 'zero'], ['x_dq']),
                helper.make_node('DequantizeLinear', ['w_q', 'scale', 'zero'], ['w_dq']),
                helper.make_node('MatMul', ['x_dq', 'w_dq'], ['y']),
            ]
        else:
            inits.append(helper.make_tensor(
                'w', TensorProto.FLOAT, w_shape,
                vals=np.full(FP8_PROBE_K * FP8_PROBE_N, FP8_PROBE_SCALE, dtype=np.float32).tobytes(),
                raw=True))
            nodes.append(helper.make_node('MatMul', ['x', 'w'], ['y']))
        graph = helper.make_graph(
            nodes, 'fp8probe',
            [helper.make_tensor_value_info('x', TensorProto.FLOAT, [FP8_PROBE_M, FP8_PROBE_K])],
            [helper.make_tensor_value_info('y', TensorProto.FLOAT, [FP8_PROBE_M, FP8_PROBE_N])],
            inits)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', FP8_PROBE_OPSET)])
        onnx.save(model, str(path))
        return path

    x = np.random.default_rng(0).standard_normal((FP8_PROBE_M, FP8_PROBE_K), dtype=np.float32)
    print(f'matmul [{FP8_PROBE_M}x{FP8_PROBE_K}] x [{FP8_PROBE_K}x{FP8_PROBE_N}] on {args.provider}, '
          f'{FP8_PROBE_RUNS} runs')
    for label, fp8 in (('fp32/fp16', False), ('fp8 Q/DQ', True)):
        path = build(scratch / f'{"fp8" if fp8 else "plain"}.onnx', fp8)
        try:
            sess = make_session(str(path), args.provider, f'bench/{label}',
                                results_dir / 'ort_cache', args.graph_opt)
        except Exception as e:
            print(f'  {label:<10} session failed: {type(e).__name__}: {e}')
            continue
        for _ in range(WARMUP_RUNS):
            sess.run(None, {'x': x})
        start = time.perf_counter()
        for _ in range(FP8_PROBE_RUNS):
            sess.run(None, {'x': x})
        ms = (time.perf_counter() - start) * 1000 / FP8_PROBE_RUNS
        flops = 2 * FP8_PROBE_M * FP8_PROBE_K * FP8_PROBE_N
        print(f'  {label:<10} {ms:7.2f} ms/call  {flops / ms / 1e9:7.2f} TFLOP/s')


MODES = {'windows': bench_windows, 'limit': bench_limit, 'pipeline': bench_pipeline, 'fp8': bench_fp8}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=sorted(MODES))
    ap.add_argument('--encoder', default=None, help='encoder ONNX under --model-dir')
    ap.add_argument('--provider', default=None, choices=['cpu', 'cuda', 'dml'])
    ap.add_argument('--model-dir',   default=os.environ.get('FASTVOICE_MODEL_DIR', str(REPO_DIR / 'model')))
    ap.add_argument('--data-dir',    default=os.environ.get('FASTVOICE_DATA_DIR', str(REPO_DIR / 'testdata')))
    ap.add_argument('--results-dir', default=os.environ.get('FASTVOICE_RESULTS_DIR', str(REPO_DIR / 'results')))
    ap.add_argument('--graph-opt', default=None, choices=sorted(GRAPH_OPT_LEVELS),
                    help='ORT graph optimization level; lower it to keep a fusion from rewriting the graph')
    ap.add_argument('--child-window', type=int, default=0,
                    help='internal: run one window in this process instead of spawning children')
    add_gpu_argument(ap)
    args = ap.parse_args()

    arch = resolve_gpu_arch(args.gpu)
    if args.provider is None:
        args.provider = 'dml' if arch.backend == BACKEND_DIRECTML else 'cuda'
    if args.encoder is None:
        args.encoder = (arch.encoder_model_for(arch.default_precision)
                        if arch.backend == BACKEND_DIRECTML else 'encoder.onnx')
    if args.encoder.endswith('.engine'):
        raise SystemExit('bench.py measures the ONNX Runtime path; pass --encoder with an .onnx file')
    print(f'[bench] window={ENCODER_WINDOW_FRAMES} max_T={ENCODER_MAX_T_FRAMES}')
    MODES[args.mode](args)


if __name__ == '__main__':
    main()
