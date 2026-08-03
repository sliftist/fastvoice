"""Parakeet TDT 0.6B v2 runner using ONNX Runtime with TensorRT EP.

Replaces the sherpa-onnx-based run_test.py for the TRT path. Same CLI shape:
   --provider {cuda,trt}   pick ORT execution provider
   --encoder FILE          encoder ONNX (under /app/model)
   --label NAME            label for results JSON
   --data-dir DIR          manifest + WAVs

Implements:
- 128-mel feature extraction matching NeMo Conformer's AudioToMelSpectrogramPreprocessor.
- TDT (token-and-duration transducer) greedy decoding directly against the three ONNX models.
- BPE detokenization via tokens.txt (SentencePiece-style with U+2581 word-boundary).
"""
import argparse
import ctypes
import json
import re
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import jiwer

from gpu_arch import add_gpu_argument, engine_candidates, resolve_gpu_arch

# NeMo Conformer preprocessor params (parakeet-tdt-0.6b-v2 uses these exactly).
SAMPLE_RATE = 16000
N_MELS = 128
WIN_LEN_S = 0.025
HOP_LEN_S = 0.010
N_FFT = 512
PREEMPH = 0.97
MEL_FMIN = 0.0
MEL_FMAX = SAMPLE_RATE / 2
LOG_EPS = 2 ** -24
NORMALIZE = 'per_feature'
DITHER = 0.0  # nemo default 1e-5; we use 0 for determinism

# TDT model layout (joiner output of dim 1030).
VOCAB_SIZE = 1024
BLANK_ID = 1024            # last token slot
NUM_TOKEN_LOGITS = 1025    # vocab + blank
DURATIONS = [0, 1, 2, 3, 4]
NUM_DURATION_LOGITS = len(DURATIONS)

# Decoder state shape.
PRED_HIDDEN = 640
PRED_LAYERS = 2

# How many seconds of audio to read per chunk-not-used (we run one utterance at a time).


def build_mel_filterbank():
    """Slaney-style mel filterbank, same convention as torchaudio / NeMo."""
    import librosa
    fb = librosa.filters.mel(
        sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS,
        fmin=MEL_FMIN, fmax=MEL_FMAX, htk=False, norm='slaney',
    )
    return fb.astype(np.float32)


_MEL_FB = None
def mel_features(samples: np.ndarray) -> np.ndarray:
    """Compute log-mel features in NeMo's per-feature-normalized format.

    Returns shape (n_mels, n_frames), float32. The encoder ONNX expects (B=1, n_mels, T).
    """
    global _MEL_FB
    if _MEL_FB is None:
        _MEL_FB = build_mel_filterbank()

    if PREEMPH > 0:
        samples = np.concatenate([samples[:1], samples[1:] - PREEMPH * samples[:-1]])

    win_len = int(round(WIN_LEN_S * SAMPLE_RATE))
    hop_len = int(round(HOP_LEN_S * SAMPLE_RATE))

    import librosa
    stft = librosa.stft(
        samples, n_fft=N_FFT, hop_length=hop_len, win_length=win_len,
        window='hann', center=True, pad_mode='reflect',
    )
    power = (stft.real ** 2 + stft.imag ** 2).astype(np.float32)
    mel = _MEL_FB @ power
    log_mel = np.log(mel + LOG_EPS)

    if NORMALIZE == 'per_feature':
        mean = log_mel.mean(axis=1, keepdims=True)
        std = log_mel.std(axis=1, keepdims=True)
        log_mel = (log_mel - mean) / (std + 1e-5)

    return log_mel.astype(np.float32)


def load_tokens(path: Path) -> list[str]:
    toks = [''] * (VOCAB_SIZE + 1)
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        parts = line.rsplit(' ', 1)
        if len(parts) != 2:
            continue
        sym, idx = parts[0], int(parts[1])
        toks[idx] = sym
    return toks


def detok(token_ids: list[int], toks: list[str]) -> str:
    pieces = [toks[i] for i in token_ids if 0 <= i < len(toks)]
    text = ''.join(pieces).replace('▁', ' ').strip()
    return text


def tokens_to_words(emissions: list[tuple[int, int]], toks: list[str]) -> tuple[str, list[dict]]:
    """Turn a sequence of (token_id, encoder_step_t) emissions into a hypothesis
    string + per-word timestamps. A new word begins whenever a piece starts with
    the SentencePiece word-boundary marker U+2581 ('▁'). Encoder step t maps to
    audio seconds via ENC_STEP_SECONDS (subsampling 8 × hop 10 ms = 80 ms).
    """
    words: list[dict] = []
    cur_chars: list[str] = []
    cur_start_t = 0
    cur_end_t = 0

    def flush():
        if not cur_chars:
            return
        words.append({
            'word': ''.join(cur_chars),
            'start': cur_start_t * ENC_STEP_SECONDS,
            # +1 so the word's end-time covers the encoder frame that produced its last token.
            'end': (cur_end_t + 1) * ENC_STEP_SECONDS,
        })

    for tok_id, t_enc in emissions:
        if not (0 <= tok_id < len(toks)):
            continue
        piece = toks[tok_id]
        if piece.startswith('▁') or not cur_chars:
            flush()
            cur_chars = [piece.lstrip('▁')]
            cur_start_t = t_enc
            cur_end_t = t_enc
        else:
            cur_chars.append(piece)
            cur_end_t = t_enc
    flush()

    text = ' '.join(w['word'] for w in words).strip()
    return text, words


class TRTEngineRunner:
    """Minimal wrapper around a pre-built TensorRT engine, exposing a `.run(feeds)`
    method compatible with ort.InferenceSession.run.

    Device buffers and the CUDA stream are persistent and reused across calls;
    a buffer only grows when an input/output needs more bytes than last time.
    For static-shape engines (decoder, joiner) that means cudaMalloc happens
    exactly once per tensor over the entire run.
    """

    def __init__(self, engine_path: str, label: str):
        import tensorrt as trt
        from cuda.bindings import runtime as cudart
        self._trt = trt
        self._cudart = cudart
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(engine_path, 'rb') as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f'failed to deserialize engine {engine_path}')
        self.context = self.engine.create_execution_context()
        self.input_names: list[str] = []
        self.output_names: list[str] = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)
        print(f'[{label}] engine inputs={self.input_names} outputs={self.output_names}')

        # Persistent CUDA stream and device-buffer cache.
        err, self.stream = cudart.cudaStreamCreate()
        assert err == cudart.cudaError_t.cudaSuccess, err
        # name -> (device_ptr, capacity_bytes)
        self._buffers: dict[str, tuple[int, int]] = {}

    def __del__(self):
        cudart = getattr(self, '_cudart', None)
        if cudart is None:
            return
        for ptr, _ in getattr(self, '_buffers', {}).values():
            cudart.cudaFree(ptr)
        if getattr(self, 'stream', None) is not None:
            cudart.cudaStreamDestroy(self.stream)

    @staticmethod
    def _trt_to_np_dtype(trt_dtype):
        import tensorrt as trt
        mapping = {
            trt.DataType.FLOAT: np.float32,
            trt.DataType.HALF: np.float16,
            trt.DataType.INT8: np.int8,
            trt.DataType.INT32: np.int32,
            trt.DataType.BOOL: bool,
            trt.DataType.INT64: np.int64,
        }
        return mapping.get(trt_dtype, np.float32)

    def _ensure_buffer(self, name: str, nbytes: int) -> int:
        """Grow-or-keep a device buffer for `name`; returns its current device ptr."""
        cur = self._buffers.get(name)
        if cur is not None and cur[1] >= nbytes:
            return cur[0]
        if cur is not None:
            self._cudart.cudaFree(cur[0])
        err, ptr = self._cudart.cudaMalloc(nbytes)
        assert err == self._cudart.cudaError_t.cudaSuccess, err
        ptr_int = int(ptr)
        self._buffers[name] = (ptr_int, nbytes)
        return ptr_int

    def run(self, _output_names, feeds: dict[str, np.ndarray]):
        """ORT-compatible: returns outputs in the order self.output_names."""
        cudart = self._cudart
        stream = self.stream

        # Set input shapes (TRT needs these before we can query output shapes for dynamic engines).
        for name in self.input_names:
            arr = feeds[name]
            ok = self.context.set_input_shape(name, tuple(arr.shape))
            if not ok:
                raise RuntimeError(f'set_input_shape failed for {name} {arr.shape}')

        # Stage inputs H→D into reused device buffers.
        for name in self.input_names:
            arr = np.ascontiguousarray(feeds[name])
            ptr = self._ensure_buffer(name, arr.nbytes)
            err, = cudart.cudaMemcpyAsync(
                ptr, arr.ctypes.data, arr.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, stream,
            )
            assert err == cudart.cudaError_t.cudaSuccess, err
            self.context.set_tensor_address(name, ptr)

        # Allocate output host arrays + bind reused device buffers.
        outputs: list[tuple[np.ndarray, int]] = []
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            dtype = self._trt_to_np_dtype(self.engine.get_tensor_dtype(name))
            out_host = np.empty(shape, dtype=dtype)
            ptr = self._ensure_buffer(name, out_host.nbytes)
            self.context.set_tensor_address(name, ptr)
            outputs.append((out_host, ptr))

        # Run + stage outputs D→H.
        ok = self.context.execute_async_v3(stream)
        if not ok:
            raise RuntimeError('execute_async_v3 returned False')
        for arr, ptr in outputs:
            err, = cudart.cudaMemcpyAsync(
                arr.ctypes.data, ptr, arr.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, stream,
            )
            assert err == cudart.cudaError_t.cudaSuccess, err
        err, = cudart.cudaStreamSynchronize(stream)
        assert err == cudart.cudaError_t.cudaSuccess, err

        return [arr for arr, _ in outputs]


def make_session(model_path: str, provider: str, label: str, cache_dir: Path) -> ort.InferenceSession:
    if provider == 'trt':
        cache_dir.mkdir(parents=True, exist_ok=True)
        providers = [
            ('TensorrtExecutionProvider', {
                'device_id': 0,
                'trt_fp16_enable': True,
                'trt_engine_cache_enable': True,
                'trt_engine_cache_path': str(cache_dir),
                'trt_timing_cache_enable': True,
                'trt_max_workspace_size': 4 * 1024 * 1024 * 1024,
            }),
            'CUDAExecutionProvider',
            'CPUExecutionProvider',
        ]
    elif provider == 'cuda':
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    else:
        providers = ['CPUExecutionProvider']

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(model_path, sess_options=so, providers=providers)
    print(f'[{label}] {Path(model_path).name} loaded on {sess.get_providers()[0]}')
    return sess


# Encoder frame rate: hop is 10 ms, subsampling 8 → one encoder step = 80 ms.
ENC_STEP_SECONDS = 0.08


def tdt_greedy_decode_device(
    encoder: 'TRTEngineRunner',
    decoder: 'TRTEngineRunner',
    joiner: 'TRTEngineRunner',
    enc_len: int,
    max_symbols_per_step: int = 10,
) -> list[tuple[int, int]]:
    """TDT greedy decoding with encoder output, LSTM state, decoder/joiner
    activations all kept on the GPU between steps. Per step we copy:
       - 1 int32 H→D (the next token id, only when it changes)
       - 2 int32 D→H (argmax token + duration indices)

    Everything else stays resident. The encoder output is transposed once via
    cupy to [B, T, D] so a slice at time t is a contiguous pointer offset and
    the joiner's `encoder_outputs` binding only changes by an offset per step.
    """
    import cupy as cp
    from cuda.bindings import runtime as cudart

    # All three runners share a single stream so we get free pipelining of
    # decoder → joiner → cupy argmax inside a step. We attach cupy to it via
    # ExternalStream so cp.argmax issues on the same stream.
    stream_handle = int(encoder.stream)
    # NB: the protocol-based Stream.from_external wants an object exposing
    # __cuda_stream__; we have a raw handle so we use the deprecated-but-working
    # ExternalStream. Filter the warning so it doesn't clutter every run.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        cp_stream = cp.cuda.ExternalStream(stream_handle)

    # Wrap the encoder's output device buffer as a cupy array (no copy).
    enc_shape = tuple(encoder.context.get_tensor_shape('outputs'))   # [1, 1024, T]
    T_enc_buf = enc_shape[2]
    enc_ptr, _ = encoder._buffers['outputs']
    enc_mem = cp.cuda.UnownedMemory(enc_ptr, 1 * 1024 * T_enc_buf * 4, owner=encoder)
    enc_arr = cp.ndarray(enc_shape, dtype=cp.float32,
                         memptr=cp.cuda.MemoryPointer(enc_mem, 0))
    with cp_stream:
        # [1, 1024, T] → contiguous [1, T, 1024] so per-step slice is a pointer + offset.
        enc_T = cp.ascontiguousarray(enc_arr.transpose(0, 2, 1))     # [1, T_enc, 1024]
    enc_T_ptr = int(enc_T.data.ptr)
    enc_step_bytes = 1024 * 4

    # Persistent decoder/joiner state. cupy gives us device allocation + numpy-ish API.
    with cp_stream:
        h = cp.zeros((PRED_LAYERS, 1, PRED_HIDDEN), dtype=cp.float32)
        c = cp.zeros((PRED_LAYERS, 1, PRED_HIDDEN), dtype=cp.float32)
        targets = cp.full((1, 1), BLANK_ID, dtype=cp.int32)
        target_length = cp.array([1], dtype=cp.int32)
        dec_out = cp.empty((1, PRED_HIDDEN, 1), dtype=cp.float32)
        dec_h_new = cp.empty((PRED_LAYERS, 1, PRED_HIDDEN), dtype=cp.float32)
        dec_c_new = cp.empty((PRED_LAYERS, 1, PRED_HIDDEN), dtype=cp.float32)
        dec_prednet_lens = cp.empty((1,), dtype=cp.int32)
        joiner_out = cp.empty((1, 1, 1, 1030), dtype=cp.float32)

    # One-time TRT binding: shapes + tensor addresses. Stays valid because we
    # reuse the same device buffers for every step.
    dec_ctx = decoder.context
    dec_ctx.set_input_shape('targets', (1, 1))
    dec_ctx.set_input_shape('target_length', (1,))
    dec_ctx.set_input_shape('states.1', (2, 1, PRED_HIDDEN))
    dec_ctx.set_input_shape('onnx::Slice_3', (2, 1, PRED_HIDDEN))
    dec_ctx.set_tensor_address('targets', int(targets.data.ptr))
    dec_ctx.set_tensor_address('target_length', int(target_length.data.ptr))
    dec_ctx.set_tensor_address('states.1', int(h.data.ptr))
    dec_ctx.set_tensor_address('onnx::Slice_3', int(c.data.ptr))
    dec_ctx.set_tensor_address('outputs', int(dec_out.data.ptr))
    dec_ctx.set_tensor_address('prednet_lengths', int(dec_prednet_lens.data.ptr))
    dec_ctx.set_tensor_address('states', int(dec_h_new.data.ptr))
    dec_ctx.set_tensor_address('162', int(dec_c_new.data.ptr))

    join_ctx = joiner.context
    join_ctx.set_input_shape('encoder_outputs', (1, 1024, 1))
    join_ctx.set_input_shape('decoder_outputs', (1, PRED_HIDDEN, 1))
    join_ctx.set_tensor_address('decoder_outputs', int(dec_out.data.ptr))
    join_ctx.set_tensor_address('outputs', int(joiner_out.data.ptr))

    # Pinned host scratch for the 1 int32 we write per step and the 2 we read.
    err, host_token_ptr = cudart.cudaMallocHost(4)
    assert err == cudart.cudaError_t.cudaSuccess, err
    err, host_argmax_ptr = cudart.cudaMallocHost(8)
    assert err == cudart.cudaError_t.cudaSuccess, err

    host_token_view = np.frombuffer(
        (ctypes.c_int32 * 1).from_address(int(host_token_ptr)), dtype=np.int32, count=1,
    )
    host_argmax_view = np.frombuffer(
        (ctypes.c_int32 * 2).from_address(int(host_argmax_ptr)), dtype=np.int32, count=2,
    )

    try:
        emitted: list[tuple[int, int]] = []
        t = 0
        symbols_at_t = 0
        prev_token = BLANK_ID

        while t < enc_len:
            # Re-point joiner's encoder slice at time t. set_tensor_address is host-side and cheap.
            join_ctx.set_tensor_address('encoder_outputs', enc_T_ptr + t * enc_step_bytes)

            # Run decoder, then joiner, on our stream.
            ok = dec_ctx.execute_async_v3(stream_handle)
            if not ok:
                raise RuntimeError('decoder execute_async_v3 failed')
            ok = join_ctx.execute_async_v3(stream_handle)
            if not ok:
                raise RuntimeError('joiner execute_async_v3 failed')

            # Argmax token + duration on-device, copy two ints back to pinned host.
            with cp_stream:
                logits = joiner_out.reshape(-1)
                token_d = cp.argmax(logits[:NUM_TOKEN_LOGITS]).astype(cp.int32)
                dur_d = cp.argmax(logits[NUM_TOKEN_LOGITS:]).astype(cp.int32)
            err, = cudart.cudaMemcpyAsync(
                int(host_argmax_ptr), int(token_d.data.ptr), 4,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, stream_handle,
            )
            assert err == cudart.cudaError_t.cudaSuccess, err
            err, = cudart.cudaMemcpyAsync(
                int(host_argmax_ptr) + 4, int(dur_d.data.ptr), 4,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, stream_handle,
            )
            assert err == cudart.cudaError_t.cudaSuccess, err

            # We have to sync before reading argmax to drive control flow.
            err, = cudart.cudaStreamSynchronize(stream_handle)
            assert err == cudart.cudaError_t.cudaSuccess, err
            token = int(host_argmax_view[0])
            duration = DURATIONS[int(host_argmax_view[1])]

            if token == BLANK_ID:
                t += max(1, duration)
                symbols_at_t = 0
            else:
                emitted.append((token, t))
                # D2D state propagation: dec_h_new → h, dec_c_new → c.
                err, = cudart.cudaMemcpyAsync(
                    int(h.data.ptr), int(dec_h_new.data.ptr), int(h.nbytes),
                    cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice, stream_handle,
                )
                assert err == cudart.cudaError_t.cudaSuccess, err
                err, = cudart.cudaMemcpyAsync(
                    int(c.data.ptr), int(dec_c_new.data.ptr), int(c.nbytes),
                    cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice, stream_handle,
                )
                assert err == cudart.cudaError_t.cudaSuccess, err

                # Only restamp the targets buffer if the token id actually changes.
                if token != prev_token:
                    prev_token = token
                    host_token_view[0] = token
                    err, = cudart.cudaMemcpyAsync(
                        int(targets.data.ptr), int(host_token_ptr), 4,
                        cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, stream_handle,
                    )
                    assert err == cudart.cudaError_t.cudaSuccess, err

                symbols_at_t += 1
                if duration > 0:
                    t += duration
                    symbols_at_t = 0
                elif symbols_at_t >= max_symbols_per_step:
                    t += 1
                    symbols_at_t = 0
        return emitted
    finally:
        cudart.cudaFreeHost(host_token_ptr)
        cudart.cudaFreeHost(host_argmax_ptr)


def tdt_greedy_decode(
    enc_out: np.ndarray,           # [1, 1024, T]
    enc_len: int,
    decoder: ort.InferenceSession,
    joiner: ort.InferenceSession,
    max_symbols_per_step: int = 10,
) -> list[tuple[int, int]]:
    """Greedy TDT decoding. Returns emitted (non-blank) (token_id, t_enc) pairs."""
    # Decoder state (zero-initialized).
    h = np.zeros((PRED_LAYERS, 1, PRED_HIDDEN), dtype=np.float32)
    c = np.zeros((PRED_LAYERS, 1, PRED_HIDDEN), dtype=np.float32)
    prev_token = BLANK_ID  # NeMo convention: prednet seeded with blank.

    emitted: list[tuple[int, int]] = []
    t = 0
    symbols_at_t = 0
    enc_out_TBC = enc_out  # already [1, 1024, T]

    while t < enc_len:
        # Run decoder with prev_token to get pred-net frame.
        targets = np.array([[prev_token]], dtype=np.int32)
        target_length = np.array([1], dtype=np.int32)
        dec_outs = decoder.run(None, {
            'targets': targets,
            'target_length': target_length,
            'states.1': h,
            'onnx::Slice_3': c,
        })
        # outputs: [1, 640, 1], prednet_lengths: [1], states (new h): [2,1,640], 162 (new c): [2,1,640]
        dec_out = dec_outs[0]
        new_h = dec_outs[2]
        new_c = dec_outs[3]

        # Joiner: takes enc_outputs[:, :, t:t+1] and dec_out (already [1, 640, 1]).
        enc_slice = enc_out_TBC[:, :, t:t+1]  # [1, 1024, 1]
        joiner_outs = joiner.run(None, {
            'encoder_outputs': enc_slice,
            'decoder_outputs': dec_out,
        })
        logits = joiner_outs[0].reshape(-1)  # [1030]
        token_logits = logits[:NUM_TOKEN_LOGITS]
        duration_logits = logits[NUM_TOKEN_LOGITS:]

        token = int(np.argmax(token_logits))
        duration = DURATIONS[int(np.argmax(duration_logits))]

        if token == BLANK_ID:
            # Don't advance decoder state; advance time by duration (min 1 to avoid infinite loop).
            t += max(1, duration)
            symbols_at_t = 0
        else:
            emitted.append((token, t))
            prev_token = token
            h, c = new_h, new_c
            symbols_at_t += 1
            if duration > 0:
                t += duration
                symbols_at_t = 0
            elif symbols_at_t >= max_symbols_per_step:
                # Force advance to avoid getting stuck emitting at one time step.
                t += 1
                symbols_at_t = 0
    return emitted


def normalize(text: str) -> str:
    text = text.upper()
    text = re.sub(r"[^A-Z' ]+", ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def main():
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir',   default=os.environ.get('FASTVOICE_MODEL_DIR',   '/app/model'))
    ap.add_argument('--data-dir',    default=os.environ.get('FASTVOICE_DATA_DIR',    '/data'))
    ap.add_argument('--results-dir', default=os.environ.get('FASTVOICE_RESULTS_DIR', '/app/results'))
    ap.add_argument('--encoder', default='encoder.onnx')
    ap.add_argument('--decoder', default='decoder.onnx')
    ap.add_argument('--joiner', default='joiner.onnx')
    ap.add_argument('--label', default='trt')
    ap.add_argument('--provider', default='trt', choices=['cpu', 'cuda', 'trt'])
    ap.add_argument('--cache-dir', default=None,
                    help='ORT TensorRT EP engine-cache directory. Defaults to <results-dir>/trt_cache.')
    add_gpu_argument(ap)
    args = ap.parse_args()

    arch = resolve_gpu_arch(args.gpu)

    model_dir   = Path(args.model_dir)
    data_dir    = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    manifest    = json.loads((data_dir / 'manifest.json').read_text())
    toks        = load_tokens(model_dir / 'tokens.txt')

    cache_root = Path(args.cache_dir) if args.cache_dir else results_dir / 'trt_cache'
    print(f'[{args.label}] provider={args.provider} encoder={args.encoder}')
    t0 = time.time()
    def resolve_and_load(name: str, sub_label: str, cache_sub: str):
        # Search model_dir (read-only originals) then results_dir (custom artefacts)
        # then treat as absolute. Routes .engine files through the raw TensorRT runner.
        candidates = [d / c
                      for c in engine_candidates(name, arch)
                      for d in (model_dir, results_dir, Path('.'))]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise FileNotFoundError(f'{sub_label} {name!r} not found in any of {candidates}')
        if path.suffix == '.engine':
            return TRTEngineRunner(str(path), f'{args.label}/{sub_label}')
        return make_session(str(path), args.provider, args.label, cache_root / cache_sub)

    encoder = resolve_and_load(args.encoder, 'encoder', 'encoder')
    decoder = resolve_and_load(args.decoder, 'decoder', 'decoder')
    joiner = resolve_and_load(args.joiner, 'joiner', 'joiner')
    print(f'[{args.label}] sessions ready in {time.time()-t0:.1f}s')

    refs, hyps = [], []
    total_audio_s = 0.0
    total_proc_s = 0.0

    for i, item in enumerate(manifest):
        wav_path = data_dir / item['wav']
        samples, sr = sf.read(wav_path, dtype='float32')
        assert sr == SAMPLE_RATE, f'expected {SAMPLE_RATE} Hz, got {sr}'

        t0 = time.time()
        feats = mel_features(samples)                        # [128, T_feat]
        feats_batched = feats[np.newaxis, :, :]              # [1, 128, T_feat]
        length = np.array([feats.shape[1]], dtype=np.int64)

        enc_outs = encoder.run(None, {'audio_signal': feats_batched, 'length': length})
        enc_out = enc_outs[0]                                # [1, 1024, T_enc]
        enc_len = int(enc_outs[1][0])                        # encoded_lengths

        all_engines = all(isinstance(x, TRTEngineRunner) for x in (encoder, decoder, joiner))
        if all_engines:
            emitted = tdt_greedy_decode_device(encoder, decoder, joiner, enc_len)
        else:
            emitted = tdt_greedy_decode(enc_out, enc_len, decoder, joiner)
        elapsed = time.time() - t0

        # Emissions are now (token_id, t_enc) pairs; existing offline reporting
        # only needs the token ids for detokenization + WER.
        hyp = normalize(detok([tok_id for tok_id, _ in emitted], toks))
        ref = normalize(item.get('text', ''))
        refs.append(ref); hyps.append(hyp)
        total_audio_s += item['duration_s']
        total_proc_s += elapsed

        print(f'  [{i+1:>3}/{len(manifest)}] {item["id"]}  ({elapsed:.2f}s for {item["duration_s"]:.2f}s audio)')
        print(f'         REF: {ref[:100]}{"..." if len(ref)>100 else ""}')
        print(f'         HYP: {hyp[:100]}{"..." if len(hyp)>100 else ""}')

    # WER only meaningful when refs are non-empty.
    have_refs = any(r for r in refs)
    wer = jiwer.wer(refs, hyps) if have_refs else float('nan')
    rtf = total_proc_s / total_audio_s if total_audio_s > 0 else float('nan')

    # ASCII separators so Windows cp1252 stdout doesn't choke on box-drawing chars.
    print()
    print(f'== {args.label} results ==')
    print(f'  utterances:  {len(manifest)}')
    print(f'  audio total: {total_audio_s:.1f}s')
    print(f'  proc total:  {total_proc_s:.1f}s')
    print(f'  RTF:         {rtf:.3f}  (lower = faster)')
    print(f'  WER:         {"n/a" if not have_refs else f"{wer*100:.2f}%"}')
    print('====')

    out = results_dir / f'{args.label}.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        'label': args.label,
        'provider': args.provider,
        'encoder': args.encoder,
        'utterances': len(manifest),
        'audio_s': total_audio_s, 'proc_s': total_proc_s,
        'rtf': rtf, 'wer': None if not have_refs else wer,
        'pairs': [{'ref': r, 'hyp': h} for r, h in zip(refs, hyps)],
    }, indent=2))
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
