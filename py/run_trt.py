"""Parakeet TDT 0.6B v2 runner using ONNX Runtime with the TensorRT (NVIDIA) or DirectML (AMD) EP.

Replaces the sherpa-onnx-based run_test.py for the TRT path. Same CLI shape:
   --provider {cpu,cuda,trt,dml}   pick ORT execution provider (default: from the detected GPU)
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

from gpu_arch import (
    BACKEND_DIRECTML,
    DML_DEVICE,
    DML_PROVIDER,
    add_gpu_argument,
    engine_candidates,
    resolve_gpu_arch,
)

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
WIN_LEN = int(round(WIN_LEN_S * SAMPLE_RATE))
HOP_LEN = int(round(HOP_LEN_S * SAMPLE_RATE))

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


def mel_frame_count(n_samples: int) -> int:
    """Frames librosa's centered STFT produces for n_samples."""
    return 1 + n_samples // HOP_LEN


_MEL_FB = None
def mel_features(samples: np.ndarray, *, pad_to_frames: int = 0) -> np.ndarray:
    """Compute log-mel features in NeMo's per-feature-normalized format.

    Returns shape (n_mels, n_frames), float32. The encoder ONNX expects (B=1, n_mels, T).

    `pad_to_frames` extends the result to a fixed width by zero-padding the *audio* — i.e. the model is handed
    genuine trailing silence, with `length` covering it, rather than junk frames it has to mask off. The
    per-feature normalization statistics still come from the real frames only, so the real audio is normalized
    exactly as it would be unpadded, and the padded tail lands wherever silence lands.

    Padding the feature matrix instead and masking it off via a short `length` is the obvious alternative and
    it is not usable here: on the fp16 encoder a large masked region makes an attention softmax row (whose keys
    are all masked) produce NaN, which the depthwise convolutions then spread back into the real frames. That
    shows up as an all-UNK transcript, not as an error.
    """
    global _MEL_FB
    if _MEL_FB is None:
        _MEL_FB = build_mel_filterbank()

    real_T = mel_frame_count(samples.size)
    if pad_to_frames > real_T:
        samples = np.concatenate(
            [samples, np.zeros((pad_to_frames - real_T) * HOP_LEN, dtype=np.float32)])

    if PREEMPH > 0:
        samples = np.concatenate([samples[:1], samples[1:] - PREEMPH * samples[:-1]])

    import librosa
    stft = librosa.stft(
        samples, n_fft=N_FFT, hop_length=HOP_LEN, win_length=WIN_LEN,
        window='hann', center=True, pad_mode='reflect',
    )
    power = (stft.real ** 2 + stft.imag ** 2).astype(np.float32)
    mel = _MEL_FB @ power
    log_mel = np.log(mel + LOG_EPS)

    if NORMALIZE == 'per_feature':
        real = log_mel[:, :real_T]
        mean = real.mean(axis=1, keepdims=True)
        std = real.std(axis=1, keepdims=True)
        log_mel = (log_mel - mean) / (std + 1e-5)

    log_mel = log_mel.astype(np.float32)
    if pad_to_frames:
        if log_mel.shape[1] < pad_to_frames:
            # Trailing silence, so the last frame is the right thing to repeat if the STFT came up a frame short.
            log_mel = np.pad(log_mel, ((0, 0), (0, pad_to_frames - log_mel.shape[1])), mode='edge')
        log_mel = log_mel[:, :pad_to_frames]
    return log_mel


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


GRAPH_OPT_LEVELS = {
    'all': ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    'extended': ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    'basic': ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    'disabled': ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
}


def make_session(model_path: str, provider: str, label: str, cache_dir: Path,
                 graph_opt: str | None = None) -> ort.InferenceSession:
    dml = provider == 'dml'
    if dml:
        providers = [DML_PROVIDER, 'CPUExecutionProvider']
    elif provider == 'trt':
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
    if dml:
        # DirectML allocates through its own device allocator and does not support ORT's memory-pattern
        # planner or parallel execution; leaving either on makes session creation fail outright.
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if graph_opt:
        so.graph_optimization_level = GRAPH_OPT_LEVELS[graph_opt]
    sess = ort.InferenceSession(model_path, sess_options=so, providers=providers)
    print(f'[{label}] {Path(model_path).name} loaded on {sess.get_providers()[0]}')
    return sess


# Encoder frame rate: hop is 10 ms, subsampling 8 → one encoder step = 80 ms.
ENC_STEP_SECONDS = 0.08

PROVIDER_AUTO = 'auto'

# TensorRT's min optimization profile for the encoder (see ENCODER_T_MIN in build_engine.py); shorter clips
# have to be zero-padded up to it before the engine will accept them.
ENCODER_MIN_T_FRAMES = 64

# Conformer subsampling factor: mel frames per encoder step.
ENCODER_SUBSAMPLING = 8

# DirectML compiles a plan for the first input shape a session sees and runs every *other* shape through a
# generic path that measured ~6x slower (40ms vs 260ms for this encoder) — permanently, not just on the first
# call. So the DML encoder is only ever fed a multiple of this window, which is ~10s of audio: longer than the
# streaming buffer ever holds, so after warmup every call reuses the one compiled plan.
ENCODER_WINDOW_FRAMES = 1024

# The fp16 encoder returns all-NaN at 2048 frames while every window below that is clean (and the fp32 graph
# is clean at 2048 too), so the padded window has to stop short of it. Inputs longer than this can't use the
# fp16 encoder at all — that is ~19s of speech in one pass, far past anything the streaming buffer holds.
ENCODER_MAX_T_FRAMES = 1920


def encoder_window(real_T: int) -> int:
    """Padded frame count to feed the DirectML encoder for real_T real frames.

    Two windows rather than a multiple-of-1024 ladder: the next rung up would be the size the fp16 encoder
    breaks at, and each extra window costs a shape that DirectML has no fast plan for anyway.
    """
    if real_T <= ENCODER_WINDOW_FRAMES:
        return ENCODER_WINDOW_FRAMES
    if real_T <= ENCODER_MAX_T_FRAMES:
        return ENCODER_MAX_T_FRAMES
    raise ValueError(
        f'{real_T} mel frames ({real_T * HOP_LEN / SAMPLE_RATE:.1f}s) exceeds the '
        f'{ENCODER_MAX_T_FRAMES}-frame limit of the fp16 encoder; split the audio or run the fp32 '
        f'encoder.onnx instead')


def encoder_steps(real_T: int) -> int:
    """Encoder output steps that hold real audio — what `encoded_lengths` reports for an unpadded input."""
    return (real_T + ENCODER_SUBSAMPLING - 1) // ENCODER_SUBSAMPLING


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


class OrtDeviceDecoder:
    """TDT greedy decoding over ORT sessions with the recurrent state kept in device memory.

    Same idea as tdt_greedy_decode_device does for TensorRT: what crosses the PCIe bus per step is only what
    control flow actually needs — the encoder frame in, the 1030 logits out. The LSTM state and the pred-net
    activation the joiner consumes never leave the device.

    The state feedback is two pre-built bindings rather than a copy: one has state buffer A as the decoder's
    input and B as its output, the other is reversed, so advancing the state is a matter of using the other
    binding next time. ORT exposes no device-to-device copy, and routing the state through host memory would
    cost more than the decoder call itself.
    """

    def __init__(self, decoder: ort.InferenceSession, joiner: ort.InferenceSession, device: str):
        self.decoder = decoder
        self.joiner = joiner
        self._zero_state = np.zeros((PRED_LAYERS, 1, PRED_HIDDEN), dtype=np.float32)

        def device_value(arr):
            return ort.OrtValue.ortvalue_from_numpy(arr, device, 0)

        def device_buffer(shape, dtype):
            return ort.OrtValue.ortvalue_from_shape_and_type(shape, dtype, device, 0)

        self.h = [device_value(self._zero_state) for _ in range(2)]
        self.c = [device_value(self._zero_state) for _ in range(2)]
        self.dec_out = device_buffer((1, PRED_HIDDEN, 1), np.float32)
        self.joiner_out = device_buffer((1, 1, 1, NUM_TOKEN_LOGITS + NUM_DURATION_LOGITS), np.float32)
        target_length = device_value(np.array([1], dtype=np.int32))
        prednet_lengths = device_buffer((1,), np.int32)

        self.decoder_bindings = []
        for i in range(2):
            binding = decoder.io_binding()
            binding.bind_ortvalue_input('target_length', target_length)
            binding.bind_ortvalue_input('states.1', self.h[i])
            binding.bind_ortvalue_input('onnx::Slice_3', self.c[i])
            binding.bind_ortvalue_output('outputs', self.dec_out)
            binding.bind_ortvalue_output('prednet_lengths', prednet_lengths)
            binding.bind_ortvalue_output('states', self.h[1 - i])
            binding.bind_ortvalue_output('162', self.c[1 - i])
            self.decoder_bindings.append(binding)

        self.joiner_binding = joiner.io_binding()
        self.joiner_binding.bind_ortvalue_input('decoder_outputs', self.dec_out)
        self.joiner_binding.bind_ortvalue_output('outputs', self.joiner_out)

    def run(self, enc_out: np.ndarray, enc_len: int,
            max_symbols_per_step: int = 10) -> list[tuple[int, int]]:
        slot = 0
        self.h[0].update_inplace(self._zero_state)
        self.c[0].update_inplace(self._zero_state)
        targets = np.array([[BLANK_ID]], dtype=np.int32)   # NeMo convention: prednet seeded with blank.

        emitted: list[tuple[int, int]] = []
        t = 0
        symbols_at_t = 0
        # The pred-net frame is a pure function of (prev_token, state) and a blank changes neither, so it is
        # recomputed only after an emission.
        need_decoder = True

        while t < enc_len:
            if need_decoder:
                binding = self.decoder_bindings[slot]
                binding.bind_cpu_input('targets', targets)
                self.decoder.run_with_iobinding(binding)
                need_decoder = False

            self.joiner_binding.bind_cpu_input(
                'encoder_outputs', np.ascontiguousarray(enc_out[:, :, t:t + 1]))
            self.joiner.run_with_iobinding(self.joiner_binding)

            logits = self.joiner_out.numpy().reshape(-1)
            token = int(np.argmax(logits[:NUM_TOKEN_LOGITS]))
            duration = DURATIONS[int(np.argmax(logits[NUM_TOKEN_LOGITS:]))]

            if token == BLANK_ID:
                t += max(1, duration)
                symbols_at_t = 0
            else:
                emitted.append((token, t))
                targets = np.array([[token]], dtype=np.int32)
                slot = 1 - slot
                need_decoder = True
                symbols_at_t += 1
                if duration > 0:
                    t += duration
                    symbols_at_t = 0
                elif symbols_at_t >= max_symbols_per_step:
                    t += 1
                    symbols_at_t = 0
        return emitted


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

    # The pred-net frame is a pure function of (prev_token, h, c), and a blank changes none of them, so it is
    # only recomputed after an emission. On the per-dispatch-cost providers (DirectML) that turns the decoder
    # from one call per encoder step into one call per emitted token.
    dec_out = None
    new_h = new_c = None

    while t < enc_len:
        if dec_out is None:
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
        enc_slice = np.ascontiguousarray(enc_out_TBC[:, :, t:t+1])  # [1, 1024, 1]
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
            dec_out = None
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
    ap.add_argument('--encoder', default=None)
    ap.add_argument('--decoder', default='decoder.onnx')
    ap.add_argument('--joiner', default='joiner.onnx')
    ap.add_argument('--label', default='trt')
    ap.add_argument('--provider', default=PROVIDER_AUTO, choices=[PROVIDER_AUTO, 'cpu', 'cuda', 'trt', 'dml'])
    ap.add_argument('--cache-dir', default=None,
                    help='ORT TensorRT EP engine-cache directory. Defaults to <results-dir>/trt_cache.')
    add_gpu_argument(ap)
    args = ap.parse_args()

    arch = resolve_gpu_arch(args.gpu)
    if args.provider == PROVIDER_AUTO:
        args.provider = 'dml' if arch.backend == BACKEND_DIRECTML else 'trt'
    if args.encoder is None:
        # On DirectML the fp16 graph is the one worth running; the TRT EP path keeps the fp32 original it
        # has always benchmarked, since its own builder does the precision lowering.
        args.encoder = (arch.encoder_model_for(arch.default_precision)
                        if arch.backend == BACKEND_DIRECTML else 'encoder.onnx')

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

    windowed = args.provider == 'dml'
    device_decoder = (OrtDeviceDecoder(decoder, joiner, DML_DEVICE) if windowed else None)
    all_engines = all(isinstance(x, TRTEngineRunner) for x in (encoder, decoder, joiner))

    window = 0
    if windowed:
        # One shape for the whole run, sized to the longest clip, and claimed before any real work: the fast
        # DirectML plan belongs to whichever shape the session sees first.
        window = encoder_window(max(mel_frame_count(int(it['duration_s'] * SAMPLE_RATE))
                                    for it in manifest))
        print(f'[{args.label}] encoder window {window} frames '
              f'({window * HOP_LEN / SAMPLE_RATE:.2f}s); warming')
        warm = mel_features(np.zeros(SAMPLE_RATE, dtype=np.float32), pad_to_frames=window)
        encoder.run(None, {'audio_signal': warm[np.newaxis, :, :],
                           'length': np.array([window], dtype=np.int64)})

    refs, hyps = [], []
    total_audio_s = 0.0
    total_proc_s = 0.0

    for i, item in enumerate(manifest):
        wav_path = data_dir / item['wav']
        samples, sr = sf.read(wav_path, dtype='float32')
        assert sr == SAMPLE_RATE, f'expected {SAMPLE_RATE} Hz, got {sr}'

        t0 = time.time()
        real_T = mel_frame_count(samples.size)
        pad_to = max(window, encoder_window(real_T)) if windowed else max(real_T, ENCODER_MIN_T_FRAMES)
        feats = mel_features(samples, pad_to_frames=pad_to)
        feats_batched = feats[np.newaxis, :, :]              # [1, 128, T_feat]

        enc_outs = encoder.run(None, {
            'audio_signal': feats_batched,
            # The padded tail is real (silent) audio to the model, so `length` covers it and the greedy loop
            # is what stops at the real frames instead.
            'length': np.array([feats.shape[1] if windowed else real_T], dtype=np.int64),
        })
        enc_out = enc_outs[0]                                # [1, 1024, T_enc]
        enc_len = encoder_steps(real_T) if windowed else int(enc_outs[1][0])

        if all_engines:
            emitted = tdt_greedy_decode_device(encoder, decoder, joiner, enc_len)
        elif device_decoder is not None:
            emitted = device_decoder.run(enc_out, enc_len)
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
