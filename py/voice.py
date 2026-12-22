"""Streaming Parakeet-TDT-FP8 transcriber, websocket protocol-compatible
with voicetyping/voice2.py.

Architecture (copied from voice2.py; only the model layer changes):
    audio_capture.py subprocess  → audio_queue (int16 chunks + mic/recv stamps)
            ↓
    streamingLoop                 — accumulates audioBuffer, detects silence,
                                    triggers transcribeAndEmit on interval / final.
            ↓
    transcribeAndEmit             — runs the model on the rolling buffer, classifies
                                    every hypothesis word into echo / emit / held by
                                    the AUDIO TIME boundary (any word whose midpoint
                                    sits at or before emittedProgSec is echo) plus
                                    stable-age bucketing for the rest.
            ↓
    CHUNK_SUBSCRIBERS             — console-coloring + websocket emit hooks.
            ↓
    websocket_server (127.0.0.1:6762)
            ↓
    main.ts                       — types the "emit" words into the focused window.

The model layer follows the detected GPU (see gpu_arch): NVIDIA runs the three FP8/FP16 TensorRT engines built for the selected --gpu architecture under FASTVOICE_RESULTS_DIR, AMD runs the ONNX graphs under FASTVOICE_MODEL_DIR on ONNX Runtime's DirectML EP. The CPU/whisper, fp8-via-Transformer-Engine, and NeMo-from-pretrained branches from voice2.py are dropped.
"""
import argparse
import os
import sys
import threading
import queue
import time

# Console codepage may be cp1252; UTF-8 with replace so a stray non-ASCII
# transcript character doesn't kill the streaming thread mid-print.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')

import numpy as np

PROGRAM_START_TIME = time.time()

# ====== Audio capture ======
SAMPLE_RATE = 16000
SECONDS_PER_CHUNK = 0.16
SAMPLES_PER_CHUNK = int(SAMPLE_RATE * SECONDS_PER_CHUNK)
INPUT_RING_BUFFER_SECONDS = 2.0

# ====== Streaming algorithm ======
TRANSCRIBE_INTERVAL_SECONDS = 1.0
STABLE_AGE_SECONDS = 2.3
CONTEXT_KEEP_SECONDS = 7.0
# Global "never type the same word twice in a row" guard. If the last word we
# actually typed (across passes, across sessions) has the same normalized text
# as the next emit candidate AND the gap is within this window, the candidate is
# dropped. Punctuation is stripped before comparing and does NOT reset the
# guard: the duplicates this exists to kill are pass-boundary re-emissions, and
# those routinely carry punctuation ("on. on."), so exempting them defeated the
# guard entirely. People almost never say "word word" back to back, so the
# false-positive rate is tiny; the window just keeps very-old state from
# suppressing a legitimate repeat hours later.
GLOBAL_DUP_WINDOW_SECONDS = 5.0

# ====== Silence detection ======
# DO NOT DECREASE THIS! If it seems like the sound is very quiet, It's probably because some application lowered the microphone volume. Raise it back to maximum, and it'll work fine. I have found whispering is 0.015, on average, with peaks at 0.025, so... 0.01 should catch all actual speech.
SILENCE_THRESHOLD = 0.02
SEGMENT_GAP_SECONDS = 2.0
SILENCE_CHUNK_COUNT = int(SEGMENT_GAP_SECONDS / SECONDS_PER_CHUNK)
PRE_START_SILENCE_KEEP = 2
WORD_RMS_WINDOW_SECONDS = 0.02

# ====== Misc ======
DEFAULT_WEBSOCKET_PORT = 6762
DEFAULT_REMOTE_AUDIO_WS_PORT = 6763
DEFAULT_BATCH_PORT = 6764
DEFAULT_BATCH_IDLE_SECONDS = 300.0
BATCH_HOST = '127.0.0.1'
BATCH_WINDOW_SECONDS_TENSORRT = 30.0
BATCH_WINDOW_SECONDS_ORT = 19.0
TYPING_ENABLED_MESSAGE = 'TYPING_ENABLED'
TYPING_DISABLED_MESSAGE = 'TYPING_DISABLED'
PARENT_CHECK_INTERVAL_SECONDS = 1
AUDIO_RESTART_DELAY_SECONDS = 2

# ANSI per-bucket colors for the per-pass hypothesis log line.
COLOR_ECHO = '\033[90m'      # gray         — already emitted, kept as left-context
COLOR_ECHO_QUIET = '\033[2;90m'
COLOR_EMIT = '\033[92m'      # bright green — stable, being emitted on this pass
COLOR_EMIT_QUIET = '\033[32m'
COLOR_HELD = '\033[93m'      # bright yellow — detected but still inside unstable window
COLOR_HELD_QUIET = '\033[33m'
COLOR_REVISED = '\033[91m'   # bright red   — echo whose text no longer matches what we already typed
COLOR_REVISED_QUIET = '\033[31m'
COLOR_RESET = '\033[0m'


def _stamp():
    return f'{time.time() - PROGRAM_START_TIME:5.1f}'


# ====== Model loading ======
# All paths default to the same layout the offline pipeline uses, overridable
# via env vars so the same binary runs from a docker mount or from a native uv
# venv using this checkout.
_REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR   = os.environ.get('FASTVOICE_MODEL_DIR',   os.path.join(_REPO_DIR, 'model'))
RESULTS_DIR = os.environ.get('FASTVOICE_RESULTS_DIR', os.path.join(_REPO_DIR, 'results'))

# Hypothesis carries punctuation? NeMo parakeet does. Used by main.ts to skip its
# sentence-break injection on continuation chunks.
MODEL_PRODUCES_PUNCTUATION = True


from gpu_arch import (
    BACKEND_DIRECTML,
    PRECISION_FP16,
    add_gpu_argument,
    add_precision_argument,
    engine_candidates,
    resolve_gpu_arch,
    resolve_precision,
)

_argParser = argparse.ArgumentParser(description='Streaming Parakeet-TDT transcriber.')
add_gpu_argument(_argParser)
add_precision_argument(_argParser)
_argParser.add_argument('--port', type=int, default=DEFAULT_WEBSOCKET_PORT, help='websocket port the typing client connects to')
_argParser.add_argument('--remote-audio-port', type=int, default=DEFAULT_REMOTE_AUDIO_WS_PORT, help='websocket port that accepts remote 16 kHz int16 PCM')
_argParser.add_argument('--batch-port', type=int, default=DEFAULT_BATCH_PORT, help='HTTP port of the batch transcription API')
_argParser.add_argument('--batch-idle-seconds', type=float, default=DEFAULT_BATCH_IDLE_SECONDS, help='batch transcription only runs after this long without typed text')
_argParser.add_argument('--no-mic', action='store_true', help='do not capture the microphone; audio only arrives over the remote audio port')
_argParser.add_argument('--no-session-dump', action='store_true', help='do not write finished sessions to the sound folder')
ARGS = _argParser.parse_args()
WEBSOCKET_PORT = ARGS.port

GPU_ARCH = resolve_gpu_arch(ARGS.gpu)
PRECISION = resolve_precision(GPU_ARCH, ARGS.precision)

# Which artefacts to load is a property of the detected card: TRT engines on NVIDIA, ONNX graphs on AMD. The
# env vars stay as the per-file escape hatch for both.
ENCODER_MODEL = os.environ.get('FASTVOICE_ENCODER_ENGINE', GPU_ARCH.encoder_model_for(PRECISION))
DECODER_MODEL = os.environ.get('FASTVOICE_DECODER_ENGINE', GPU_ARCH.decoder_model)
JOINER_MODEL  = os.environ.get('FASTVOICE_JOINER_ENGINE',  GPU_ARCH.joiner_model)

MODEL_DISPLAY_NAME = f'parakeet-tdt-0.6b-v2 ({GPU_ARCH.backend}: {ENCODER_MODEL})'


# Import after the constants so run_trt.py picks up our path conventions if it
# ever reads them (it doesn't today, but cheaper than another module).
from pathlib import Path
from run_trt import (
    ENCODER_MIN_T_FRAMES,
    ENCODER_WINDOW_FRAMES,
    HOP_LEN,
    OrtDeviceDecoder,
    TRTEngineRunner,
    encoder_steps,
    encoder_window,
    make_session,
    mel_features,
    mel_frame_count,
    load_tokens,
    tdt_greedy_decode_device,
    tokens_to_words,
)
from gpu_arch import DML_DEVICE

# Longest audio a single transcribe pass may cover. Sized to the encoder window so the DirectML backend always
# sees the one input shape it has a compiled plan for; CONTEXT_KEEP_SECONDS keeps the buffer well under this in
# normal use, so the cap only ever bites when nothing is being emitted at all.
MAX_BUFFER_SECONDS = ENCODER_WINDOW_FRAMES * HOP_LEN / SAMPLE_RATE


class _Result:
    """Minimal shape voice2.py's transcribe() consumer reads: .text + .timestamp['word']."""
    def __init__(self, text: str, words: list[dict]):
        self.text = text
        self.timestamp = {'word': words}


def _resolveModelFile(name: str) -> Path:
    """Locate an engine/ONNX file by name under results/ then model/, then as given."""
    results_dir = Path(RESULTS_DIR)
    model_dir = Path(MODEL_DIR)
    tried = []
    for candidate in engine_candidates(name, GPU_ARCH):
        for c in (results_dir / candidate, model_dir / candidate, Path(candidate)):
            if c.exists():
                return c
            tried.append(c)
    if not name.endswith('.engine'):
        hint = 'Extract the ONNX models with: yarn extract-model'
    elif PRECISION == PRECISION_FP16:
        hint = 'Build it with: yarn build-encoder-fp16-native'
    else:
        hint = f'Build it with: yarn build-engines-native --gpu {GPU_ARCH.aliases[0]}'
    raise FileNotFoundError(
        f'model {name!r} not found for {GPU_ARCH.display}; looked at {tried}. {hint}')


class _Transcriber:
    """Feature extraction + hypothesis assembly, shared by both GPU backends.

    Services transcribe() calls sequentially from the streaming thread; not thread-safe, since the backends
    hold bound buffers (TRT) or a single session state (ORT) that mutate per call.
    """

    def __init__(self):
        self.tokens = load_tokens(Path(MODEL_DIR) / 'tokens.txt')

    def transcribe(self, audios, timestamps=True, **_ignored):
        results = []
        for audio in audios:
            emissions = self._decode(audio.astype(np.float32, copy=False))
            text, words = tokens_to_words(emissions, self.tokens)
            results.append(_Result(text, words))
        return results

    def _decode(self, audio) -> list[tuple[int, int]]:
        raise NotImplementedError


class _TrtTranscriber(_Transcriber):
    """NVIDIA path: three pre-built TensorRT engines sharing one CUDA stream, decoded entirely on-device."""

    def __init__(self):
        super().__init__()
        print(f'Loading {GPU_ARCH.name} TRT engines from {RESULTS_DIR}...')
        self.encoder = TRTEngineRunner(str(_resolveModelFile(ENCODER_MODEL)), 'voice/encoder')
        self.decoder = TRTEngineRunner(str(_resolveModelFile(DECODER_MODEL)), 'voice/decoder')
        self.joiner  = TRTEngineRunner(str(_resolveModelFile(JOINER_MODEL)),  'voice/joiner')

    def _decode(self, audio):
        real_T = mel_frame_count(audio.size)
        # The engine's min profile is T=64; `length` still carries the real frame count, so the encoder and
        # the decoder only walk real frames.
        feats = mel_features(audio, pad_to_frames=max(real_T, ENCODER_MIN_T_FRAMES))
        enc_outs = self.encoder.run(None, {
            'audio_signal': feats[np.newaxis, :, :],
            'length': np.array([real_T], dtype=np.int64),
        })
        enc_len = int(enc_outs[1][0])
        return tdt_greedy_decode_device(self.encoder, self.decoder, self.joiner, enc_len)


class _OrtTranscriber(_Transcriber):
    """AMD path: the plain ONNX graphs on ONNX Runtime's DirectML EP.

    Two things make this as fast as the TRT path is on NVIDIA. The encoder is always handed the same input
    shape, because DirectML compiles its plan for the first shape a session sees and runs anything else ~6x
    slower forever after (see ENCODER_WINDOW_FRAMES). And the greedy loop keeps the recurrent state in device
    memory across steps (see OrtDeviceDecoder), the same trick tdt_greedy_decode_device plays with CUDA.
    """

    def __init__(self):
        super().__init__()
        cache_dir = Path(RESULTS_DIR) / 'ort_cache'
        provider = 'dml' if GPU_ARCH.backend == BACKEND_DIRECTML else 'cuda'
        print(f'Loading {GPU_ARCH.name} ONNX models via {provider} from {MODEL_DIR}...')
        self.encoder = make_session(str(_resolveModelFile(ENCODER_MODEL)), provider, 'voice/encoder', cache_dir)
        self.decoder = make_session(str(_resolveModelFile(DECODER_MODEL)), provider, 'voice/decoder', cache_dir)
        self.joiner  = make_session(str(_resolveModelFile(JOINER_MODEL)),  provider, 'voice/joiner',  cache_dir)
        self.greedy = OrtDeviceDecoder(self.decoder, self.joiner, DML_DEVICE)

    def _decode(self, audio):
        real_T = mel_frame_count(audio.size)
        # The padded tail is real (silent) audio as far as the model is concerned — `length` covers it, and
        # the greedy loop is what stops at the real frames.
        feats = mel_features(audio, pad_to_frames=encoder_window(real_T))
        enc_outs = self.encoder.run(None, {
            'audio_signal': feats[np.newaxis, :, :],
            'length': np.array([feats.shape[1]], dtype=np.int64),
        })
        return self.greedy.run(enc_outs[0], encoder_steps(real_T))


MODEL_LOCK = threading.Lock()
lastTypedWallSec = 0.0
typingClients = {}

model = None
def loadModel():
    global model
    print(f'Loading {MODEL_DISPLAY_NAME}...')
    model = _OrtTranscriber() if GPU_ARCH.backend == BACKEND_DIRECTML else _TrtTranscriber()
    print(f'{MODEL_DISPLAY_NAME} loaded. Warming up...')
    warmupStart = time.time()
    try:
        model.transcribe([np.zeros(SAMPLE_RATE, dtype=np.float32)], timestamps=True)
    except Exception as e:
        print(f'Warmup error (ignored): {e!r}')
    print(f'Warmup done in {time.time() - warmupStart:.2f}s.')


loadModel()


# ====== Output ======
def placeholder(text):
    print('EMIT ' + text)
onOutputText = placeholder

lastEmittedChar = ''
sessionEmittedAny = False
speechSessionId = 0

# Global dup-guard state: the last word we actually typed and when its audio
# ended. Persists across passes AND across sessions; only aged out by the time
# window. See GLOBAL_DUP_WINDOW_SECONDS.
lastTypedWordNorm = ''
lastTypedWordEndProg = 0.0

# Per-session record of what we actually typed, with the audio span each word
# covered: [{'startProg', 'endProg', 'norm'}]. Only used to notice that a later
# pass decoded already-typed audio as different words — the text is already out,
# so this is diagnostics, not correction. Pruned alongside the audio buffer.
typedWords = []

def _normalizeWordText(s: str) -> str:
    return ''.join(c for c in s.lower() if c.isalnum())

import json as _json
def writeOutput(text):
    global lastEmittedChar, sessionEmittedAny, lastTypedWallSec
    if not text:
        return
    while '  ' in text:
        text = text.replace('  ', ' ')
    if lastEmittedChar == ' ' and text.startswith(' '):
        text = text.lstrip(' ')
    if not text:
        return
    lastTypedWallSec = time.time()
    message = _json.dumps({
        'text': text,
        'sessionId': speechSessionId,
        'continuation': sessionEmittedAny,
        'punctuation': MODEL_PRODUCES_PUNCTUATION,
    })
    try:
        from datetime import datetime as _dt, timezone as _tz
        stamp = _dt.now(_tz.utc).isoformat().replace('+00:00', 'Z')
        with open('emitted.log', 'a', encoding='utf-8') as _f:
            _f.write(f'{stamp} {_json.dumps(text)}\n')
    except Exception as _e:
        print(f'emitted.log write failed: {_e}')
    onOutputText(message)
    lastEmittedChar = text[-1]
    sessionEmittedAny = True


# ====== Audio capture wire ======
hasError = False
audio_queue = queue.Queue()

import struct
import subprocess
_CAPTURE_HEADER = struct.Struct('<ddI')

def _readExactly(pipe, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = pipe.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)

def _forwardCaptureStderr(pipe):
    try:
        for line in iter(pipe.readline, b''):
            sys.stderr.buffer.write(line)
            sys.stderr.buffer.flush()
    except Exception:
        pass


# ====== Streaming session state ======
audioBuffer = []           # list of np.int16 chunks
audioBufferQueueLags = []
bufferStartProgSec = 0.0
emittedProgSec = 0.0
sessionStarted = False
silenceCount = 0
lastTranscribeProgSec = 0.0
sessionFirstAudioProgSec = 0.0
sessionFirstProcessProgSec = 0.0

LOG_HEADER_EVERY = 10
_logLineCount = 0
LOG_HEADER = (
    'program start | session start | decode time | session buffer-to-encode delay | avg callback-to-dequeue lag | realtime factor | max word volume | avg word volume | text\n'
    'total  sess  dec  buflag qlag   rtfx  maxvol avgvol text'
)


SESSION_DUMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sound')
SESSION_DUMP_SLOTS = 100
_sessionDumpIndex = 0

def _initSessionDumpIndex():
    global _sessionDumpIndex
    try:
        os.makedirs(SESSION_DUMP_DIR, exist_ok=True)
    except Exception as e:
        print(f'session-dump: cannot create {SESSION_DUMP_DIR}: {e}')
        return
    import re as _re
    pat = _re.compile(r'^audio(\d+)\.wav$')
    best = -1
    bestMtime = -1.0
    try:
        for name in os.listdir(SESSION_DUMP_DIR):
            m = pat.match(name)
            if not m:
                continue
            n = int(m.group(1))
            if 0 <= n < SESSION_DUMP_SLOTS:
                mtime = os.path.getmtime(os.path.join(SESSION_DUMP_DIR, name))
                if mtime > bestMtime:
                    bestMtime = mtime
                    best = n
    except Exception as e:
        print(f'session-dump: scan failed: {e}')
        return
    _sessionDumpIndex = 0 if best < 0 else (best + 1) % SESSION_DUMP_SLOTS

_initSessionDumpIndex()

import wave as _wave
def _dumpSessionWave():
    global _sessionDumpIndex
    if ARGS.no_session_dump:
        return
    if not audioBuffer:
        return
    if not sessionStarted:
        return
    path = os.path.join(SESSION_DUMP_DIR, f'audio{_sessionDumpIndex}.wav')
    try:
        pcm = np.concatenate(audioBuffer).astype(np.int16, copy=False)
        with _wave.open(path, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm.tobytes())
    except Exception as e:
        print(f'session-dump: failed to write {path}: {e}')
        return
    _sessionDumpIndex = (_sessionDumpIndex + 1) % SESSION_DUMP_SLOTS


def resetSession():
    global audioBuffer, audioBufferQueueLags, bufferStartProgSec, emittedProgSec, sessionStarted, silenceCount, lastTranscribeProgSec, sessionEmittedAny, sessionFirstAudioProgSec, sessionFirstProcessProgSec
    _dumpSessionWave()
    typedWords.clear()
    audioBuffer = []
    audioBufferQueueLags = []
    bufferStartProgSec = 0.0
    emittedProgSec = 0.0
    sessionStarted = False
    silenceCount = 0
    lastTranscribeProgSec = 0.0
    sessionEmittedAny = False
    sessionFirstAudioProgSec = 0.0
    sessionFirstProcessProgSec = 0.0


def _isRevisionOfTypedWord(startProg, endProg, text) -> bool:
    """True when this pass decoded already-typed audio as a different word. Matched by
    largest time overlap rather than index, because a re-decode freely splits and merges
    words ("Individual pause" -> "Rachel paused"), so positions do not line up."""
    norm = _normalizeWordText(text)
    if not norm:
        return False
    best = None
    bestOverlap = 0.0
    for typed in typedWords:
        overlap = min(endProg, typed['endProg']) - max(startProg, typed['startProg'])
        if overlap > bestOverlap:
            bestOverlap = overlap
            best = typed
    return best is not None and best['norm'] != norm


def _peakRms(samples):
    if samples.size == 0:
        return 0.0
    window = max(1, int(WORD_RMS_WINDOW_SECONDS * SAMPLE_RATE))
    if samples.size < window:
        return float(np.sqrt(np.mean(samples ** 2)))
    frameCount = samples.size // window
    frames = samples[:frameCount * window].reshape(frameCount, window)
    return float(np.sqrt(np.mean(frames ** 2, axis=1)).max())


def bufferEndProgSec():
    if not audioBuffer:
        return bufferStartProgSec
    return bufferStartProgSec + sum(len(c) for c in audioBuffer) / SAMPLE_RATE


def _dropOldestChunk():
    global bufferStartProgSec
    bufferStartProgSec += len(audioBuffer[0]) / SAMPLE_RATE
    audioBuffer.pop(0)
    if audioBufferQueueLags:
        audioBufferQueueLags.pop(0)


_bufferCapReported = False

def trimBuffer():
    """Drop chunks whose end-time is older than (emittedProgSec - CONTEXT_KEEP_SECONDS).
    All un-emitted audio is preserved; only excess left-context is dropped."""
    global audioBuffer, audioBufferQueueLags, bufferStartProgSec, _bufferCapReported
    targetStart = max(0.0, emittedProgSec - CONTEXT_KEEP_SECONDS)
    while typedWords and typedWords[0]['endProg'] <= targetStart:
        typedWords.pop(0)
    while audioBuffer:
        chunkEnd = bufferStartProgSec + len(audioBuffer[0]) / SAMPLE_RATE
        if chunkEnd <= targetStart:
            _dropOldestChunk()
        else:
            break

    # Nothing above bounds the buffer when the model emits nothing at all (music, a stuck mic), and a buffer
    # past the encoder window would cost a shape the backend has no fast path for. Un-emitted audio older
    # than the window is not recoverable anyway — the model has already declined to transcribe it.
    over = bufferEndProgSec() - bufferStartProgSec - MAX_BUFFER_SECONDS
    if over <= 0:
        _bufferCapReported = False
        return
    droppedStart = bufferStartProgSec
    while audioBuffer and bufferEndProgSec() - bufferStartProgSec > MAX_BUFFER_SECONDS:
        _dropOldestChunk()
    if not _bufferCapReported:
        _bufferCapReported = True
        print(f'{_stamp()} buffer hit the {MAX_BUFFER_SECONDS:.2f}s cap with nothing emitted since '
              f'{emittedProgSec:.2f}s: dropped {bufferStartProgSec - droppedStart:.2f}s, '
              f'buffer now {droppedStart:.2f}s..{bufferEndProgSec():.2f}s -> '
              f'{bufferStartProgSec:.2f}s..{bufferEndProgSec():.2f}s')


def _onChunkConsole(chunk):
    words = chunk['words']
    if not words:
        return
    global _logLineCount
    m = chunk['metrics']
    if _logLineCount % LOG_HEADER_EVERY == 0:
        print(f"{COLOR_ECHO}{LOG_HEADER}{COLOR_RESET}")
    _logLineCount += 1
    bucketColors = {
        'echo': (COLOR_ECHO, COLOR_ECHO_QUIET),
        'emit': (COLOR_EMIT, COLOR_EMIT_QUIET),
        'held': (COLOR_HELD, COLOR_HELD_QUIET),
    }
    coloredParts = []
    for x in words:
        if x['revised']:
            loud, quietColor = COLOR_REVISED, COLOR_REVISED_QUIET
        else:
            loud, quietColor = bucketColors[x['bucket']]
        color = quietColor if x['quiet'] else loud
        coloredParts.append(f"{color}{x['text']}{COLOR_RESET}")
    print(
        f"{COLOR_ECHO}{m['nowProg']:5.1f} {m['sessSec']:5.1f} {m['transcribeElapsed']:4.2f}  "
        f"{m['bufLagSec']:5.2f}  {m['qLagSec']:5.3f} {m['rtfx']:4.1f}X "
        f"{m['maxRms']:6.3f} {m['avgRms']:6.3f}{COLOR_RESET} "
        + ' '.join(coloredParts)
    )


def _onChunkWrite(chunk):
    """Subscriber: forward emit-bucket words to the typescript listener."""
    global emittedProgSec
    emitItems = [x for x in chunk['words'] if x['bucket'] == 'emit']
    if not emitItems:
        return
    emittedProgSec = max(emittedProgSec, emitItems[-1]['endProg'])
    peakRms = chunk['metrics']['maxRms']
    if peakRms < SILENCE_THRESHOLD:
        dropped = ' '.join(x['text'] for x in emitItems)
        print(f'{_stamp()} dropped below-threshold chunk: peak word volume {peakRms:.3f} < '
              f'SILENCE_THRESHOLD {SILENCE_THRESHOLD:.3f} over '
              f'{emitItems[0]["startProg"]:.2f}s..{emitItems[-1]["endProg"]:.2f}s: {dropped!r}')
        return
    text = ' '.join(x['text'] for x in emitItems).strip()
    if text:
        writeOutput(' ' + text)
    for x in emitItems:
        norm = _normalizeWordText(x['text'])
        if norm:
            typedWords.append({'startProg': x['startProg'], 'endProg': x['endProg'], 'norm': norm})


CHUNK_SUBSCRIBERS = [_onChunkConsole, _onChunkWrite]


def transcribeAndEmit(final):
    global sessionFirstProcessProgSec
    if not audioBuffer:
        return

    audio_int16 = np.concatenate(audioBuffer)
    audio_float32 = audio_int16.astype(np.float32) / 32768.0

    if sessionFirstProcessProgSec == 0.0:
        sessionFirstProcessProgSec = time.time() - PROGRAM_START_TIME

    transcribeStart = time.time()
    try:
        with MODEL_LOCK:
            result = model.transcribe([audio_float32], timestamps=True)
    except Exception as e:
        print(f'Transcribe error: {e!r}')
        return
    transcribeElapsed = time.time() - transcribeStart
    audioDuration = audio_float32.size / SAMPLE_RATE
    rtfx = audioDuration / transcribeElapsed if transcribeElapsed > 0 else 0.0

    if not result or len(result) == 0:
        return

    word_stamps = []
    if hasattr(result[0], 'timestamp') and result[0].timestamp and 'word' in result[0].timestamp:
        for w in result[0].timestamp['word']:
            word_stamps.append({
                'word': w['word'],
                'start': float(w['start']),
                'end': float(w['end']),
            })

    bufEnd = bufferEndProgSec()
    stableCutoffProg = bufEnd if final else bufEnd - STABLE_AGE_SECONDS

    # Echo by audio TIME boundary. Once we've Written through emittedProgSec,
    # any later Chunk's hypothesis word whose midpoint sits at or before that
    # boundary covers audio we already covered — regardless of what text the
    # model now puts there. This is the only signal robust to the model
    # changing its own transcription across Chunks (e.g. decoding the same
    # audio as "And get all of the git" in one Chunk and "The Git changes from
    # the last" in the next).
    classified = []
    for w in word_stamps:
        wStartProg = bufferStartProgSec + w['start']
        wEndProg = bufferStartProgSec + w['end']

        sStart = max(0, int(w['start'] * SAMPLE_RATE))
        sEnd = min(audio_float32.size, int(w['end'] * SAMPLE_RATE))
        wordRms = _peakRms(audio_float32[sStart:sEnd]) if sEnd > sStart else 0.0
        quiet = wordRms < SILENCE_THRESHOLD

        wMid = (wStartProg + wEndProg) / 2
        if wMid <= emittedProgSec:
            bucket = 'echo'
        elif wEndProg <= stableCutoffProg:
            bucket = 'emit'
        else:
            bucket = 'held'

        classified.append({
            'text': w['word'],
            'startProg': wStartProg,
            'endProg': wEndProg,
            'bucket': bucket,
            'quiet': quiet,
            'rms': wordRms,
            'revised': bucket == 'echo' and _isRevisionOfTypedWord(wStartProg, wEndProg, w['word']),
        })

    # Global "no two identical words in a row" guard. Walk the candidate emits
    # in order, tracking the last word we would actually type. If a candidate's
    # normalized text equals the previous typed word and the gap is under
    # GLOBAL_DUP_WINDOW_SECONDS, demote to echo. Normalization strips
    # punctuation, so "on. on." and "on on" are both caught.
    global lastTypedWordNorm, lastTypedWordEndProg
    for w in classified:
        if w['bucket'] != 'emit':
            continue
        norm = _normalizeWordText(w['text'])
        if not norm:
            continue
        if (
            lastTypedWordNorm
            and norm == lastTypedWordNorm
            and (w['endProg'] - lastTypedWordEndProg) < GLOBAL_DUP_WINDOW_SECONDS
        ):
            w['bucket'] = 'echo'
            continue
        lastTypedWordNorm = norm
        lastTypedWordEndProg = w['endProg']

    nowProg = time.time() - PROGRAM_START_TIME
    rmsValues = [w['rms'] for w in classified]
    chunk = {
        'words': classified,
        'final': final,
        'metrics': {
            'nowProg': nowProg,
            'maxRms': max(rmsValues) if rmsValues else 0.0,
            'avgRms': (sum(rmsValues) / len(rmsValues)) if rmsValues else 0.0,
            'sessSec': nowProg - sessionFirstAudioProgSec,
            'transcribeElapsed': transcribeElapsed,
            'bufLagSec': sessionFirstProcessProgSec - sessionFirstAudioProgSec,
            'qLagSec': (sum(audioBufferQueueLags) / len(audioBufferQueueLags)) if audioBufferQueueLags else 0.0,
            'rtfx': rtfx,
        },
    }
    for cb in CHUNK_SUBSCRIBERS:
        cb(chunk)

    if not final:
        trimBuffer()


def streamingLoop():
    global speechSessionId
    global audioBuffer, audioBufferQueueLags, bufferStartProgSec, sessionStarted, silenceCount, lastTranscribeProgSec, sessionFirstAudioProgSec

    while True:
        item = audio_queue.get()
        audioBytes, micProgSec, recvProgSec = item
        audio = np.frombuffer(audioBytes, np.int16)
        loud = float(np.sqrt(np.mean((audio.astype(np.float32) / 32768.0) ** 2)))
        nowProg = time.time() - PROGRAM_START_TIME
        queueLag = nowProg - recvProgSec

        if not sessionStarted:
            if not audioBuffer:
                bufferStartProgSec = micProgSec
                sessionFirstAudioProgSec = micProgSec
            audioBuffer.append(audio)
            audioBufferQueueLags.append(queueLag)
            if loud >= SILENCE_THRESHOLD:
                sessionStarted = True
                speechSessionId += 1
                # Send before inference so the client can capture focus at speech onset.
                onOutputText(_json.dumps({
                    'event': 'speech-start',
                    'sessionId': speechSessionId,
                    'text': '',
                }))
            else:
                while len(audioBuffer) > PRE_START_SILENCE_KEEP:
                    bufferStartProgSec += len(audioBuffer[0]) / SAMPLE_RATE
                    sessionFirstAudioProgSec = bufferStartProgSec
                    audioBuffer.pop(0)
                    audioBufferQueueLags.pop(0)
                continue
        else:
            audioBuffer.append(audio)
            audioBufferQueueLags.append(queueLag)

        if loud < SILENCE_THRESHOLD:
            silenceCount += 1
        else:
            silenceCount = 0

        if silenceCount >= SILENCE_CHUNK_COUNT:
            transcribeAndEmit(final=True)
            resetSession()
            continue

        if nowProg - lastTranscribeProgSec >= TRANSCRIBE_INTERVAL_SECONDS:
            transcribeAndEmit(final=False)
            lastTranscribeProgSec = time.time() - PROGRAM_START_TIME


# ====== Audio input ======
def recognize_audio():
    threading.Thread(target=streamingLoop, daemon=True).start()
    global hasError
    captureScript = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'audio_capture.py')
    while True:
        proc = None
        try:
            proc = subprocess.Popen(
                [sys.executable, '-u', captureScript],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            threading.Thread(
                target=_forwardCaptureStderr, args=(proc.stderr,), daemon=True,
            ).start()
            print('Listening on audio input stream (capture subprocess)')
            while not hasError:
                hdr = _readExactly(proc.stdout, _CAPTURE_HEADER.size)
                if hdr is None:
                    break
                micWallSec, recvWallSec, nbytes = _CAPTURE_HEADER.unpack(hdr)
                payload = _readExactly(proc.stdout, nbytes)
                if payload is None:
                    break
                micProgSec = micWallSec - PROGRAM_START_TIME
                recvProgSec = recvWallSec - PROGRAM_START_TIME
                audio_queue.put((payload, micProgSec, recvProgSec))
        except Exception as e:
            print(f'Capture error: {e!r}')
        finally:
            if proc is not None:
                try:
                    proc.terminate()
                except Exception:
                    pass
        hasError = False
        time.sleep(AUDIO_RESTART_DELAY_SECONDS)

# ====== WebSocket server ======
import websocket_server
server = websocket_server.WebsocketServer('127.0.0.1', WEBSOCKET_PORT)

def new_client(client, server):
    typingClients[client['id']] = True
    print(f"New client connected: {client['id']}")

def client_left(client, server):
    typingClients.pop(client['id'], None)
    print(f"Client disconnected: {client['id']}")

def message_received(client, server, message):
    print(f"Client {client['id']} sent message: {message}")
    if message == TYPING_ENABLED_MESSAGE:
        typingClients[client['id']] = True
    elif message == TYPING_DISABLED_MESSAGE:
        typingClients[client['id']] = False

server.set_fn_new_client(new_client)
server.set_fn_client_left(client_left)
server.set_fn_message_received(message_received)

def onOutputText(text):
    server.send_message_to_all(text)

print('STARTING_LISTENING')
threading.Thread(target=server.run_forever, daemon=True).start()

if ARGS.no_mic:
    print('Microphone capture disabled (--no-mic); audio only arrives over the remote audio port')
    threading.Thread(target=streamingLoop, daemon=True).start()
else:
    threading.Thread(target=recognize_audio, daemon=True).start()


from batch_api import BatchService, start_batch_server

def _batchLiveState():
    return {
        'typingEnabled': any(list(typingClients.values())),
        'sessionActive': sessionStarted,
        'lastTypedWallSec': lastTypedWallSec,
    }

def _batchTranscribeWindow(audio):
    return model.transcribe([audio], timestamps=True)[0].timestamp['word']

start_batch_server(BATCH_HOST, ARGS.batch_port, BatchService(
    _batchTranscribeWindow,
    MODEL_LOCK,
    _batchLiveState,
    BATCH_WINDOW_SECONDS_ORT if GPU_ARCH.backend == BACKEND_DIRECTML else BATCH_WINDOW_SECONDS_TENSORRT,
    ARGS.batch_idle_seconds,
    MODEL_DISPLAY_NAME,
))


# ====== Remote PCM audio over WebSocket ======
# Accepts raw 16 kHz / mono / int16 PCM from a separate source (e.g. the
# remotecontrol viewer, which captures from a remote mic and resamples on
# the browser side). Each binary frame is pushed straight into audio_queue
# in exactly the format audio_capture.py produces, so the transcribe loop
# doesn't need to know it's coming from a different source.
REMOTE_AUDIO_WS_HOST = '127.0.0.1'
REMOTE_AUDIO_WS_PORT = ARGS.remote_audio_port

def _runRemoteAudioServer():
    import asyncio
    import websockets

    async def handler(ws):
        peer = getattr(ws, 'remote_address', None)
        print(f'remote-audio: client {peer} connected')
        bytes_total = 0
        try:
            async for msg in ws:
                if not isinstance(msg, (bytes, bytearray)):
                    continue
                chunk_dur = (len(msg) // 2) / SAMPLE_RATE
                recvWall = time.time()
                micWall = recvWall - chunk_dur
                micProgSec  = micWall  - PROGRAM_START_TIME
                recvProgSec = recvWall - PROGRAM_START_TIME
                audio_queue.put((bytes(msg), micProgSec, recvProgSec))
                bytes_total += len(msg)
        except Exception as e:
            print(f'remote-audio: handler error {e!r}')
        finally:
            print(f'remote-audio: client {peer} disconnected ({bytes_total}B)')

    async def run():
        async with websockets.serve(
            handler, REMOTE_AUDIO_WS_HOST, REMOTE_AUDIO_WS_PORT,
            max_size=None,
        ):
            print(f'remote-audio: listening on ws://'
                  f'{REMOTE_AUDIO_WS_HOST}:{REMOTE_AUDIO_WS_PORT}')
            await asyncio.Future()

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(run())
    except Exception as e:
        print(f'remote-audio: loop crashed {e!r}')

threading.Thread(target=_runRemoteAudioServer, daemon=True).start()


# ====== Parent process watchdog ======
parent_pid = os.getppid()
print(f'Parent PID: {parent_pid}')

if os.name == 'nt':
    import ctypes
    _kernel32 = ctypes.windll.kernel32
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _STILL_ACTIVE = 259
    def _parentIsAlive():
        h = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, parent_pid)
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            ok = _kernel32.GetExitCodeProcess(h, ctypes.byref(code))
            if not ok:
                return False
            return code.value == _STILL_ACTIVE
        finally:
            _kernel32.CloseHandle(h)
else:
    def _parentIsAlive():
        try:
            os.kill(parent_pid, 0)
            return True
        except OSError:
            return False

while True:
    time.sleep(PARENT_CHECK_INTERVAL_SECONDS)
    if not _parentIsAlive():
        print('Parent process is dead, exiting')
        os._exit(0)
