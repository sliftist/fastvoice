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

Only the parakeet TDT FP8 TRT path is supported here. The CPU/whisper, fp16,
fp8-via-Transformer-Engine, and NeMo-from-pretrained branches from voice2.py
are dropped: this binary needs the three engines (encoder_fp8 + decoder +
joiner) built for the selected --gpu architecture under FASTVOICE_RESULTS_DIR.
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
STABLE_AGE_SECONDS = 1.5
CONTEXT_KEEP_SECONDS = 7.0
# Global "never type the same word twice in a row" guard. If the last word we
# actually typed (across passes, across sessions) has the same normalized text
# as the next emit candidate AND there is no punctuation separating them AND
# the gap is within this window, the candidate is dropped. People almost never
# say "word word" with no punctuation between, so the false-positive rate is
# tiny; the window just keeps very-old state from suppressing a legitimate
# repeat hours later. Punctuation between resets the guard immediately — we
# only ever suppress a literal "word space same-word" sequence.
GLOBAL_DUP_WINDOW_SECONDS = 5.0

# ====== Silence detection ======
SILENCE_THRESHOLD = 0.005
SEGMENT_GAP_SECONDS = 2.0
SILENCE_CHUNK_COUNT = int(SEGMENT_GAP_SECONDS / SECONDS_PER_CHUNK)
PRE_START_SILENCE_KEEP = 2

# ====== Misc ======
WEBSOCKET_PORT = 6762
PARENT_CHECK_INTERVAL_SECONDS = 1
AUDIO_RESTART_DELAY_SECONDS = 2

# ANSI per-bucket colors for the per-pass hypothesis log line.
COLOR_ECHO = '\033[90m'      # gray         — already emitted, kept as left-context
COLOR_ECHO_QUIET = '\033[2;90m'
COLOR_EMIT = '\033[92m'      # bright green — stable, being emitted on this pass
COLOR_EMIT_QUIET = '\033[32m'
COLOR_HELD = '\033[93m'      # bright yellow — detected but still inside unstable window
COLOR_HELD_QUIET = '\033[33m'
COLOR_RESET = '\033[0m'


def _stamp():
    return f'{time.time() - PROGRAM_START_TIME:5.1f}'


# ====== Model loading ======
# All paths default to the same layout the offline pipeline uses, overridable
# via env vars so the same binary runs from a docker mount or from a native uv
# venv pointed at D:/repos/fastvoice.
MODEL_DIR   = os.environ.get('FASTVOICE_MODEL_DIR',   'D:/repos/fastvoice/model')
RESULTS_DIR = os.environ.get('FASTVOICE_RESULTS_DIR', 'D:/repos/fastvoice/results')

ENCODER_ENGINE = os.environ.get('FASTVOICE_ENCODER_ENGINE', 'encoder_fp8.engine')
DECODER_ENGINE = os.environ.get('FASTVOICE_DECODER_ENGINE', 'decoder.engine')
JOINER_ENGINE  = os.environ.get('FASTVOICE_JOINER_ENGINE',  'joiner.engine')

# Hypothesis carries punctuation? NeMo parakeet does. Used by main.ts to skip its
# sentence-break injection on continuation chunks.
MODEL_PRODUCES_PUNCTUATION = True
MODEL_DISPLAY_NAME = 'parakeet-tdt-0.6b-v2 (FP8 TRT)'


from gpu_arch import add_gpu_argument, engine_candidates, resolve_gpu_arch

_argParser = argparse.ArgumentParser(description='Streaming Parakeet-TDT FP8 transcriber.')
add_gpu_argument(_argParser)
ARGS = _argParser.parse_args()

GPU_ARCH = resolve_gpu_arch(ARGS.gpu)


# Import after the constants so run_trt.py picks up our path conventions if it
# ever reads them (it doesn't today, but cheaper than another module).
from pathlib import Path
from run_trt import (
    TRTEngineRunner,
    mel_features,
    load_tokens,
    tdt_greedy_decode_device,
    tokens_to_words,
)

# Min T-feature length the encoder TRT engine was built for (matches
# ENCODER_T_MIN in build_engine.py). Short audio (≤ ~0.64s) must be zero-padded
# up to this before the encoder call; we still pass the unpadded T as `length`
# so the encoder + decoder only walk real frames.
ENCODER_MIN_T_FRAMES = 64


class _Result:
    """Minimal shape voice2.py's transcribe() consumer reads: .text + .timestamp['word']."""
    def __init__(self, text: str, words: list[dict]):
        self.text = text
        self.timestamp = {'word': words}


class _TrtTranscriber:
    """Loads the three TRT engines once, then services transcribe() calls
    sequentially from the streaming thread. Not thread-safe — the engines share
    a CUDA stream and bound buffers that mutate per call."""

    def __init__(self):
        results_dir = Path(RESULTS_DIR)
        model_dir = Path(MODEL_DIR)

        def resolve(name: str) -> Path:
            tried = []
            for candidate in engine_candidates(name, GPU_ARCH):
                for c in (results_dir / candidate, model_dir / candidate, Path(candidate)):
                    if c.exists():
                        return c
                    tried.append(c)
            raise FileNotFoundError(
                f'engine {name!r} not found for {GPU_ARCH.display}; looked at {tried}. '
                f'Build it with: yarn build-engine-native --gpu {GPU_ARCH.aliases[0]}')

        print(f'Loading {GPU_ARCH.name} TRT engines from {results_dir}...')
        self.encoder = TRTEngineRunner(str(resolve(ENCODER_ENGINE)), 'voice/encoder')
        self.decoder = TRTEngineRunner(str(resolve(DECODER_ENGINE)), 'voice/decoder')
        self.joiner  = TRTEngineRunner(str(resolve(JOINER_ENGINE)),  'voice/joiner')
        self.tokens = load_tokens(model_dir / 'tokens.txt')

    def transcribe(self, audios, timestamps=True, **_ignored):
        results = []
        for audio in audios:
            feats = mel_features(audio.astype(np.float32, copy=False))   # [128, T_feat]
            real_T = feats.shape[1]
            # Engine's min profile is T=64; pad shorter clips with zeros and let
            # `length` (still real_T) gate how far the encoder + decoder walk.
            if real_T < ENCODER_MIN_T_FRAMES:
                pad = np.zeros((feats.shape[0], ENCODER_MIN_T_FRAMES - real_T), dtype=np.float32)
                feats = np.concatenate([feats, pad], axis=1)
            feats_batched = feats[np.newaxis, :, :]
            length = np.array([real_T], dtype=np.int64)
            enc_outs = self.encoder.run(None, {
                'audio_signal': feats_batched, 'length': length,
            })
            enc_len = int(enc_outs[1][0])

            emissions = tdt_greedy_decode_device(
                self.encoder, self.decoder, self.joiner, enc_len,
            )
            text, words = tokens_to_words(emissions, self.tokens)
            results.append(_Result(text, words))
        return results


model = None
def loadModel():
    global model
    print(f'Loading {MODEL_DISPLAY_NAME}...')
    model = _TrtTranscriber()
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

# Global dup-guard state: the last word we actually typed and when its audio
# ended. Persists across passes AND across sessions; only reset implicitly when
# punctuation is typed (which sets lastTypedWordNorm = '') or by the time
# window. See GLOBAL_DUP_WINDOW_SECONDS.
lastTypedWordNorm = ''
lastTypedWordEndProg = 0.0

def _normalizeWordText(s: str) -> str:
    return ''.join(c for c in s.lower() if c.isalnum())

def _endsWithPunctuation(text: str) -> bool:
    return bool(text) and not text[-1].isalnum()

import json as _json
def writeOutput(text):
    global lastEmittedChar, sessionEmittedAny
    if not text:
        return
    while '  ' in text:
        text = text.replace('  ', ' ')
    if lastEmittedChar == ' ' and text.startswith(' '):
        text = text.lstrip(' ')
    if not text:
        return
    message = _json.dumps({
        'text': text,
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
    'program start | session start | decode time | session buffer-to-encode delay | avg callback-to-dequeue lag | realtime factor | text\n'
    'total  sess  dec  buflag qlag   rtfx  text'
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


def bufferEndProgSec():
    if not audioBuffer:
        return bufferStartProgSec
    return bufferStartProgSec + sum(len(c) for c in audioBuffer) / SAMPLE_RATE


def trimBuffer():
    """Drop chunks whose end-time is older than (emittedProgSec - CONTEXT_KEEP_SECONDS).
    All un-emitted audio is preserved; only excess left-context is dropped."""
    global audioBuffer, audioBufferQueueLags, bufferStartProgSec
    targetStart = max(0.0, emittedProgSec - CONTEXT_KEEP_SECONDS)
    while audioBuffer:
        chunkEnd = bufferStartProgSec + len(audioBuffer[0]) / SAMPLE_RATE
        if chunkEnd <= targetStart:
            bufferStartProgSec = chunkEnd
            audioBuffer.pop(0)
            if audioBufferQueueLags:
                audioBufferQueueLags.pop(0)
        else:
            break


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
        loud, quietColor = bucketColors[x['bucket']]
        color = quietColor if x['quiet'] else loud
        coloredParts.append(f"{color}{x['text']}{COLOR_RESET}")
    print(
        f"{COLOR_ECHO}{m['nowProg']:5.1f} {m['sessSec']:5.1f} {m['transcribeElapsed']:4.2f}  "
        f"{m['bufLagSec']:5.2f}  {m['qLagSec']:5.3f} {m['rtfx']:4.1f}X{COLOR_RESET} "
        + ' '.join(coloredParts)
    )


def _onChunkWrite(chunk):
    """Subscriber: forward emit-bucket words to the typescript listener."""
    global emittedProgSec
    emitItems = [x for x in chunk['words'] if x['bucket'] == 'emit']
    if not emitItems:
        return
    text = ' '.join(x['text'] for x in emitItems).strip()
    if text:
        writeOutput(' ' + text)
    emittedProgSec = max(emittedProgSec, emitItems[-1]['endProg'])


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
        if sEnd > sStart:
            wordRms = float(np.sqrt(np.mean(audio_float32[sStart:sEnd] ** 2)))
        else:
            wordRms = 0.0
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
        })

    # Global "no two identical words in a row" guard. Walk the candidate emits
    # in order, tracking the last word we would actually type and whether the
    # next word is separated from it by anything other than whitespace. If a
    # candidate's normalized text equals the previous typed word AND no
    # punctuation has appeared since AND the gap is under
    # GLOBAL_DUP_WINDOW_SECONDS, demote to echo. Punctuation in/after a typed
    # word clears the tracked word, so "scraping. scraping" passes through.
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
        lastTypedWordNorm = '' if _endsWithPunctuation(w['text']) else norm
        lastTypedWordEndProg = w['endProg']

    nowProg = time.time() - PROGRAM_START_TIME
    chunk = {
        'words': classified,
        'final': final,
        'metrics': {
            'nowProg': nowProg,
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

threading.Thread(target=recognize_audio, daemon=True).start()


# ====== WebSocket server ======
import websocket_server
server = websocket_server.WebsocketServer('127.0.0.1', WEBSOCKET_PORT)

def new_client(client, server):
    print(f"New client connected: {client['id']}")

def client_left(client, server):
    print(f"Client disconnected: {client['id']}")

def message_received(client, server, message):
    print(f"Client {client['id']} sent message: {message}")

server.set_fn_new_client(new_client)
server.set_fn_client_left(client_left)
server.set_fn_message_received(message_received)

def onOutputText(text):
    server.send_message_to_all(text)

print('STARTING_LISTENING')
threading.Thread(target=server.run_forever, daemon=True).start()


# ====== Remote PCM audio over WebSocket ======
# Accepts raw 16 kHz / mono / int16 PCM from a separate source (e.g. the
# remotecontrol viewer, which captures from a remote mic and resamples on
# the browser side). Each binary frame is pushed straight into audio_queue
# in exactly the format audio_capture.py produces, so the transcribe loop
# doesn't need to know it's coming from a different source.
REMOTE_AUDIO_WS_HOST = '127.0.0.1'
REMOTE_AUDIO_WS_PORT = 6763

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
