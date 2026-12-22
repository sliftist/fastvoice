import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 4
OVERLAP_SECONDS = 5.0
TAIL_GUARD_SECONDS = 1.0
LEFT_CONTEXT_SECONDS = 2.0
SESSION_RETRY_SECONDS = 5.0
SUMMARY_LOG_INTERVAL_SECONDS = 60.0
TIMESTAMP_DECIMALS = 3
LOG_PREFIX = '[batch]'


def choose_cut(words, zone_start, zone_end):
    edges = [(zone_start, zone_start)]
    for word in words:
        if word['end'] <= zone_start or word['start'] >= zone_end:
            continue
        edges.append((max(zone_start, word['start']), min(zone_end, word['end'])))
    edges.append((zone_end, zone_end))
    edges.sort()
    best_start = zone_end
    best_end = zone_end
    for i in range(len(edges) - 1):
        gap_start = edges[i][1]
        gap_end = edges[i + 1][0]
        if gap_end - gap_start > best_end - best_start:
            best_start = gap_start
            best_end = gap_end
    return (best_start + best_end) // 2


class BatchService:
    def __init__(self, transcribe_window, model_lock, live_state, window_seconds, idle_seconds, model_name):
        self.transcribe_window = transcribe_window
        self.model_lock = model_lock
        self.live_state = live_state
        self.window_samples = int(window_seconds * SAMPLE_RATE)
        self.window_seconds = window_seconds
        self.idle_seconds = idle_seconds
        self.model_name = model_name
        self.overlap_samples = int(OVERLAP_SECONDS * SAMPLE_RATE)
        self.tail_guard_samples = int(TAIL_GUARD_SECONDS * SAMPLE_RATE)
        self.left_context_samples = int(LEFT_CONTEXT_SECONDS * SAMPLE_RATE)
        self.stats_lock = threading.Lock()
        self.last_blocked_kind = None
        self.summary_started = time.time()
        self.summary_audio_seconds = 0.0
        self.summary_decode_seconds = 0.0
        self.summary_windows = 0
        self.summary_words = 0

    def blocked(self):
        state = self.live_state()
        if not state['typingEnabled']:
            return None
        if state['sessionActive']:
            return {'kind': 'session', 'reason': 'a live dictation session is in progress', 'retryAfterSeconds': SESSION_RETRY_SECONDS}
        since_typed = time.time() - state['lastTypedWallSec']
        if since_typed < self.idle_seconds:
            return {'kind': 'typed', 'reason': f'text was typed {since_typed:.0f}s ago, batch work waits for {self.idle_seconds:.0f}s without typing', 'retryAfterSeconds': self.idle_seconds - since_typed}
        return None

    def check_blocked(self):
        blocked = self.blocked()
        kind = blocked['kind'] if blocked else None
        with self.stats_lock:
            changed = kind != self.last_blocked_kind
            previous = self.last_blocked_kind
            self.last_blocked_kind = kind
        if changed:
            stamp = time.strftime('%Y-%m-%d %H:%M:%S')
            if blocked:
                print(f'{LOG_PREFIX} {stamp} batch transcription paused (was {previous or "running"}): {blocked["reason"]}; retry in {blocked["retryAfterSeconds"]:.0f}s', flush=True)
            else:
                print(f'{LOG_PREFIX} {stamp} batch transcription allowed again (was paused: {previous}); idle requirement {self.idle_seconds:.0f}s', flush=True)
        return blocked

    def record(self, audio_seconds, decode_seconds, windows, words):
        with self.stats_lock:
            self.summary_audio_seconds += audio_seconds
            self.summary_decode_seconds += decode_seconds
            self.summary_windows += windows
            self.summary_words += words
            elapsed = time.time() - self.summary_started
            if elapsed < SUMMARY_LOG_INTERVAL_SECONDS:
                return
            line = f'{LOG_PREFIX} last {elapsed:.0f}s: transcribed {self.summary_audio_seconds:.0f}s of audio in {self.summary_windows} windows, {self.summary_words} words, {self.summary_decode_seconds:.1f}s of model time'
            self.summary_started = time.time()
            self.summary_audio_seconds = 0.0
            self.summary_decode_seconds = 0.0
            self.summary_windows = 0
            self.summary_words = 0
        print(line, flush=True)

    def transcribe_segment(self, audio, start_cut, final):
        total = audio.size
        cut = start_cut
        kept = []
        windows = 0
        decode_seconds = 0.0
        blocked = None
        while cut < total:
            blocked = self.check_blocked()
            if blocked:
                break
            window_start = max(0, cut - self.left_context_samples)
            window_end = min(total, window_start + self.window_samples)
            is_last = window_end == total
            if is_last and final:
                next_cut = total
            else:
                zone_start = window_end - self.overlap_samples
                zone_end = window_end - self.tail_guard_samples
                if zone_start <= cut:
                    break
            started = time.time()
            with self.model_lock:
                raw_words = self.transcribe_window(audio[window_start:window_end])
            decode_seconds += time.time() - started
            windows += 1
            words = []
            for raw in raw_words:
                words.append({
                    'word': raw['word'],
                    'start': window_start + int(round(float(raw['start']) * SAMPLE_RATE)),
                    'end': window_start + int(round(float(raw['end']) * SAMPLE_RATE)),
                })
            if not (is_last and final):
                next_cut = choose_cut(words, zone_start, zone_end)
            for word in words:
                middle = (word['start'] + word['end']) // 2
                if middle < cut:
                    continue
                if middle >= next_cut and not (is_last and final):
                    continue
                kept.append({
                    'word': word['word'],
                    'start': round(word['start'] / SAMPLE_RATE, TIMESTAMP_DECIMALS),
                    'end': round(word['end'] / SAMPLE_RATE, TIMESTAMP_DECIMALS),
                })
            cut = next_cut
            if is_last:
                break
        self.record((cut - start_cut) / SAMPLE_RATE, decode_seconds, windows, len(kept))
        return {
            'ok': True,
            'words': kept,
            'completedSamples': cut,
            'busy': blocked is not None,
            'busyReason': blocked['reason'] if blocked else '',
            'retryAfterSeconds': blocked['retryAfterSeconds'] if blocked else 0,
            'windows': windows,
            'decodeSeconds': decode_seconds,
        }

    def status(self):
        blocked = self.blocked()
        return {
            'ok': True,
            'model': self.model_name,
            'sampleRate': SAMPLE_RATE,
            'windowSeconds': self.window_seconds,
            'idleSeconds': self.idle_seconds,
            'busy': blocked is not None,
            'busyReason': blocked['reason'] if blocked else '',
            'retryAfterSeconds': blocked['retryAfterSeconds'] if blocked else 0,
        }


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, format, *args):
            return

        def reply(self, code, body):
            data = json.dumps(body).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if urlparse(self.path).path != '/status':
                self.reply(404, {'ok': False, 'error': f'unknown path {self.path}'})
                return
            self.reply(200, service.status())

        def do_POST(self):
            parsed = urlparse(self.path)
            length = int(self.headers.get('Content-Length') or 0)
            body = self.rfile.read(length)
            if parsed.path != '/transcribe':
                self.reply(404, {'ok': False, 'error': f'unknown path {self.path}'})
                return
            if length == 0 or length % BYTES_PER_SAMPLE != 0:
                self.reply(400, {'ok': False, 'error': f'body must be raw float32 little-endian mono PCM at {SAMPLE_RATE} Hz, got {length} bytes'})
                return
            query = parse_qs(parsed.query)
            final = query.get('final', ['0'])[0] == '1'
            audio = np.frombuffer(body, dtype='<f4')
            start_cut = int(query.get('context', ['0'])[0])
            if start_cut < 0 or start_cut >= audio.size:
                self.reply(400, {'ok': False, 'error': f'context {start_cut} is outside the {audio.size} samples sent'})
                return
            try:
                self.reply(200, service.transcribe_segment(audio, start_cut, final))
            except Exception as err:
                import traceback
                self.reply(500, {'ok': False, 'error': traceback.format_exc()})
                print(f'{LOG_PREFIX} transcribe failed on a {audio.size / SAMPLE_RATE:.1f}s segment: {err!r}', flush=True)

    return Handler


def start_batch_server(host, port, service):
    server = ThreadingHTTPServer((host, port), make_handler(service))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f'{LOG_PREFIX} listening on http://{host}:{port} (window {service.window_seconds:.1f}s, runs only after {service.idle_seconds:.0f}s without typing)', flush=True)
    return server
