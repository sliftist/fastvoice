"""Audio capture subprocess.

Runs in its own process so PortAudio's input callback never has to wait on
the parent's GIL. When the parent is busy inside model.transcribe(), this
process keeps draining the mic into an in-memory queue, then a writer
thread ships frames over stdout to the parent. Even a multi-second parent
stall just makes our in-memory queue grow — PortAudio's own ring buffer
never overflows because our callback always runs immediately.

Wire format (binary stdout):
    repeated chunks of: <8B micWallSec f64><8B recvWallSec f64><4B nbytes u32><nbytes int16 audio>

Wall-clock times are absolute time.time() values; the parent subtracts its
own PROGRAM_START_TIME to convert to "program seconds".
"""

import os
import struct
import sys
import threading
import time
import queue as _queue

import sounddevice as sd

# Force stdout to binary mode on Windows so the OS doesn't translate '\n'
# bytes inside our audio payload into '\r\n' and corrupt the stream.
if sys.platform == "win32":
    import msvcrt
    msvcrt.setmode(sys.stdout.fileno(), os.O_BINARY)

# stderr stays text — diagnostic prints from here surface in the parent.
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SAMPLE_RATE = 16000
SECONDS_PER_CHUNK = 0.16
SAMPLES_PER_CHUNK = int(SAMPLE_RATE * SECONDS_PER_CHUNK)

_HEADER = struct.Struct("<ddI")
_outQueue: "_queue.Queue[tuple[bytes, float, float]]" = _queue.Queue()
_stdoutBin = sys.stdout.buffer

_paClockOffset = None
_adcWarned = False


def handle_audio_data(audio_data, frames, t, status):
    global _paClockOffset, _adcWarned
    if status:
        # Should be vanishingly rare now that capture has its own process —
        # if we still see this, something is wrong at the driver level.
        print(f"[capture] Audio status (non-fatal): {status}", file=sys.stderr, flush=True)
    recvWallSec = time.time()
    chunkDur = frames / SAMPLE_RATE
    if t.inputBufferAdcTime > 0:
        if _paClockOffset is None:
            _paClockOffset = time.time() - t.currentTime
        micWallSec = t.inputBufferAdcTime + _paClockOffset
    else:
        if not _adcWarned:
            _adcWarned = True
            print(
                "[capture] PortAudio inputBufferAdcTime=0 on this backend - "
                "mic-stack timing not available (try forcing WASAPI if you want it).",
                file=sys.stderr, flush=True,
            )
        micWallSec = recvWallSec - chunkDur
    # Copy out of PortAudio's buffer before returning — the callback is the
    # only place that's guaranteed to see fresh samples.
    _outQueue.put((audio_data.tobytes(), micWallSec, recvWallSec))


def writerLoop():
    """Drain _outQueue to stdout. If the parent dies, stdout breaks and we exit."""
    try:
        while True:
            payload, micWallSec, recvWallSec = _outQueue.get()
            _stdoutBin.write(_HEADER.pack(micWallSec, recvWallSec, len(payload)))
            _stdoutBin.write(payload)
            _stdoutBin.flush()
    except (BrokenPipeError, OSError) as e:
        print(f"[capture] stdout closed ({e!r}), exiting.", file=sys.stderr, flush=True)
        os._exit(0)


def main():
    threading.Thread(target=writerLoop, daemon=True).start()
    with sd.InputStream(
        callback=handle_audio_data,
        channels=1,
        blocksize=SAMPLES_PER_CHUNK,
        samplerate=SAMPLE_RATE,
        dtype="int16",
        latency="high",
    ) as stream:
        try:
            info = sd.query_devices(stream.device, "input")
            devName = info.get("name", "?")
            devHigh = float(info.get("default_high_input_latency", 0.0))
        except Exception:
            devName, devHigh = "?", 0.0
        print(
            f"[capture] device='{devName}' stream.latency={stream.latency:.3f}s "
            f"default_high_input_latency={devHigh:.3f}s",
            file=sys.stderr, flush=True,
        )
        # Block forever — the audio callback fires on PortAudio's thread,
        # the writer drains the queue. Parent terminate() ends the process.
        while True:
            time.sleep(3600)


if __name__ == "__main__":
    main()
