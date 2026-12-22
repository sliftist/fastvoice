"""Pick and prepare a microphone on Linux when there is no sound server to do it.

With PipeWire/PulseAudio reachable through ALSA, PortAudio's default input is the right choice and nothing here matters. Without one (a root desktop session, say, where the PipeWire units refuse to start) the ALSA default is simply card 0, which is often an HDMI output with no microphone, and cards come up muted.

Set FASTVOICE_MIC to part of a device name to choose a microphone explicitly.
"""
import ctypes
import glob
import os
import re
import sys

import sounddevice as sd


def _log(message: str) -> None:
    print(f'[capture] {message}', file=sys.stderr, flush=True)


def _card_of(device: dict) -> int | None:
    match = re.search(r'\(hw:(\d+),\d+\)', device['name'])
    return int(match.group(1)) if match else None


def _is_usb(card: int | None) -> bool:
    return card is not None and os.path.exists(f'/proc/asound/card{card}/usbid')


def pick_input_device() -> int | None:
    """PortAudio device index to record from; None means PortAudio's own default."""
    inputs = [(i, d) for i, d in enumerate(sd.query_devices()) if d['max_input_channels'] > 0]
    wanted = os.environ.get('FASTVOICE_MIC')
    if wanted:
        for i, device in inputs:
            if wanted.lower() in device['name'].lower():
                return i
        raise RuntimeError(f'FASTVOICE_MIC={wanted!r} matches none of {[d["name"] for _, d in inputs]}')

    for name in ('pipewire', 'pulse'):
        for i, device in inputs:
            if device['name'] == name:
                return i

    servers = glob.glob('/run/user/*/pipewire-0')
    if servers:
        raise RuntimeError(f'PipeWire is running at {servers} but PortAudio offers no pipewire or pulse input among {[d["name"] for _, d in inputs]}; refusing to open the hardware directly, which would lock every other program out of it. Install pipewire-alsa.')

    # Straight to hardware. A USB input is a headset or a real mic; onboard inputs are always listed, whether
    # or not anything is plugged into the jack.
    hardware = [(i, d) for i, d in inputs if _card_of(d) is not None]
    hardware.sort(key=lambda item: not _is_usb(_card_of(item[1])))
    return hardware[0][0] if hardware else None


def raise_capture_volume(device: dict) -> None:
    """Unmute the card's microphone and set it to maximum, which is what SILENCE_THRESHOLD is tuned for."""
    card = _card_of(device)
    if card is None:
        return
    try:
        alsa = ctypes.CDLL('libasound.so.2')
    except OSError as e:
        _log(f'cannot check microphone volume: {e}')
        return
    for fn in ('snd_mixer_first_elem', 'snd_mixer_elem_next'):
        getattr(alsa, fn).restype = ctypes.c_void_p
        getattr(alsa, fn).argtypes = [ctypes.c_void_p]
    alsa.snd_mixer_selem_get_name.restype = ctypes.c_char_p

    mixer = ctypes.c_void_p()
    if alsa.snd_mixer_open(ctypes.byref(mixer), 0) != 0:
        return
    try:
        if (alsa.snd_mixer_attach(mixer, f'hw:{card}'.encode()) != 0
                or alsa.snd_mixer_selem_register(mixer, None, None) != 0
                or alsa.snd_mixer_load(mixer) != 0):
            _log(f'cannot open the mixer of card {card}; microphone volume left alone')
            return
        element = alsa.snd_mixer_first_elem(mixer)
        while element:
            elem = ctypes.c_void_p(element)
            name = alsa.snd_mixer_selem_get_name(elem).decode()
            # Boost stages amplify noise past full scale; only the plain capture level belongs at maximum.
            if 'boost' not in name.lower():
                if alsa.snd_mixer_selem_has_capture_switch(elem):
                    alsa.snd_mixer_selem_set_capture_switch_all(elem, 1)
                if alsa.snd_mixer_selem_has_capture_volume(elem):
                    low, high, now = ctypes.c_long(), ctypes.c_long(), ctypes.c_long()
                    alsa.snd_mixer_selem_get_capture_volume_range(elem, ctypes.byref(low), ctypes.byref(high))
                    alsa.snd_mixer_selem_get_capture_volume(elem, 0, ctypes.byref(now))
                    alsa.snd_mixer_selem_set_capture_volume_all(elem, high)
                    _log(f'card {card} {name!r}: unmuted, volume {now.value} -> {high.value}')
            element = alsa.snd_mixer_elem_next(elem)
    finally:
        alsa.snd_mixer_close(mixer)
