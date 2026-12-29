/* Global hotkey listening and feedback for Linux. */
import child_process from "child_process";
import fs from "fs";

const EV_KEY = 1;
export const KEY_KP6 = 77;

// struct input_event on 64-bit: timeval (16 bytes), u16 type, u16 code, s32 value
const EVENT_SIZE = 24;
const DEVICE_SCAN_INTERVAL_MS = 3000;

/** /dev/input paths of input devices that have a numpad 6 key. */
function findKeyboards(): string[] {
    const blocks = fs.readFileSync("/proc/bus/input/devices", "utf8").split("\n\n");
    const paths: string[] = [];
    for (const block of blocks) {
        const event = block.match(/^H: Handlers=.*\b(event\d+)/m)?.[1];
        const words = block.match(/^B: KEY=(.*)$/m)?.[1].trim().split(/\s+/).reverse();
        if (!event || !words) continue;
        // Bitmap of supported keys: 64-bit hex words, most significant first.
        const hasKey = (code: number) => {
            const word = BigInt("0x" + (words[Math.floor(code / 64)] || "0"));
            return ((word >> BigInt(code % 64)) & 1n) === 1n;
        };
        if (hasKey(KEY_KP6)) paths.push("/dev/input/" + event);
    }
    return paths;
}

/** Calls back for every physical key press and release, whichever window has focus. Autorepeat is ignored. */
export function listenToKeys(onKey: (code: number, down: boolean) => void) {
    const readers = new Map<string, child_process.ChildProcess>();

    function open(path: string) {
        // One `cat` per device rather than fs streams: a read here blocks until
        // a key is pressed, and a few of those would use up every thread in
        // libuv's pool and stall all other file access.
        const reader = child_process.spawn("cat", [path], { stdio: ["ignore", "pipe", "pipe"] });
        readers.set(path, reader);
        const held = new Set<number>();
        let pending = Buffer.alloc(0);
        reader.stdout.on("data", (data: Buffer) => {
            pending = Buffer.concat([pending, data]);
            while (pending.length >= EVENT_SIZE) {
                const type = pending.readUInt16LE(16);
                const code = pending.readUInt16LE(18);
                const value = pending.readInt32LE(20);
                pending = pending.subarray(EVENT_SIZE);
                if (type !== EV_KEY || value > 1) continue;
                if (value) held.add(code);
                else held.delete(code);
                onKey(code, value === 1);
            }
        });
        reader.stderr.on("data", (data: Buffer) => console.warn(`Keyboard ${path}: ${data.toString().trim()}`));
        reader.on("error", err => console.error(`Keyboard ${path}:`, err));
        reader.on("close", () => {
            readers.delete(path);
            // Unplugged mid-press: the release will never arrive.
            for (const code of held) onKey(code, false);
        });
    }

    function scan() {
        for (const path of findKeyboards()) {
            if (!readers.has(path)) open(path);
        }
    }
    scan();
    console.log(`Listening for hotkeys on ${[...readers.keys()].join(", ") || "no keyboards"}`);
    setInterval(scan, DEVICE_SCAN_INTERVAL_MS);
    process.on("exit", () => { for (const reader of readers.values()) reader.kill(); });
}

/** Stops Hyprland passing a key on to the focused window while we run. Does nothing on other desktops. */
export function swallowKeyInHyprland(code: number) {
    if (!process.env.HYPRLAND_INSTANCE_SIGNATURE) return;
    const key = `code:${code + 8}`; // XKB keycodes are evdev codes + 8
    const hyprctl = (...args: string[]) => child_process.spawnSync("hyprctl", args, { encoding: "utf8" }).stdout || "";
    const isBound = () => {
        try {
            return (JSON.parse(hyprctl("binds", "-j")) as { keycode: number; modmask: number }[])
                .some(bind => bind.keycode === code + 8 && bind.modmask === 0);
        } catch {
            return true;
        }
    };
    if (isBound()) return;
    // Reloading the Hyprland config drops runtime binds, so keep it in place.
    const ensure = () => {
        if (!isBound()) hyprctl("eval", `hl.bind("${key}", hl.dsp.no_op())`);
    };
    ensure();
    setInterval(ensure, DEVICE_SCAN_INTERVAL_MS);
    process.on("exit", () => hyprctl("eval", `hl.unbind("${key}")`));
}

// ====== Beep ======

const BEEP_SAMPLE_RATE = 48000;
const BEEP_AMPLITUDE = 0.125;
const BYTES_PER_SAMPLE = 2;

/** A tone as signed 16-bit mono samples. */
function toneSamples(frequency: number, durationMs: number): Buffer {
    const count = Math.round(BEEP_SAMPLE_RATE * durationMs / 1000);
    const samples = Buffer.alloc(count * BYTES_PER_SAMPLE);
    for (let i = 0; i < count; i++) {
        const value = Math.sin(2 * Math.PI * frequency * i / BEEP_SAMPLE_RATE) * BEEP_AMPLITUDE;
        samples.writeInt16LE(Math.round(value * 32767), i * BYTES_PER_SAMPLE);
    }
    return samples;
}

/** Plays a tone through the sound server, or straight to the sound card if there isn't one. */
export function beep(frequency: number, durationMs: number): Promise<void> {
    // Not ffmpeg for the sound server: it exits without waiting for what it sent to be played, which cut the whole beep off.
    let command = "pacat";
    let args = ["--playback", "--raw", "--format=s16le", `--rate=${BEEP_SAMPLE_RATE}`, "--channels=1", "--client-name=fastvoice", "--stream-name=Beep"];
    if (!fs.existsSync(`${process.env.XDG_RUNTIME_DIR}/pulse/native`)) {
        // Prefer a USB headset; card 0 is often an HDMI output.
        const cards = fs.readdirSync("/proc/asound").filter(x => /^card\d+$/.test(x));
        const card = cards.find(x => fs.existsSync(`/proc/asound/${x}/usbid`)) || cards[0] || "card0";
        command = "ffmpeg";
        args = ["-loglevel", "error", "-f", "s16le", "-ar", String(BEEP_SAMPLE_RATE), "-ac", "1", "-i", "pipe:0", "-ac", "2", "-f", "alsa", `plughw:${card.slice("card".length)},0`];
    }
    return new Promise(resolve => {
        const player = child_process.spawn(command, args, { stdio: ["pipe", "ignore", "pipe"] });
        player.stderr.on("data", (data: Buffer) => console.warn("beep: " + data.toString().trim()));
        player.on("error", err => console.warn("beep:", err.stack));
        player.stdin.on("error", err => console.warn("beep:", err.stack));
        player.on("close", () => resolve());
        player.stdin.end(toneSamples(frequency, durationMs));
    });
}
