import { execFile } from "child_process";
import { promisify } from "util";
import koffi from "koffi";

type Keystroke = { character: string; modifiers: string[] };
export type TypingTarget = (keys: Keystroke[]) => Promise<void>;

const execFileAsync = promisify(execFile);

const win32 = process.platform === "win32" ? koffi.load("user32.dll") : undefined;
const getGUIThreadInfo = win32?.func("bool GetGUIThreadInfo(uint32_t thread, void *info)");
const getWindowThreadProcessId = win32?.func(
    "uint32_t GetWindowThreadProcessId(uintptr_t window, _Out_ uint32_t *pid)",
);
const postMessage = win32?.func(
    "bool PostMessageW(uintptr_t window, uint32_t message, uintptr_t wParam, intptr_t lParam)",
);

export async function captureTypingTarget(): Promise<TypingTarget> {
    if (win32) {
        const pointerSize = koffi.sizeof("void *");
        // GUITHREADINFO starts with two DWORDs, then six HWNDs and a RECT.
        const info = Buffer.alloc(8 + 6 * pointerSize + 16);
        info.writeUInt32LE(info.length);
        if (!getGUIThreadInfo!(0, info)) throw new Error("Could not find the foreground input control");
        const window = pointerSize === 8 ? info.readBigUInt64LE(16) : BigInt(info.readUInt32LE(12));
        if (window === 0n) throw new Error("No foreground input control");
        const pid = [0];
        const thread = getWindowThreadProcessId!(window, pid);
        if (!thread) throw new Error("The foreground input control closed");

        return async keys => {
            const characters = keys.map(({ character, modifiers }) => {
                if (character === "\n" && modifiers.join(" ") === "SHIFT") return "\n";
                if (modifiers.length || character === "Home" || character === "End") {
                    throw new Error("This dictation shortcut is unavailable for targeted Windows input");
                }
                return character === "\n" ? "\r" : character;
            }).join("");
            const currentPid = [0];
            if (getWindowThreadProcessId!(window, currentPid) !== thread || currentPid[0] !== pid[0]) {
                throw new Error("The original input control closed");
            }
            // WM_CHAR delivers UTF-16 to the captured control without translating physical keys.
            for (let i = 0; i < characters.length; i++) {
                if (!postMessage!(window, 0x0102, characters.charCodeAt(i), 1)) {
                    throw new Error("Windows refused text for the original input control");
                }
            }
        };
    }

    if (process.platform !== "linux" || !process.env.HYPRLAND_INSTANCE_SIGNATURE) {
        throw new Error("Targeted dictation requires Windows or Hyprland");
    }
    const { stdout } = await execFileAsync("hyprctl", ["-j", "activewindow"], { timeout: 2000 });
    const { address, pid, acceptsInput } = JSON.parse(stdout);
    if (typeof address !== "string" || !/^0x[0-9a-f]+$/i.test(address) ||
        !Number.isSafeInteger(pid) || acceptsInput === false) {
        throw new Error("No focused Hyprland window");
    }
    const selector = JSON.stringify("address:" + address);

    return async keys => {
        const entries = keys.flatMap(({ character, modifiers }) => {
            const key = specialKeys[character] ?? characterKeys.get(character);
            if (!key) {
                console.warn("No dictation key for", JSON.stringify(character));
                return [];
            }
            const mods = [...new Set([...modifiers, ...(key.shift ? ["SHIFT"] : [])])].join(" ");
            return ['{' + (key.code + 8) + ', "' + mods + '"}'];
        });
        if (!entries.length) return;

        // Check and deliver in one compositor request. Hyprland routes XWayland-to-XWayland
        // shortcuts to the current window, so reject that case when focus has moved.
        const script = `
            local target = hl.get_window(${selector})
            assert(target and target.pid == ${pid}, "The original dictation window closed")
            local active = hl.get_active_window()
            assert(not (target.xwayland and active and active.xwayland and
                        active.address ~= target.address), "Cannot target a background XWayland window")
            for _, entry in ipairs({${entries.join(",")}}) do
                local key = "code:" .. entry[1]
                for _, state in ipairs({"down", "up"}) do
                    local result = hl.dispatch(hl.dsp.send_key_state({
                        window = target, key = key, mods = entry[2], state = state,
                    }))
                    assert(result.ok, result.error)
                end
            end
        `;
        const result = await execFileAsync("hyprctl", ["eval", script], { timeout: 2000 });
        if (result.stdout.trim() !== "ok") throw new Error(result.stdout.trim() || result.stderr.trim());
    };
}

type LinuxKey = { code: number; shift?: boolean };
const specialKeys: Record<string, LinuxKey> = {
    "\n": { code: 28 }, " ": { code: 57 }, "\t": { code: 15 },
    Home: { code: 102 }, End: { code: 107 },
};

// Evdev codes for the US keyboard layout used by the Linux typing backend.
const characterKeys = new Map<string, LinuxKey>();
for (const [firstCode, unshifted, shifted] of [
    [2, "1234567890-=", "!@#$%^&*()_+"],
    [16, "qwertyuiop[]", "QWERTYUIOP{}"],
    [30, "asdfghjkl;'`", 'ASDFGHJKL:"~'],
    [43, "\\zxcvbnm,./", "|ZXCVBNM<>?"],
] as const) {
    [...unshifted].forEach((character, i) => characterKeys.set(character, { code: firstCode + i }));
    [...shifted].forEach((character, i) => characterKeys.set(character, { code: firstCode + i, shift: true }));
}

export function typeText(target: TypingTarget, text: string) {
    const keys: Keystroke[] = [];
    let modifiers: string[] = [];
    for (let i = 0; i < text.length;) {
        const code = text.codePointAt(i)!;
        let character = String.fromCodePoint(code);
        i += character.length;
        if (character === "^") {
            const modifier = ({ c: "CTRL", s: "SHIFT", a: "ALT" } as Record<string, string>)[text[i++]];
            if (modifier) modifiers.push(modifier);
            continue;
        }
        if (character === "\\") {
            const escaped = text[i++];
            if (escaped === "D") continue; // Legacy timing marker.
            const expanded = ({ H: "Home", E: "End", n: "\n", "^": "^", "\\": "\\" } as Record<string, string>)[escaped];
            if (!expanded) {
                console.warn("Unknown dictation escape", escaped);
                continue;
            }
            character = expanded;
        }
        keys.push({ character, modifiers });
        modifiers = [];
    }
    return target(keys);
}
