/* Win32 virtual keyboard bindings via koffi.
 *
 * Sends raw keyboard input to whatever window currently has focus via
 * SendInput. The window-targeting (PostMessage-to-HWND) path from
 * voicetyping/virtualkeyboard.ts isn't used here.
 *
 * The SendInput call goes through koffi's `.async()`, which dispatches the
 * native call on libuv's threadpool the same way ffi-napi did. A synchronous
 * SendInput call blocks Node's main thread for as long as the OS takes to
 * inject the input — which on Windows can hitch the whole machine's input
 * pipeline (visible as mouse cursor lag) when many calls land in quick
 * succession. The threadpool path keeps the JS event loop free.
 *
 * Each call allocates a small fresh INPUT buffer rather than reusing a shared
 * one — async calls overlap, so a shared buffer would race on its fields.
 */
import koffi from "koffi";
import os from "os";

// Layout (x64):
//   0  type        (DWORD)
//   4  padding     (anonymous union alignment)
//   8  wVk         (WORD)
//  10  wScan       (WORD)
//  12  dwFlags     (DWORD)
//  16  time        (DWORD)
//  24  dwExtraInfo (ULONG_PTR, 8-byte aligned)
// Total INPUT (including unused MOUSEINPUT space in the union) is 40 bytes
// on x64 / 28 on x86 — that's what we hand to SendInput as cbSize.
const INPUT_SIZE = os.arch() === "x64" ? 40 : 28;

const user32 = koffi.load("user32.dll");
const SendInput = user32.func("SendInput", "uint", ["uint", "void *", "int"]);

const INPUT_KEYBOARD = 1;
const KEYEVENTF_EXTENDEDKEY = 0x0001;
const KEYEVENTF_KEYUP = 0x0002;
const KEYEVENTF_SCANCODE = 0x0008;
const extendedKeyPrefix = 0xe000;

// Field offsets within the KEYBDINPUT sub-struct (which starts at offset 8).
const OFF_WVK = 8;
const OFF_WSCAN = 10;
const OFF_DWFLAGS = 12;

function makeEntry(wVk: number, wScan: number, dwFlags: number) {
    // Per-call allocation: overlapping .async() calls each need their own
    // buffer, since the threadpool is still reading from one while we're
    // setting up the next.
    const buf = Buffer.alloc(INPUT_SIZE);
    buf.writeUInt32LE(INPUT_KEYBOARD, 0);
    buf.writeUInt16LE(wVk, OFF_WVK);
    buf.writeUInt16LE(wScan, OFF_WSCAN);
    buf.writeUInt32LE(dwFlags, OFF_DWFLAGS);
    return buf;
}

function sendInputAsync(buf: Buffer): Promise<number> {
    return new Promise((resolve, reject) => {
        SendInput.async(1, buf, INPUT_SIZE, (err: Error | null, result: number) => {
            if (err) reject(err);
            else resolve(result);
        });
    });
}

export function KeyToggle(keyCode: number, type: "down" | "up") {
    return sendInputAsync(makeEntry(keyCode, 0, type === "up" ? KEYEVENTF_KEYUP : 0));
}

export function ScanKeyToggle(keyCode: number, type: "down" | "up") {
    const isExtended = (keyCode & extendedKeyPrefix) === extendedKeyPrefix;
    const scanCode = isExtended ? keyCode - extendedKeyPrefix : keyCode;
    const flags = KEYEVENTF_SCANCODE
        | (isExtended ? KEYEVENTF_EXTENDEDKEY : 0)
        | (type === "up" ? KEYEVENTF_KEYUP : 0);
    return sendInputAsync(makeEntry(0, scanCode, flags));
}

type Modifiers = "CTRL" | "SHIFT" | "ALT";

export async function typeKey(keyCode: number, ...modifiers: Modifiers[]) {
    for (const m of modifiers) await ScanKeyToggle(SCAN_KEYCODES[m], "down");
    await KeyToggle(keyCode, "down");
    await KeyToggle(keyCode, "up");
    for (const m of modifiers) await ScanKeyToggle(SCAN_KEYCODES[m], "up");
}

export async function typeSpecialKey(keyCode: number, ...modifiers: Modifiers[]) {
    console.log("typeSpecialKey", keyCode.toString(16), modifiers);
    for (const m of modifiers) await ScanKeyToggle(SCAN_KEYCODES[m], "down");
    await ScanKeyToggle(keyCode, "down");
    await ScanKeyToggle(keyCode, "up");
    for (const m of modifiers) await ScanKeyToggle(SCAN_KEYCODES[m], "up");
}

export const virtualKeyMap: { [ch: string]: number } = {
    ".": 0xBE, ",": 0xBC, "!": 0x31, "?": 0xBF, " ": 0x20,
    "'": 0xDE, "\"": 0xDE, ":": 0xBA, ";": 0xBA, "-": 0xBD,
    "(": 0x39, ")": 0x30, "{": 0xDB, "}": 0xDD, "[": 0xDB, "]": 0xDD,
    "<": 0xBC, ">": 0xBE, "=": 0xBB, "+": 0xBB, "/": 0xBF, "\\": 0xDC, "|": 0xDC,
    "@": 0x32, "#": 0x33, "$": 0x34, "%": 0x35, "^": 0x36, "&": 0x37, "*": 0x38,
    "_": 0xBD, "~": 0xC0, "`": 0xC0, "\n": 0x0D,
};
const USES_SHIFT: { [key: string]: true } = {
    "!": true, "@": true, "#": true, "$": true, "%": true, "^": true, "&": true,
    "*": true, "(": true, ")": true, ":": true, "\"": true, "<": true, ">": true,
    "?": true, "{": true, "}": true, "|": true, "_": true, "+": true, "~": true,
    "\n": true,
};

export const KEYCODES = {
    "ESC": 0x1B, "ENTER": 0x0D, "TAB": 0x09, "BACKSPACE": 0x08,
    "CAPSLOCK": 0x14, "DELETE": 0x2E, "INSERT": 0x2D,
    "HOME": 0x24, "END": 0x23, "PAGEUP": 0x21, "PAGEDOWN": 0x22,
    "F1": 0x70, "F2": 0x71, "F3": 0x72, "F4": 0x73, "F5": 0x74, "F6": 0x75,
    "F7": 0x76, "F8": 0x77, "F9": 0x78, "F10": 0x79, "F11": 0x7A, "F12": 0x7B,
    "NUMLOCK": 0x90, "SCROLLLOCK": 0x91, "PAUSE": 0x13, "PRINTSCREEN": 0x2C,
    "WIN": 0x5B, "MENU": 0x5D,
    "NUMPAD0": 0x60, "NUMPAD1": 0x61, "NUMPAD2": 0x62, "NUMPAD3": 0x63,
    "NUMPAD4": 0x64, "NUMPAD5": 0x65, "NUMPAD6": 0x66, "NUMPAD7": 0x67,
    "NUMPAD8": 0x68, "NUMPAD9": 0x69,
    "NUMPAD+": 0x6B, "NUMPAD-": 0x6D, "NUMPAD*": 0x6A, "NUMPAD/": 0x6F,
    "NUMPADENTER": 0x0D, "NUMPAD.": 0x6E, "NUMPAD,": 0x6E,
    "NUMPADNUMLOCK": 0x90,
    "NUMPADPAGEUP": 0x21, "NUMPADDOWN": 0x28, "NUMPADLEFT": 0x25,
    "NUMPADRIGHT": 0x27, "NUMPADHOME": 0x24, "NUMPADEND": 0x23,
};

export const SCAN_KEYCODES: { [key: string]: number } = {
    "SHIFT": 0x2A, "CTRL": 0x1D, "ALT": 0x38,
    "LEFTSHIFT": 0x2A, "RIGHTSHIFT": 0x36,
    "LEFTCTRL": 0x1D, "RIGHTCTRL": 0x1D,
    "LEFTALT": 0x38, "RIGHTALT": 0x38,
    "LEFTWIN": 0x5B, "RIGHTWIN": 0x5C, "LEFTMENU": 0x38,
    "UP": 0xe048, "DOWN": 0xe050, "LEFT": 0xe04b, "RIGHT": 0xe04d,
    "HOME": 0xe047, "END": 0xe04f, "PAGEUP": 0xe049, "PAGEDOWN": 0xe051,
    "INSERT": 0xe052, "DELETE": 0xe053, "PRINTSCREEN": 0xe037, "PAUSE": 0xe045,
    "ENTER": 0x1C,
};

export function getKeyCode(ch: string) {
    return virtualKeyMap[ch] || ch.toUpperCase().charCodeAt(0);
}

export async function typeText(text: string) {
    let pendingModifiers: Modifiers[] = [];
    let nextIsModifier = false;
    let nextIsEscaped = false;
    for (const ch of text) {
        if (nextIsEscaped) {
            if (ch === "H") {
                await typeSpecialKey(SCAN_KEYCODES.HOME, ...pendingModifiers);
            } else if (ch === "E") {
                await typeSpecialKey(SCAN_KEYCODES.END, ...pendingModifiers);
            } else if (ch === "n") {
                await typeSpecialKey(SCAN_KEYCODES.ENTER, ...pendingModifiers);
            } else if (ch === "D") {
                // \D was a vscode timing workaround in voicetyping; the async
                // SendInput path paces itself through libuv so we don't add
                // explicit delay here.
            } else {
                console.warn(`Unknown escape sequence ${ch}`);
            }
            nextIsEscaped = false;
            continue;
        }
        if (nextIsModifier) {
            if (ch === "c") pendingModifiers.push("CTRL");
            else if (ch === "s") pendingModifiers.push("SHIFT");
            else if (ch === "a") pendingModifiers.push("ALT");
            else console.warn(`Unknown modifier ${ch}`);
            nextIsModifier = false;
            continue;
        }
        if (ch === "^") { nextIsModifier = true; continue; }
        if (ch === "\\") { nextIsEscaped = true; continue; }
        if (ch === "\n") {
            await typeSpecialKey(SCAN_KEYCODES.ENTER, ...pendingModifiers);
            pendingModifiers = [];
            continue;
        }

        const usesShift = ch.match(/[A-Z]/) || USES_SHIFT[ch];
        if (usesShift) await KeyToggle(0x10, "down");
        const code = getKeyCode(ch);
        await typeKey(code, ...pendingModifiers);
        pendingModifiers = [];
        if (usesShift) await KeyToggle(0x10, "up");
    }
}
