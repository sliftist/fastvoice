import child_process from "child_process";
import ws from "ws";
import os from "os";
import { blue, magenta, red } from "socket-function/src/formatting/logColors";
import fs from "fs";
import { lazy } from "socket-function/src/caching";
import { typeText } from "./virtualkeyboard";
import { runInSerial } from "socket-function/src/batching";
import { delay } from "socket-function/src/batching";
import { GlobalKeyboardListener } from "node-global-key-listener";

// Beep feedback for voice-typing toggle. The ffi-napi based kernel32.Beep
// call from voicetyping/main.ts doesn't build cleanly against current Node
// ABIs, so we drive Beep through a tiny PowerShell call instead — same
// audible result, no native add-on to keep in sync with Node releases.
const kernel32 = {
    Beep(frequency: number, duration: number) {
        try {
            child_process.spawnSync("powershell.exe", [
                "-NoProfile", "-Command", `[console]::beep(${frequency}, ${duration})`,
            ], { stdio: "ignore" });
        } catch { /* feedback only; never block typing on a beep failure */ }
        return true;
    },
};
// 
// State for voice typing toggle
let isVoiceTypingEnabled = true;

// I guess I could just use audio typing. Are we not logging how long it took to measure it? Okay, so I was thinking will this work? for long sentences? It's definitely gonna mess up our punctuation. but I think it's not too bad. I don't know if we should reduce our minimum sentence. gap thing. And I mean if we talk in sentences. and we end the sentence and then we start the next sentence, I think it'll work fairly well. 

// Setup global keyboard listener
const keyboard = new GlobalKeyboardListener();

// Play a sound using the Windows API
async function playSound(frequency: number, duration: number) {
    if (os.platform() !== "win32") return;
    return new Promise<void>((resolve, reject) => {
        try {
            kernel32.Beep(frequency, duration);
            void setTimeout(resolve, duration);
        } catch (err) {
            reject(err);
        }
    });
}

// Toggle voice typing and play feedback sound
async function toggleVoiceTyping() {
    isVoiceTypingEnabled = !isVoiceTypingEnabled;
    // Play different frequencies for on/off
    console.log(magenta(`Voice typing ${isVoiceTypingEnabled ? "enabled" : "disabled"}`));
    await playSound(isVoiceTypingEnabled ? 1200 : 100, 500);
}

// Active connection to voice2.py — used by hotkeys to send commands like FLUSH.
let activeVoiceWs: ws | null = null;

function sendVoiceCommand(cmd: string) {
    const client = activeVoiceWs;
    if (!client || client.readyState !== ws.OPEN) {
        console.warn(red(`Voice command "${cmd}" dropped — voice2 websocket not open`));
        return;
    }
    client.send(cmd);
    console.log(magenta(`Sent "${cmd}" to voice2`));
}

// Track ctrl key state so we can suppress voice typing while it's held.
// Typing characters into a ctrl-modified shortcut would fire unintended
// commands in the focused app (ctrl+s, ctrl+a, etc.) — never safe.
let ctrlDown = false;
void keyboard.addListener(function (e) {
    const { name, state } = e;
    if (name === "LEFT CTRL" || name === "RIGHT CTRL") {
        ctrlDown = state === "DOWN";
    }
    if (name === "NUMPAD 6" && state === "DOWN") {
        console.log("Toggling voice typing");
        setTimeout(() => void toggleVoiceTyping(), 0);
        return true;
    }
    if (name === "NUMPAD 1" && state === "DOWN") {
        // Tell voice2.py to finalize whatever it has pending right now (final
        // transcribe pass on the current session, then reset). No press-and-hold
        // recording — just a "finish now" trigger.
        sendVoiceCommand("FLUSH");
        return true;
    }
});

let getReplaces = lazy(() => {
    let rawFile = fs.readFileSync("replaces.yaml", "utf8");
    let lines = rawFile.split("\n").filter(x => x.trim());

    return Object.fromEntries(lines.map(x => {
        let [key, value] = x.split(" = ");
        if (!value) {
            [key, value] = x.split("=");
        }
        try {
            key = JSON.parse(key);
        } catch { }
        try {
            value = JSON.parse(value);
        } catch { }

        return [key, value];
    }));
});
setInterval(() => {
    getReplaces.reset();
}, 5000);

let history = "";
let prevInsideQuote = false;
// Last non-whitespace character we typed out. Used to decide whether to inject
// a sentence-ending period when a new chunk starts with a capital letter —
// the model often produces capital starts across chunks but no trailing punct
// on the prior chunk, leaving sentences glued together without a break.
let lastTypedChar = "";
const onText = runInSerial(async function onText(text: string) {
    // Return early if voice typing is disabled
    if (!isVoiceTypingEnabled) return;
    if (ctrlDown) {
        console.log(magenta(`Ctrl held — dropping voice text: ${JSON.stringify(text)}`));
        return;
    }

    // Wire protocol from voice2.py: every message is JSON with { text, continuation, punctuation }.
    // `continuation` = true when the chunk is part of an in-progress utterance
    // and the hallucination filters should be skipped.
    // `punctuation` = true when the model itself emits periods/capitals — in
    // that case we skip the sentence-break injection below.
    let isContinuation = false;
    let modelProducesPunctuation = false;
    try {
        const parsed = JSON.parse(text);
        if (parsed && typeof parsed.text === "string") {
            text = parsed.text;
            isContinuation = parsed.continuation === true;
            modelProducesPunctuation = parsed.punctuation === true;
        }
    } catch {
        // If it doesn't parse as JSON, treat the raw string as a fresh chunk
        // (e.g. for back-compat or manual testing via websocket).
    }

    // Replace non-ascii characters with ""
    text = text.replace(/[^\x00-\xFF]/g, "");
    console.log(blue((isContinuation ? "[cont] " : "") + JSON.stringify(text)));

    // Phrases the model commonly hallucinates from silence/noise. If the WHOLE
    // chunk is just one of these (case/punctuation-insensitive), drop the
    // entire chunk and emit nothing.
    const DROP_IF_WHOLE_OUTPUT = [
        "thank you",
        "thank you so much",
        "thanks",
        "thanks for watching",
        "thanks for watching!",
        "bye",
        "bye bye",
        "you",
        "okay",
        "ok",
        "mm",
        "hmm",
        "uh huh",
    ];
    // Phrases stripped from the END of any chunk. Whisper tends to tack these
    // on as a sign-off when transcribing speech that trails into silence.
    const STRIP_AT_END = ["bye", "thank you", "thanks"];

    const normalize = (s: string) => s.toLowerCase().replace(/[.!?,]+$/g, "").trim();

    // Only apply hallucination filters to fresh-utterance chunks. Continuation
    // chunks (part of speech we've already started typing) keep all their text.
    if (!isContinuation) {
        if (DROP_IF_WHOLE_OUTPUT.includes(normalize(text))) {
            console.log(magenta(`Dropping hallucinated whole-chunk: ${JSON.stringify(text)}`));
            return;
        }

        // Strip trailing sign-offs. Loop because there can be multiple in a row
        // ("...okay. Thank you. Bye.").
        while (true) {
            const trimmed = text.replace(/[\s.!?,]+$/g, "");
            const lower = trimmed.toLowerCase();
            const hit = STRIP_AT_END.find(p => lower.endsWith(p) && (lower.length === p.length || /\s/.test(lower[lower.length - p.length - 1])));
            if (!hit) break;
            const cutAt = trimmed.length - hit.length;
            text = trimmed.substring(0, cutAt);
            console.log(magenta(`Stripped trailing "${hit}" — now: ${JSON.stringify(text)}`));
        }

        if (!text.trim()) return;
    }

    // Remove filler words. Use of filler words can cause the AI to start using low-quality training data.
    const fillerWords = ["uh", "uhs", "um"];

    for (const filler of fillerWords) {
        let i = 0;
        while (i < text.length) {
            const index = text.toLowerCase().indexOf(filler, i);
            if (index === -1) break;
            i = index + 1;

            const match = text.substring(index, index + filler.length);
            const wasCapitalized = match !== match.toLowerCase();
            let start = index;
            let end = index + filler.length;

            const charBefore = text[index - 1];
            const charAfter = text[index + filler.length];

            // Check if character is a letter
            const isLetter = (char: string | undefined) => char && /[a-zA-Z]/.test(char);

            // One side must have a space, the other must be undefined or not a letter
            const hasSpaceBefore = charBefore === " ";
            const hasSpaceAfter = charAfter === " ";
            const beforeOk = charBefore === undefined || !isLetter(charBefore);
            const afterOk = charAfter === undefined || !isLetter(charAfter);

            // Must have space on one side and the other side must not be a letter
            const validMatch = (hasSpaceBefore && afterOk) || (hasSpaceAfter && beforeOk);

            if (!validMatch) {
                continue;
            }

            // Remove space after if exists, otherwise space before
            if (hasSpaceAfter) {
                end++;
            } else if (hasSpaceBefore) {
                start--;
            }

            text = text.substring(0, start) + text.substring(end);

            // Capitalize next letter if removed word was capitalized
            if (wasCapitalized && text[start] && text[start] !== text[start].toUpperCase()) {
                text = text.substring(0, start) + text[start].toUpperCase() + text.substring(start + 1);
            }
        }
    }

    text = text.trim() + " ";

    let replaces = getReplaces();
    let anyReplaces = false;
    for (let [key, value] of Object.entries(replaces)) {
        if (text.toLowerCase().includes(key.toLowerCase())) {
            anyReplaces = true;
            key = key.replaceAll(/[.*+?^${}()|[\]\\]/g, "\\$&");
            text = text.replaceAll(new RegExp(key, "gi"), value);
        }
    }
    if (text.includes("^")) {
        text = text.trim();
        if (text.endsWith(".")) {
            text = text.slice(0, -1);
        }
    }
    text = text.replaceAll("\n ", "\n");

    // Inject a sentence break when the MODEL split a single utterance into
    // multiple chunks and the second chunk starts with a capital letter
    // without the first one ending in punctuation. This is only meaningful
    // for continuation chunks — a fresh chunk is a brand new utterance and
    // we have no idea what the user's editor cursor sits next to.
    // Skipped when the model itself emits punctuation: a missing period there
    // means the model decided one wasn't appropriate, so forcing one in is wrong.
    if (isContinuation && !modelProducesPunctuation) {
        const leadingMatch = text.match(/^\s*/);
        const leadingSpaces = leadingMatch ? leadingMatch[0] : "";
        const firstNonSpace = text[leadingSpaces.length];
        const isCapital = firstNonSpace && firstNonSpace >= "A" && firstNonSpace <= "Z";
        const lastIsPunct = lastTypedChar && /[.!?]/.test(lastTypedChar);
        const lastIsWord = lastTypedChar && /[a-zA-Z0-9]/.test(lastTypedChar);
        // Don't treat a leading "I" (standalone or contraction like I'm/I've/I'll/I'd)
        // as a sentence start — it's almost always mid-sentence.
        const rest = text.substring(leadingSpaces.length);
        const isStandaloneI = /^I(?=$|[\s'’])/.test(rest);
        if (isCapital && lastIsWord && !lastIsPunct && !isStandaloneI) {
            text = ". " + text.substring(leadingSpaces.length);
            console.log(magenta(`Injected sentence break before capital start`));
        }
    }

    history += text;
    //console.log(green(JSON.stringify(text)));

    if (ctrlDown) {
        console.log(magenta(`Ctrl held — dropping voice text: ${JSON.stringify(text)}`));
        return;
    }
    // Log every string handed to typeText so we can diff against voice2's
    // console hypothesis lines and pin down where any duplicate is born.
    try {
        fs.appendFileSync("typed.log", new Date().toISOString() + " " + JSON.stringify(text) + "\n");
    } catch (err) {
        console.error("typed.log write failed:", (err as Error).stack ?? err);
    }
    await typeText(text);

    // Update lastTypedChar to the last non-whitespace char of what we just typed,
    // so the next chunk's period-injection decision sees the right state.
    const trimmedRight = text.replace(/\s+$/, "");
    if (trimmedRight) {
        lastTypedChar = trimmedRight[trimmedRight.length - 1];
    }
});

async function runVoiceRecognition() {
    return new Promise<void>((resolve, reject) => {
        let whichWhere = os.platform() === "win32" ? "where" : "which";
        let yarnExec = child_process.execSync(`${whichWhere} yarn`).toString().split("\n")[0].trim();
        let proc = child_process.spawn(yarnExec, ["voice2"], {
            stdio: ["pipe", "pipe", "pipe"]
        });
        proc.stdout.on("data", (data: Buffer) => {
            let text = data.toString();
            if (text.includes("STARTING_LISTENING")) {
                console.log("Voice recognition started");
                resolve();
            }
            process.stdout.write("VOICE " + data.toString());
        });
        proc.stderr.on("data", (data: Buffer) => {
            console.error("VOICE " + data.toString());
        });
    });
}

async function main() {
    //await runVoiceRecognition();
    async function connect() {
        return new Promise<void>((resolve, reject) => {
            let wsClient = new ws("ws://127.0.0.1:6762");
            activeVoiceWs = wsClient;
            wsClient.on("open", () => {
                console.log("Connected");
            });
            wsClient.on("unexpected-response", (req, res) => {
                console.error("Unexpected response", req, res);
            });
            wsClient.on("message", (data: ws.Data) => {
                onText(data.toString()).catch(console.error);
            });
            wsClient.on("error", (err) => {
                console.error(err);
            });
            wsClient.on("close", () => {
                if (activeVoiceWs === wsClient) activeVoiceWs = null;
                resolve();
            });
        });
    }


    while (true) {
        try {
            await connect();
        } catch (err) {
            console.error(err);
        }
        await delay(2000);
    }
}

main().catch(console.error);
