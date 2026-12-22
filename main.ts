import child_process from "child_process";
import ws from "ws";
import os from "os";
import { blue, magenta, red } from "socket-function/src/formatting/logColors";
import fs from "fs";
import { lazy } from "socket-function/src/caching";
import { captureTypingTarget, TypingTarget, typeText } from "./virtualkeyboard";
import { runInSerial } from "socket-function/src/batching";
import { delay } from "socket-function/src/batching";
import { GlobalKeyboardListener } from "node-global-key-listener";
import { beep, KEY_KP6, listenToKeys, swallowKeyInHyprland } from "./linuxinput";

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
let typingGeneration = 0;

// I guess I could just use audio typing. Are we not logging how long it took to measure it? Okay, so I was thinking will this work? for long sentences? It's definitely gonna mess up our punctuation. but I think it's not too bad. I don't know if we should reduce our minimum sentence. gap thing. And I mean if we talk in sentences. and we end the sentence and then we start the next sentence, I think it'll work fairly well. 

async function playSound(frequency: number, duration: number) {
    if (os.platform() === "linux") return beep(frequency, duration);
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
    typingGeneration++;
    // Play different frequencies for on/off
    console.log(magenta(`Voice typing ${isVoiceTypingEnabled ? "enabled" : "disabled"}`));
    sendTypingState();
    await playSound(isVoiceTypingEnabled ? 1200 : 100, 500);
}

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

function sendTypingState() {
    sendVoiceCommand(isVoiceTypingEnabled ? "TYPING_ENABLED" : "TYPING_DISABLED");
}

function onToggleKey() {
    console.log("Toggling voice typing");
    setTimeout(() => void toggleVoiceTyping(), 0);
}
if (os.platform() === "linux") {
    // Exit normally on a signal, so the exit handlers in linuxinput run.
    for (const signal of ["SIGINT", "SIGTERM", "SIGHUP"] as const) process.on(signal, () => process.exit());
    swallowKeyInHyprland(KEY_KP6);
    listenToKeys((code, down) => {
        if (code === KEY_KP6 && down) onToggleKey();
    });
} else {
    void new GlobalKeyboardListener().addListener(function (e) {
        const { name, state } = e;
        if (name === "NUMPAD 6" && state === "DOWN") {
            onToggleKey();
            return true;
        }
    });
}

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

type SpeechSession = {
    id: number;
    generation: number;
    target: Promise<TypingTarget | null>;
    lastTypedChar: string;
};

const escapeLiteralText = (text: string) => text.replace(/[\\^]/g, character => "\\" + character);

const onText = runInSerial(async function onText(
    session: SpeechSession, text: string, isContinuation: boolean, modelProducesPunctuation: boolean,
) {
    const target = await session.target;
    if (!target || !isVoiceTypingEnabled || session.generation !== typingGeneration) return;
    const { lastTypedChar } = session;

    console.log(blue((isContinuation ? "[cont] " : "") + JSON.stringify(text)));

    if (!text.trim()) return;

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

    const replaces = getReplaces();
    let hasShortcut = false;
    text = escapeLiteralText(text);
    for (let [key, value] of Object.entries(replaces)) {
        key = escapeLiteralText(key);
        if (text.toLowerCase().includes(key.toLowerCase())) {
            const replacement = String(value);
            hasShortcut ||= replacement.includes("^");
            key = key.replaceAll(/[.*+?^${}()|[\]\\]/g, "\\$&");
            text = text.replaceAll(new RegExp(key, "gi"), () => replacement);
        }
    }
    if (hasShortcut) {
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

    // Log every string handed to typeText so we can diff against voice2's
    // console hypothesis lines and pin down where any duplicate is born.
    try {
        fs.appendFileSync("typed.log", new Date().toISOString() + " " + JSON.stringify(text) + "\n");
    } catch (err) {
        console.error("typed.log write failed:", (err as Error).stack ?? err);
    }
    await typeText(target, text);

    // Update lastTypedChar to the last non-whitespace char of what we just typed,
    // so the next chunk's period-injection decision sees the right state.
    const trimmedRight = text.replace(/\s+$/, "");
    if (trimmedRight) {
        session.lastTypedChar = trimmedRight[trimmedRight.length - 1];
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
                sendTypingState();
            });
            wsClient.on("unexpected-response", (req, res) => {
                console.error("Unexpected response", req, res);
            });
            let session: SpeechSession | undefined;
            wsClient.on("message", (data: ws.Data) => {
                if (!isVoiceTypingEnabled) return;
                let message;
                try {
                    message = JSON.parse(data.toString());
                } catch {
                    console.warn("Ignoring dictation without a speech-start event");
                    return;
                }
                if (message?.event === "speech-start" && Number.isSafeInteger(message.sessionId)) {
                    // Start capture immediately. The typing queue may still be delivering older chunks.
                    session = {
                        id: message.sessionId,
                        generation: typingGeneration,
                        lastTypedChar: "",
                        target: captureTypingTarget().catch(err => {
                            console.warn("Could not capture dictation target:", err);
                            return null;
                        }),
                    };
                } else if (typeof message?.text === "string" && message.text.trim()) {
                    if (!session || message.sessionId !== session.id) {
                        console.warn("Ignoring dictation without a matching speech-start event");
                        return;
                    }
                    onText(session, message.text, message.continuation === true, message.punctuation === true)
                        .catch(console.error);
                }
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
