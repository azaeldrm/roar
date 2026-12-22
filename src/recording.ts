import { getNative, requireNative, type Heard, type ModelId, type VoiceErrorCode } from "./native";
import { modelState } from "./models";
import { fixSpelling } from "./spelling";

type ReactNativeModule = {
  Linking?: { openSettings(): Promise<void> };
  PermissionsAndroid?: {
    PERMISSIONS?: { RECORD_AUDIO?: string };
    RESULTS?: { GRANTED?: string };
    check(permission: string): Promise<boolean>;
    request(permission: string): Promise<string>;
  };
};

function loadReactNative(): ReactNativeModule | null {
  try {
    return require("react-native") as ReactNativeModule;
  } catch {
    return null;
  }
}

/**
 * Inserts dictated `said` text at selection `at` (replacing a selected range if start < end), with spaces separating
 * neighboring words; appends at the end without `at`. Returns the updated text and cursor index just after `said`.
 */
export function insertSaid(
  text: string,
  said: string,
  at?: { start: number; end: number },
): { text: string; cursor: number } {
  const start = Math.max(0, Math.min(at?.start ?? text.length, text.length));
  const end = Math.max(start, Math.min(at?.end ?? start, text.length));
  const before = text.slice(0, start);
  const after = text.slice(end);
  const lead = before && !/\s$/.test(before) ? " " : "";
  const trail = after && !/^[\s.,;:!?)\]}]/.test(after) ? " " : "";
  const head = before + lead + said + trail;
  return { text: head + after, cursor: before.length + lead.length + said.length };
}

/** Structured error thrown by `createRecorder`. */
export class VoiceError extends Error {
  constructor(readonly code: VoiceErrorCode, message: string) {
    super(message);
    this.name = "VoiceError";
  }
}

/** Default user-facing error copy for each `VoiceErrorCode`. */
export const VOICE_LINES: Record<VoiceErrorCode, string> = {
  permission: "Microphone permission is required.",
  noModel: "The speech model isn't on this phone yet.",
  mic: "The microphone is unavailable. Try again.",
  silent: "Nothing heard.",
  muted: "The phone muted the microphone.",
  memory: "Not enough memory for the speech model. Close other apps and try again.",
  load: "The speech model couldn't load. Delete it in Settings and download it again.",
  failed: "Transcription failed. Try again.",
  file: "Transcription failed. Try again.",
  noContext: "Voice input isn't ready yet. Try again.",
};

/** Maps a native rejection into a typed `VoiceError`, preserving diagnostic details while honoring custom `errorLines`. */
export function toVoiceError(e: unknown, lines?: Partial<Record<VoiceErrorCode, string>>): VoiceError {
  if (e instanceof VoiceError) return e;
  const rawCode = (e as { code?: unknown })?.code;
  const code = typeof rawCode === "string" ? (rawCode as VoiceErrorCode) : undefined;
  const message = String((e as Error)?.message ?? e ?? "").replace(/\s+/g, " ").trim();
  const table = lines ? { ...VOICE_LINES, ...lines } : VOICE_LINES;
  if (!code || !Object.hasOwn(VOICE_LINES, code)) {
    return new VoiceError("failed", `Transcription failed (${code ?? "no code"}: ${message.slice(-160) || "no message"}). Try again.`);
  }
  if (code !== "failed" && code !== "file") return new VoiceError(code, table[code]);
  if (lines && Object.hasOwn(lines, code) && lines[code]) return new VoiceError(code, lines[code]!);
  const why = /Transcription failed \((.+)\)/.exec(message)?.[1] ?? (message.slice(-160) || undefined);
  return new VoiceError(code, why ? `Transcription failed (${why}). Try again.` : table[code]);
}

/** High-level dictation controller for a UI composer or voice button. */
export type Recording = {
  start(): Promise<void>;
  /** Stops recording and returns the final transcript, or null when cancelled meanwhile; throws `VoiceError`. */
  stop(): Promise<string | null>;
  cancel(): void;
  /** Subscribes to ~20 Hz level (`0..1`) and elapsed `ms` updates; returns unsubscribe function (no-op if native absent). */
  onLevel(fn: (level: number, ms: number) => void): () => void;
};

export type RecordingOptions = {
  /** Called with raw timing & processor metadata whenever a non-empty transcription finishes (never logged). */
  onHeard?: (heard: Heard) => void;
  /** Custom user-facing error line overrides per `VoiceErrorCode`. */
  errorLines?: Partial<Record<VoiceErrorCode, string>>;
  /** Custom transcript post-processor (defaults to applying `fixSpelling` for Cohere Nano & Cohere 2B). */
  postProcess?: (said: string, hints: string, heard: Heard) => string;
  /** Custom microphone permission check/requester (defaults to Android `RECORD_AUDIO` prompt). */
  requestMicrophone?: () => Promise<boolean>;
};

/** Prompts for `RECORD_AUDIO` on Android (returns true immediately if already granted, false if unavailable). */
export async function requestMicrophonePermission(): Promise<boolean> {
  const pa = loadReactNative()?.PermissionsAndroid;
  const perm = pa?.PERMISSIONS?.RECORD_AUDIO;
  const granted = pa?.RESULTS?.GRANTED;
  if (!pa || !perm || !granted) return false;
  if (await pa.check(perm)) return true;
  return (await pa.request(perm)) === granted;
}

/** Opens the host app's page in Android settings (useful after microphone permission denial). */
export async function openAppSettings(): Promise<void> {
  await loadReactNative()?.Linking?.openSettings();
}

/** Default spelling post-processing: applies `fixSpelling` for Cohere Nano & Cohere 2B (which benefit from hint-guided
 * spelling repair), leaving Whisper output as decoded. */
export function defaultPostProcess(said: string, hints: string, heard: Heard): string {
  return heard.model === "nano" || heard.model === "cohere2b" ? fixSpelling(said, hints) : said;
}

/**
 * Creates an on-phone dictation controller for `model()` and `hints()`.
 *
 * `model()` is read when `start()` is called so settings changes take effect on the next dictation.
 * `hints()` is read at `start()` (for background streaming pieces) and again at `stop()` (for the final piece and
 * spelling fixes, in case conversation context changed while speaking).
 */
export function createRecorder(
  model: () => ModelId,
  hints: () => string = () => "",
  options: RecordingOptions = {},
): Recording {
  const lines = options.errorLines ? { ...VOICE_LINES, ...options.errorLines } : VOICE_LINES;
  const askMic = options.requestMicrophone ?? requestMicrophonePermission;
  const postProcess = options.postProcess ?? defaultPostProcess;
  let op = 0;
  let startingOp: number | null = null;
  let nativeOwner: number | null = null;
  const cancelNative = () => {
    try { getNative()?.cancel(); } catch { /* nothing recording */ }
  };
  return {
    async start() {
      const chosen = model();
      // Check model readiness before prompting for microphone permission.
      if (modelState(chosen)?.status !== "ready") throw new VoiceError("noModel", lines.noModel);
      const mine = ++op;
      startingOp = mine;
      let granted: boolean;
      try {
        granted = await askMic();
      } catch (e) {
        if (startingOp === mine) startingOp = null;
        if (op !== mine) return;
        throw e;
      }
      if (op !== mine) return;
      if (!granted) {
        if (startingOp === mine) startingOp = null;
        throw new VoiceError("permission", lines.permission);
      }
      nativeOwner = mine;
      try {
        await requireNative().start(chosen, hints() || null);
      } catch (e) {
        if (startingOp === mine) startingOp = null;
        if (nativeOwner === mine) nativeOwner = null;
        if (op !== mine) return;
        throw toVoiceError(e, options.errorLines);
      }
      if (startingOp === mine) startingOp = null;
      if (op !== mine) {
        // Only cancel if no newer start/stop currently owns the native recorder.
        if (nativeOwner === null || nativeOwner === mine) {
          nativeOwner = null;
          cancelNative();
        }
        return;
      }
    },
    async stop() {
      if (startingOp !== null) {
        op++;
        startingOp = null;
        nativeOwner = null;
        cancelNative();
        return null;
      }
      const stopOp = ++op;
      nativeOwner = stopOp;
      const expected = hints();
      let heard: Heard | null;
      try {
        heard = await requireNative().stop(expected || null);
      } catch (e) {
        throw toVoiceError(e, options.errorLines);
      } finally {
        if (nativeOwner === stopOp) nativeOwner = null;
      }
      if (heard == null) return null;
      const said = heard.text.trim();
      if (!said) throw new VoiceError("silent", lines.silent);
      // Run consumer callbacks outside the native catch so app bugs are never disguised as transcription failures.
      options.onHeard?.(heard);
      return postProcess(said, expected, heard);
    },
    cancel() {
      op++;
      startingOp = null;
      nativeOwner = null;
      cancelNative();
    },
    onLevel(fn) {
      const mod = getNative();
      if (!mod) return () => {};
      const sub = mod.addListener("onLevel", (e) => fn(e.level, e.ms));
      return () => sub.remove();
    },
  };
}
