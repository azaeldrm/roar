import { VOICE_LINES, VoiceError, toVoiceError } from "./errors";
import { getNative, requireNative, type AnyModelId, type Heard, type ModelId, type VoiceErrorCode } from "./native";
import { modelState } from "./models";
import { getRegisteredModel } from "./registry";
import { fixSpelling } from "./spelling";

export { VOICE_LINES, VoiceError, toVoiceError };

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

/** High-level dictation controller for a UI composer or voice button. */
export type Recording = {
  start(): Promise<void>;
  /** Stops recording and returns the final transcript, or null when cancelled meanwhile; throws `VoiceError`. */
  stop(): Promise<string | null>;
  cancel(): void;
  /** Subscribes to ~20 Hz level (`0..1`) and elapsed `ms` updates; returns unsubscribe function (no-op if native absent). */
  onLevel(fn: (level: number, ms: number) => void): () => void;
};

export type RecordingOptions<M extends AnyModelId = ModelId> = {
  /** Called with raw timing & processor metadata whenever a non-empty transcription finishes (never logged). */
  onHeard?: (heard: Heard<M>) => void;
  /** Custom user-facing error line overrides per `VoiceErrorCode`. */
  errorLines?: Partial<Record<VoiceErrorCode, string>>;
  /** Custom transcript post-processor (defaults to applying `fixSpelling` for Cohere and Parakeet models). */
  postProcess?: (said: string, hints: string, heard: Heard<M>) => string;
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

/** Default spelling post-processing: applies `fixSpelling` for Cohere and Parakeet models (built-in, and registered
 * custom `cohere` and `parakeet` models), which benefit from hint-guided spelling repair. Whisper output stays as decoded. */
export function defaultPostProcess(said: string, hints: string, heard: Heard<AnyModelId>): string {
  const family = getRegisteredModel(heard.model)?.family;
  const repairs =
    heard.model === "nano" ||
    heard.model === "cohere2b" ||
    heard.model === "parakeetUltra" ||
    heard.model === "parakeet110m" ||
    family === "cohere" ||
    family === "parakeet";
  return repairs ? fixSpelling(said, hints) : said;
}

/**
 * Creates an on-phone dictation controller for `model()` and `hints()`.
 *
 * `model()` is read when `start()` is called so settings changes take effect on the next dictation.
 * `hints()` is read at `start()` (for background streaming pieces) and again at `stop()` (for the final piece and
 * spelling fixes, in case conversation context changed while speaking).
 */
export function createRecorder<M extends AnyModelId = ModelId>(
  model: () => M,
  hints: () => string = () => "",
  options: RecordingOptions<M> = {},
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
      let heard: Heard<M> | null;
      try {
        heard = (await requireNative().stop(expected || null)) as Heard<M> | null;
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
