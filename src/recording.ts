import { VOICE_LINES, VoiceError, toVoiceError } from "./errors";
import { getNative, requireNative, type AnyModelId, type Heard, type ModelId, type TranscriptEvent, type VoiceErrorCode } from "./native";
import { modelState } from "./models";
import { getRegisteredModel } from "./registry";
import { fixSpelling, unfinishedName } from "./spelling";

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
  /**
   * Subscribes to live transcript updates when `live: true`.
   * `committed + partial`, joined as-is, is the text so far. `committed` only grows during a dictation; `partial` is
   * a guess that may change, shrink, or become empty, and brings its own leading space (or `". "`).
   */
  onTranscript(fn: (t: TranscriptEvent) => void): () => void;
};

export type RecordingOptions<M extends AnyModelId = ModelId> = {
  /** Called with raw timing & processor metadata whenever a non-empty transcription finishes (never logged). */
  onHeard?: (heard: Heard<M>) => void;
  /** Custom user-facing error line overrides per `VoiceErrorCode`. */
  errorLines?: Partial<Record<VoiceErrorCode, string>>;
  /**
   * Custom transcript post-processor (defaults to applying `fixSpelling` for Cohere and Parakeet models).
   * When set with `live: true`, live `onTranscript` text stays as the model wrote it and `stop()` returns
   * `postProcess(wholeText, hints, heard)`.
   */
  postProcess?: (said: string, hints: string, heard: Heard<M>) => string;
  /** Custom microphone permission check/requester (defaults to Android `RECORD_AUDIO` prompt). */
  requestMicrophone?: () => Promise<boolean>;
  /** Emit live `{ committed, partial }` updates while speaking (false by default). */
  live?: boolean;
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

function repairsSpelling(model: AnyModelId): boolean {
  const family = getRegisteredModel(model)?.family;
  return (
    model === "nano" ||
    model === "cohere2b" ||
    model === "parakeetUltra" ||
    model === "parakeet110m" ||
    family === "cohere" ||
    family === "parakeet"
  );
}

/** Default spelling post-processing: applies `fixSpelling` for Cohere and Parakeet models (built-in, and registered
 * custom `cohere` and `parakeet` models), which benefit from hint-guided spelling repair. Whisper output stays as decoded. */
export function defaultPostProcess(said: string, hints: string, heard: Heard<AnyModelId>): string {
  return repairsSpelling(heard.model) ? fixSpelling(said, hints) : said;
}

function isUnsupportedLiveArgError(e: unknown): boolean {
  const code = (e as { code?: unknown })?.code;
  if (typeof code === "string" && Object.hasOwn(VOICE_LINES, code)) return false;
  const msg = typeof (e as { message?: unknown })?.message === "string"
    ? (e as { message: string }).message
    : String(e ?? "");
  return /InvalidArgsNumber|received\s+\d+\s+arguments?\b|\bexpected\s+2\s+arguments?\b|\btoo many arguments?\b/i.test(msg);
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
  const hasCustomPostProcess = options.postProcess !== undefined;
  const postProcess = options.postProcess ?? defaultPostProcess;
  const live = options.live === true;
  const transcriptListeners = new Set<(t: TranscriptEvent) => void>();
  let op = 0;
  let startingOp: number | null = null;
  let nativeOwner: number | null = null;
  let liveOp: number | null = null;
  let liveModel: M | null = null;
  let liveHints = "";
  let liveRawCommitted = "";
  let liveCommitted = "";
  let livePartial = "";
  let liveSub: { remove(): void } | null = null;
  const cancelNative = () => {
    try { getNative()?.cancel(); } catch { /* nothing recording */ }
  };
  const unsubscribeLive = () => {
    const sub = liveSub;
    liveSub = null;
    sub?.remove();
  };
  const resetLive = () => {
    unsubscribeLive();
    liveOp = null;
    liveModel = null;
    liveHints = "";
    liveRawCommitted = "";
    liveCommitted = "";
    livePartial = "";
  };
  const spells = (m: M): boolean => !hasCustomPostProcess && repairsSpelling(m);
  /** Fixes the spelling of `raw`, which starts with what was already shown as committed: that part never changes. */
  const spellOn = (raw: string, m: M, h: string): string => {
    if (!spells(m)) return raw;
    const whole = fixSpelling(raw, h);
    if (whole.startsWith(liveCommitted)) return whole;
    const rest = raw.slice(liveRawCommitted.length);
    // Nothing to fix in the whole (another language, say): a word or two on their own would only look like a name.
    return liveCommitted + (whole === raw ? rest : fixSpelling(rest, h));
  };
  const emitTranscript = (committed: string, partial: string) => {
    if (transcriptListeners.size === 0) return;
    const payload: TranscriptEvent = { committed, partial };
    for (const fn of [...transcriptListeners]) fn(payload);
  };
  const applyLiveUpdate = (rawCommitted: string, rawPartial: string) => {
    if (liveModel === null) return;
    // Words come in ones and twos, so the end of a committed piece may be half a name: it stays in the guess until it is whole.
    const raw = spells(liveModel) ? rawCommitted.slice(0, unfinishedName(rawCommitted, liveHints)) : rawCommitted;
    let changed = false;
    if (raw.length > liveRawCommitted.length && raw.startsWith(liveRawCommitted)) {
      liveCommitted = spellOn(raw, liveModel, liveHints);
      liveRawCommitted = raw;
      changed = true;
    }
    const rawNow = rawCommitted + rawPartial;
    const nextPartial = rawNow.startsWith(liveRawCommitted)
      ? spellOn(rawNow, liveModel, liveHints).slice(liveCommitted.length)
      : rawPartial;
    if (nextPartial !== livePartial) {
      livePartial = nextPartial;
      changed = true;
    }
    if (changed) emitTranscript(liveCommitted, livePartial);
  };
  return {
    async start() {
      const chosen = model();
      // Check model readiness before prompting for microphone permission.
      if (modelState(chosen)?.status !== "ready") throw new VoiceError("noModel", lines.noModel);
      const mine = ++op;
      startingOp = mine;
      if (live || liveOp !== null || liveSub !== null) resetLive();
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
      const startHints = hints();
      nativeOwner = mine;
      const mod = requireNative();
      if (live) {
        liveModel = chosen;
        liveHints = startHints;
        // Older native builds (OTA update) may not declare `onTranscript`; degrade without crashing.
        try {
          liveSub = mod.addListener("onTranscript", (e) => {
            if (liveOp !== mine) return;
            if (!e || typeof e.committed !== "string" || typeof e.partial !== "string") return;
            applyLiveUpdate(e.committed, e.partial);
          });
        } catch {
          liveSub = null;
        }
      }
      try {
        if (live) {
          try {
            await mod.start(chosen, startHints || null, true);
          } catch (e) {
            if (op === mine && isUnsupportedLiveArgError(e)) {
              // Older native build whose `start` accepts only (model, hints): degrade to normal dictation.
              unsubscribeLive();
              await mod.start(chosen, startHints || null);
            } else {
              throw e;
            }
          }
        } else {
          await mod.start(chosen, startHints || null);
        }
      } catch (e) {
        if (startingOp === mine) startingOp = null;
        if (nativeOwner === mine) nativeOwner = null;
        if (op !== mine) return;
        if (live) resetLive();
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
      if (live) liveOp = mine;
    },
    async stop() {
      if (startingOp !== null) {
        op++;
        startingOp = null;
        nativeOwner = null;
        resetLive();
        cancelNative();
        return null;
      }
      const stopOp = ++op;
      nativeOwner = stopOp;
      const expected = hints();
      const myLiveOp = liveOp;
      const hadLive = myLiveOp !== null && liveModel !== null;
      if (hadLive) liveHints = expected;
      let heard: Heard<M> | null;
      try {
        heard = (await requireNative().stop(expected || null)) as Heard<M> | null;
      } catch (e) {
        if (hadLive && liveOp === myLiveOp) resetLive();
        if ((e as { code?: unknown })?.code === "cancelled") return null;
        throw toVoiceError(e, options.errorLines);
      } finally {
        if (nativeOwner === stopOp) nativeOwner = null;
      }
      const isLiveCurrent = hadLive && op === stopOp && liveOp === myLiveOp;
      const prevCommitted = liveCommitted;
      const prevPartial = livePartial;
      const spelled = heard && hadLive && heard.text.startsWith(liveRawCommitted)
        ? spellOn(heard.text, heard.model, expected).trim()
        : null;
      if (hadLive && liveOp === myLiveOp) resetLive();
      if (heard == null) return null;
      const said = heard.text.trim();
      if (!said) throw new VoiceError("input", lines.input);
      // Run consumer callbacks outside the native catch so app bugs are never disguised as transcription failures.
      options.onHeard?.(heard);
      if (!hadLive) return postProcess(said, expected, heard);
      const finalText = hasCustomPostProcess || spelled === null ? postProcess(said, expected, heard) : spelled;
      if (isLiveCurrent && (finalText !== prevCommitted || prevPartial !== "")) {
        emitTranscript(finalText, "");
      }
      return finalText;
    },
    cancel() {
      op++;
      startingOp = null;
      nativeOwner = null;
      resetLive();
      cancelNative();
    },
    onLevel(fn) {
      const mod = getNative();
      if (!mod) return () => {};
      const sub = mod.addListener("onLevel", (e) => fn(e.level, e.ms));
      return () => sub.remove();
    },
    onTranscript(fn) {
      transcriptListeners.add(fn);
      return () => { transcriptListeners.delete(fn); };
    },
  };
}
