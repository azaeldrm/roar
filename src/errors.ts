import type { VoiceErrorCode } from "./native";

/** Structured error thrown by `createRecorder`, `registerModel`, `setModelMirror`, and options-form `downloadModel`. */
export class VoiceError extends Error {
  constructor(readonly code: VoiceErrorCode, message: string) {
    super(message);
    this.name = "VoiceError";
  }
}

/** Default user-facing error copy for each `VoiceErrorCode`. */
export const VOICE_LINES: Record<VoiceErrorCode, string> = {
  // Shared engine contract core ErrorKind codes
  invalidUse: "Voice input received an invalid request. Try again.",
  outOfMemory: "Not enough memory for the speech model. Close other apps and try again.",
  modelInvalid: "The speech model couldn't load. Delete it in Settings and download it again.",
  hardwareFailed: "Speech hardware is unavailable. Try again.",
  npuBusy: "The NPU is busy with another task. Try again.",
  engineBusy: "The speech engine is already busy. Try again.",
  cancelled: "Transcription cancelled.",
  timeout: "The speech hardware stopped responding. Try again.",
  input: "Nothing heard.",
  inputTooLong: "That recording is too long for the speech model.",
  permission: "Microphone permission is required.",
  internal: "Transcription failed. Try again.",
  // Model store & bridge codes
  badModel: "The speech model file or configuration is invalid.",
  duplicateModel: "A speech model with that ID is already registered.",
  badUrl: "The model download URL must be a valid HTTPS address.",
  noModel: "The speech model isn't on this phone yet.",
  failed: "Transcription failed. Try again.",
  noContext: "Voice input isn't ready yet. Try again.",
};

/** Maps a native rejection into a typed `VoiceError`, preserving diagnostic details while honoring custom `errorLines`. */
export function toVoiceError(e: unknown, lines?: Partial<Record<VoiceErrorCode, string>>): VoiceError {
  if (e instanceof VoiceError) return e;
  const rawCode = (e as { code?: unknown })?.code;
  const code = typeof rawCode === "string" ? (rawCode as VoiceErrorCode) : undefined;
  const rawMessage = (e as { message?: unknown })?.message;
  const ownMessage = typeof rawMessage === "string" ? rawMessage.replace(/\s+/g, " ").trim() : "";
  const message = ownMessage || String(e ?? "").replace(/\s+/g, " ").trim();
  const table = lines ? { ...VOICE_LINES, ...lines } : VOICE_LINES;
  if (!code || !Object.hasOwn(VOICE_LINES, code)) {
    return new VoiceError("internal", `Transcription failed (${code ?? "no code"}: ${message.slice(-160) || "no message"}). Try again.`);
  }
  if (code === "badModel" || code === "duplicateModel" || code === "badUrl") {
    if (lines && Object.hasOwn(lines, code) && lines[code]) return new VoiceError(code, lines[code]!);
    return new VoiceError(code, ownMessage || table[code]);
  }
  if (code !== "internal" && code !== "failed") return new VoiceError(code, table[code]);
  if (lines && Object.hasOwn(lines, code) && lines[code]) return new VoiceError(code, lines[code]!);
  const why = /Transcription failed \((.+)\)/.exec(message)?.[1] ?? (message.slice(-160) || undefined);
  return new VoiceError(code, why ? `Transcription failed (${why}). Try again.` : table[code]);
}
