import type { EventSubscription } from "expo-modules-core";
import type { CatalogModelId } from "./catalog";

/**
 * The speech models Roar offers: Whisper large-v3-turbo (Hexagon NPU encoder + OpenCL GPU decoder, or GPU/CPU),
 * Whisper small (CPU), Cohere Transcribe 2.0-nano (Hexagon NPU encoder + CPU decoder, or CPU), and Cohere Transcribe
 * 2.0 (2B, Hexagon NPU encoder + CPU decoder, or CPU), all through transcribe.cpp (`Catalog.kt`).
 */
export type ModelId = "whisper" | "whisperSmall" | "nano" | "cohere2b";

// Compile-time proof that ModelId matches core/models.json (via src/catalog.ts) in both directions.
type AssertTrue<T extends true> = T;
type _ModelIdMatchesCatalog = AssertTrue<
  [ModelId] extends [CatalogModelId] ? ([CatalogModelId] extends [ModelId] ? true : false) : false
>;

/** A speech model's download state on this phone. */
export type ModelState = {
  model: ModelId;
  /**
   * - `absent`: not downloaded
   * - `paused`: partial download on disk
   * - `waiting`: waiting for Wi-Fi
   * - `downloading`: transfer in progress (`percent`)
   * - `ready`: verified and ready to transcribe
   * - `failed`: see `problem`
   */
  status: "absent" | "paused" | "waiting" | "downloading" | "ready" | "failed";
  percent: number;
  problem: "connection" | "server" | "space" | null;
  /** Bytes on the phone: the installed file or partial download so far. */
  bytes: number;
  /** The whole model file's size in bytes. */
  size: number;
};

/**
 * Result of a completed dictation: the transcript text, its model, speech duration, transcription latency after stop
 * (`waitMs`: initial model load wait), `fellBack` (true when the NPU was expected to run and fell back to GPU or CPU),
 * and where it ran (`processor`).
 */
export type Heard = {
  text: string;
  model: ModelId;
  audioMs: number;
  ms: number;
  waitMs: number;
  fellBack: boolean;
  processor: "CPU" | "GPU" | "NPU";
};

/** Error codes the native engine rejects with (`error.code`). */
export type VoiceErrorCode =
  | "permission"
  | "noModel"
  | "mic"
  | "silent"
  | "muted"
  | "memory"
  | "load"
  | "failed"
  | "file"
  | "noContext";

export type LevelEvent = { level: number; ms: number };

export type TranscribeFileResult = {
  text: string | null;
  ms: number;
  loadMs: number;
  audioMs: number;
};

type Native = {
  /** Whether this phone has a supported Hexagon v75 NPU (Snapdragon 8 Gen 3 / SM8650, arm64) and the packaged DSP library. */
  npuSupported(): boolean;
  /** Whether Whisper can run on this phone's GPU (ggml's Adreno or Intel kernels); false on a Mali phone, which runs
   * dictation on the CPU directly. */
  gpuSupported(): boolean;
  /** Opens the microphone and records for `model` (`onLevel` ~20 times a second) until stop or cancel (1 minute cap).
   * Finished stretches are transcribed in the background with `hints` while the person speaks. */
  start(model: ModelId, hints: string | null): Promise<void>;
  /** Stops recording and resolves with what the model heard, `hints` in Whisper's prompt or Cohere's vocabulary boost;
   * null when cancelled meanwhile. */
  stop(hints: string | null): Promise<Heard | null>;
  /** Drops the recording, or stops the transcription under way. */
  cancel(): void;
  modelState(model: ModelId): ModelState;
  /** Starts or resumes a model's download (Wi-Fi first; `mobileData` to use mobile data too); progress as `onDownload`. */
  downloadModel(model: ModelId, mobileData?: boolean): void;
  /** Whether model downloads may use mobile data without asking; turning it on resumes downloads waiting for Wi-Fi. */
  setMobileDataDownloads(allow: boolean): void;
  /** Deletes a model's file or partial download from the device. */
  deleteModel(model: ModelId): Promise<void>;
  /**
   * Test/benchmark hook: transcribes a 16 kHz mono WAV (16-bit PCM or 32-bit float) at `path` through `model` in
   * the same engine. `ms` is the transcription alone, `loadMs` the model's last load.
   */
  transcribeFile(model: ModelId, path: string, hints: string | null): Promise<TranscribeFileResult>;
  addListener(event: "onLevel", fn: (e: LevelEvent) => void): EventSubscription;
  addListener(event: "onDownload", fn: (e: ModelState) => void): EventSubscription;
};

export type RoarVoiceNative = Native;

// Single native-module lookup primitive: lazy and optional so importing `roar` or `roar/native` never throws on iOS,
// Web, Expo Go, unlinked builds, or Node/Jest environments.
let overrideNative: RoarVoiceNative | null | undefined;
let resolvedNative: RoarVoiceNative | null | undefined;

/** Overrides the native module implementation (used by `roar/testing` and consumer unit tests). Pass `undefined` to reset. */
export function setNativeModule(mod: RoarVoiceNative | null | undefined): void {
  overrideNative = mod;
}

/** Returns the linked `RoarVoice` native module, or `null` when unavailable (non-Android, Expo Go, or unlinked build). */
export function getNative(): RoarVoiceNative | null {
  if (overrideNative !== undefined) return overrideNative;
  if (resolvedNative !== undefined) return resolvedNative;
  try {
    const core = require("expo-modules-core") as {
      requireOptionalNativeModule?: <T>(name: string) => T | null;
      requireNativeModule?: <T>(name: string) => T;
    };
    const mod = core.requireOptionalNativeModule
      ? core.requireOptionalNativeModule<RoarVoiceNative>("RoarVoice")
      : core.requireNativeModule?.<RoarVoiceNative>("RoarVoice") ?? null;
    resolvedNative = mod ?? null;
  } catch {
    resolvedNative = null;
  }
  return resolvedNative;
}

/** Returns the linked `RoarVoice` native module or throws if unavailable. */
export function requireNative(): RoarVoiceNative {
  const mod = getNative();
  if (!mod) throw new Error("RoarVoice native module is not available on this platform or build");
  return mod;
}

/**
 * Lazy proxy to the `RoarVoice` Expo native module. Safe to import on any platform; resolves the native module only
 * when a method is actually called.
 */
export const RoarVoice: RoarVoiceNative = new Proxy({} as RoarVoiceNative, {
  get(_target, prop: string | symbol) {
    const mod = requireNative();
    const val = (mod as unknown as Record<string | symbol, unknown>)[prop];
    return typeof val === "function" ? (val as (...args: unknown[]) => unknown).bind(mod) : val;
  },
});
