import type { EventSubscription } from "expo-modules-core";
import type { CatalogModelId } from "./catalog";
import { clearRegisteredModels } from "./registry";

/**
 * The built-in speech models Roar offers: Whisper large-v3-turbo, Whisper small, Cohere Transcribe 2.0-nano,
 * Cohere Transcribe 2.0 (2B), Parakeet Ultra, and Parakeet 110M, all through transcribe.cpp (`Catalog.kt`).
 *
 * Hardware routing: Hexagon NPU encoder + Vulkan GPU decoder when an NPU is available (Parakeet decodes on the CPU);
 * without an NPU, Vulkan GPU; CPU last.
 */
export type ModelId = "whisper" | "whisperSmall" | "nano" | "cohere2b" | "parakeetUltra" | "parakeet110m";

/** Identifier for a caller-registered custom speech model (`[A-Za-z][A-Za-z0-9._-]{0,63}`). */
export type CustomModelId = string & {};

/** Any speech model identifier: a built-in catalog `ModelId` or a registered `CustomModelId`. */
export type AnyModelId = ModelId | CustomModelId;

/** Model architecture family supported by Roar's engine. */
export type ModelFamily = "whisper" | "cohere" | "parakeet";

/** Preferred non-NPU GPU backend for a custom model. `"opencl"` is deprecated and means `"vulkan"`. */
export type ModelGpuBackend = "vulkan" | "opencl" | "none";

type CustomModelBase<M extends CustomModelId = CustomModelId> = {
  /** Unique identifier (`[A-Za-z][A-Za-z0-9._-]{0,63}`), distinct from built-in catalog IDs. */
  id: M;
  /** Model architecture family (`"whisper"`, `"cohere"`, or `"parakeet"`). */
  family: ModelFamily;
  /** Human-readable display name (defaults to `id`). */
  name?: string;
  /** Whether vocabulary hints are enabled for this model (defaults to `true`). */
  hints?: boolean;
  /** Whether strict VAD/silence gating is used (defaults to `true` for cohere, `false` otherwise). */
  strict?: boolean;
  /** Whether the Hexagon NPU encoder may be used when available (defaults to `true`). */
  npu?: boolean;
  /** Preferred GPU backend when not running on NPU (defaults to `"vulkan"`). */
  gpu?: ModelGpuBackend;
};

/** Custom model backed by a caller-owned local GGUF file on the device. */
export type CustomModelPath<M extends CustomModelId = CustomModelId> = CustomModelBase<M> & {
  /** Absolute path to a readable local GGUF model file (never deleted by Roar). */
  path: string;
  /** Optional expected SHA-256 hex digest to verify the local file. */
  sha256?: string;
  url?: never;
  size?: never;
};

/** Custom model downloaded and managed by Roar from an HTTPS URL. */
export type CustomModelUrl<M extends CustomModelId = CustomModelId> = CustomModelBase<M> & {
  /** HTTPS download URL (default port, no credentials). */
  url: string;
  /** Required expected SHA-256 hex digest of the model file. */
  sha256: string;
  /** Optional expected file size in bytes. */
  size?: number;
  path?: never;
};

/** Configuration passed to `registerModel`: specify either a local `path` or a remote `url` + `sha256`. */
export type CustomModel<M extends CustomModelId = CustomModelId> =
  | CustomModelPath<M>
  | CustomModelUrl<M>;

/** Options for `downloadModel(model, options)`. */
export type DownloadOptions = {
  /** Whether this download may run over mobile data (defaults to `false`). */
  mobileData?: boolean;
  /** Optional one-off HTTPS override URL (default port, no credentials). */
  url?: string;
  /** Optional expected SHA-256 hex digest (for built-in models, must equal the pinned hash). */
  sha256?: string;
};

// Compile-time proof that ModelId matches core/models.json (via src/catalog.ts) in both directions.
type AssertTrue<T extends true> = T;
type _ModelIdMatchesCatalog = AssertTrue<
  [ModelId] extends [CatalogModelId] ? ([CatalogModelId] extends [ModelId] ? true : false) : false
>;

/** A speech model's download state on this phone. */
export type ModelState<M extends AnyModelId = ModelId> = {
  model: M;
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
export type Heard<M extends AnyModelId = ModelId> = {
  text: string;
  model: M;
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
  | "noContext"
  | "badModel"
  | "duplicateModel"
  | "badUrl";

export type LevelEvent = { level: number; ms: number };

/**
 * Live transcript update emitted while recording with `live: true`.
 * `committed + partial`, joined as-is, is the text so far. `committed` only grows; `partial` is a guess that may
 * change, shrink, or become empty, and brings its own leading space (or `". "`) when one belongs between the two.
 */
export type TranscriptEvent = { committed: string; partial: string };

export type TranscribeFileResult = {
  text: string | null;
  ms: number;
  loadMs: number;
  audioMs: number;
};

type Native = {
  /** Whether this phone has a supported Hexagon v75 NPU (Snapdragon 8 Gen 3 / SM8650, arm64) and the packaged DSP library. */
  npuSupported(): boolean;
  /** Whether this phone can run speech on its GPU. Vulkan is the only GPU backend, so this is the same as `vulkanSupported()`. */
  gpuSupported(): boolean;
  /** Whether the Vulkan GPU engine is usable on this phone (used by every model: as the decoder beside the NPU, or alone without an NPU). */
  vulkanSupported(): boolean;
  /** Registers a custom speech model in memory for the life of this Roar instance and returns its current state. */
  registerModel(model: CustomModel): ModelState<AnyModelId>;
  /** Stops work using a registered custom model, unloads it, and deletes any file Roar downloaded for it (never deletes a caller-owned `path` file). */
  unregisterModel(id: CustomModelId): Promise<void>;
  /** Sets or clears (`null`) a persistent HTTPS mirror URL for a built-in or registered model. */
  setModelMirror(id: AnyModelId, url: string | null): void;
  /** Opens the microphone and records for `model` (`onLevel` ~20 times a second) until stop or cancel (1 minute cap).
   * Finished stretches are transcribed in the background with `hints` while the person speaks.
   * When `live` is true, `onTranscript` emits `{ committed, partial }` updates while speaking. */
  start(model: AnyModelId, hints: string | null, live?: boolean | null): Promise<void>;
  /** Stops recording and resolves with what the model heard, `hints` in Whisper's prompt or Cohere's and Parakeet's vocabulary boost;
   * null when cancelled meanwhile. */
  stop(hints: string | null): Promise<Heard<AnyModelId> | null>;
  /** Drops the recording, or stops the transcription under way. */
  cancel(): void;
  modelState(model: AnyModelId): ModelState<AnyModelId>;
  /** Starts or resumes a model's download (Wi-Fi first; `mobileData` to use mobile data too, with optional `url`/`sha256` override); progress as `onDownload`. */
  downloadModel(model: AnyModelId, mobileData?: boolean | null, url?: string | null, sha256?: string | null): void;
  /** Whether model downloads may use mobile data without asking; turning it on resumes downloads waiting for Wi-Fi. */
  setMobileDataDownloads(allow: boolean): void;
  /** Deletes a model's file or partial download from the device (rejects with `badModel` for caller-owned `path` models). */
  deleteModel(model: AnyModelId): Promise<void>;
  /**
   * Test/benchmark hook: transcribes a 16 kHz mono WAV (16-bit PCM or 32-bit float) at `path` through `model` in
   * the same engine. `ms` is the transcription alone, `loadMs` the model's last load.
   */
  transcribeFile(model: AnyModelId, path: string, hints: string | null): Promise<TranscribeFileResult>;
  addListener(event: "onLevel", fn: (e: LevelEvent) => void): EventSubscription;
  addListener(event: "onTranscript", fn: (e: TranscriptEvent) => void): EventSubscription;
  addListener(event: "onDownload", fn: (e: ModelState<AnyModelId>) => void): EventSubscription;
};

export type RoarVoiceNative = Native;

// Single native-module lookup primitive: lazy and optional so importing `roar` or `roar/native` never throws on iOS,
// Web, Expo Go, unlinked builds, or Node/Jest environments.
let overrideNative: RoarVoiceNative | null | undefined;
let resolvedNative: RoarVoiceNative | null | undefined;

/** Overrides the native module implementation (used by `roar/testing` and consumer unit tests). Pass `undefined` to reset. */
export function setNativeModule(mod: RoarVoiceNative | null | undefined): void {
  overrideNative = mod;
  clearRegisteredModels();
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
