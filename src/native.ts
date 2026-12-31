import type { EventSubscription } from "expo-modules-core";
import type { CatalogModelId } from "./catalog";
import { clearRegisteredModels } from "./registry";

/**
 * The built-in speech models Roar offers: Whisper large-v3-turbo, Whisper small, Cohere Transcribe 2.0-nano,
 * Cohere Transcribe 2.0 (2B), Parakeet Ultra, and Parakeet 110M (`Catalog.kt`).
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

/** Hardware execution route for the shared engine contract (Draft 7). */
export type Route = "AUTO" | "NPU" | "GPU" | "CPU";

/** Hardware state transition event type emitted via `onHardwareEvent`. */
export type HardwareEventType =
  | "yielded"
  | "resumed"
  | "waiting"
  | "fellBack"
  | "returned"
  | "npuDropped";

/** Reason for a hardware transition or fallback. */
export type HardwareReason =
  | "npuBusy"
  | "npuFailed"
  | "notSupported"
  | "appRequest";

/** Ordered hardware transition event emitted by `onHardwareEvent`. Never contains speech or audio. */
export type HardwareEvent = {
  type: HardwareEventType;
  route: Route;
  reason: HardwareReason | null;
  waitedMs: number;
  job: number;
};

/** Options passed to `RoarVoice.load(model, options)`. */
export type LoadOptions = {
  route?: Route;
  threads?: number;
  lowPriority?: boolean;
  npuWaitMs?: number;
  strict?: boolean | null;
  skipRoutes?: Route[];
};

/** Metadata returned by `RoarVoice.load(model, options)`. */
export type ModelInfo = {
  id: string;
  name: string;
  family: string;
  license: string;
  memoryBytes: number;
  fileName: string;
  size: number;
  sha256: string;
  url: string;
  gpu: boolean;
  hints: boolean;
  strict: boolean;
  npu: boolean;
};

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
 * Result of a completed dictation including all Draft 7 shared fields (`job`, `route`, `fellBack`, `fallbackReason`,
 * `hardwareWaitMs`, `firstOutputMs`, `totalMs`, `stopped`, `text`, `routeDetail`, `language`, `audioMs`, `swapMs`) plus
 * convenience fields (`model`, `ms`, `waitMs`, `processor`).
 */
export type Heard<M extends AnyModelId = ModelId> = {
  job: number;
  route: Route;
  fellBack: boolean;
  fallbackReason: HardwareReason | null;
  hardwareWaitMs: number;
  firstOutputMs: number;
  totalMs: number;
  stopped: boolean;
  text: string;
  routeDetail: string;
  language: string | null;
  audioMs: number;
  swapMs: number;
  model: M;
  ms: number;
  waitMs: number;
  processor: "CPU" | "GPU" | "NPU";
};

/** Draft 7 core `ErrorKind` error codes (camelCase, matching `Contract.kt`). */
export type CoreErrorCode =
  | "invalidUse"
  | "outOfMemory"
  | "modelInvalid"
  | "hardwareFailed"
  | "npuBusy"
  | "engineBusy"
  | "cancelled"
  | "timeout"
  | "input"
  | "inputTooLong"
  | "permission"
  | "internal";

/** Model store and bridge adapter error codes (kept separate from core `ErrorKind`). */
export type ModelStoreErrorCode =
  | "badModel"
  | "duplicateModel"
  | "badUrl"
  | "noModel"
  | "failed"
  | "noContext";

/** Error codes the native engine rejects with (`error.code`). */
export type VoiceErrorCode = CoreErrorCode | ModelStoreErrorCode;

export type LevelEvent = { level: number; ms: number };

/**
 * Live transcript update emitted while recording with `live: true`.
 * `committed + partial`, joined as-is, is the text so far. `committed` only grows; `partial` is a guess that may
 * change, shrink, or become empty, and brings its own leading space (or `". "`) when one belongs between the two.
 */
export type TranscriptEvent = { committed: string; partial: string };

export type TranscribeFileResult = {
  job: number;
  route: Route;
  fellBack: boolean;
  fallbackReason: HardwareReason | null;
  hardwareWaitMs: number;
  firstOutputMs: number;
  totalMs: number;
  stopped: boolean;
  text: string | null;
  routeDetail: string;
  language: string | null;
  audioMs: number;
  swapMs: number;
  ms: number;
  loadMs: number;
};

type Native = {
  /** Reports whether `route` (`"AUTO"`, `"NPU"`, `"GPU"`, or `"CPU"`) is supported on this device. */
  isSupported(route: Route): boolean;
  /** Loads `model` onto the core `Roar` engine (closing any previously loaded model) and returns its `ModelInfo`. */
  load(model: AnyModelId, options?: LoadOptions | null): Promise<ModelInfo>;
  /** Unloads the active `Roar` instance and frees all native resources. */
  unload(): Promise<void>;
  /** Verifies that `path` points to a valid GGUF speech model file. */
  verifyModel(path: string): void;
  /** Yields NPU and GPU at the next safe point; resolves `true` when free or `false` on timeout (request remains active). */
  yieldHardware(timeoutMs?: number | null): Promise<boolean>;
  /** Resumes hardware use after `yieldHardware`. Non-blocking and safe from any thread. */
  resumeHardware(): void;
  /** Whether the active `Roar` instance is currently yielded. */
  isHardwareYielded(): boolean;
  /** Route the next job will try first, or `null` when no model is loaded. */
  currentRoute(): Route | null;
  /** Registers a custom speech model in memory for the life of this Roar instance and returns its current state. */
  registerModel(model: CustomModel): ModelState<AnyModelId>;
  /** Stops work using a registered custom model, unloads it, and deletes any file Roar downloaded for it (never deletes a caller-owned `path` file). */
  unregisterModel(id: CustomModelId): Promise<void>;
  /** Sets or clears (`null`) a persistent HTTPS mirror URL for a built-in or registered model. */
  setModelMirror(id: AnyModelId, url: string | null): void;
  /** Opens the microphone and records for `model` (`onLevel` ~20 times a second) until stop or cancel.
   * Finished stretches are transcribed in the background with `hints` while the person speaks.
   * When `live` is true, `onTranscript` emits `{ committed, partial }` updates while speaking. */
  start(model: AnyModelId, hints: string | null, live?: boolean | null): Promise<void>;
  /** Stops recording and resolves with what the model heard; rejects with `cancelled` when cancelled meanwhile. */
  stop(hints: string | null): Promise<Heard<AnyModelId> | null>;
  /** Cancels `job` (or the active job/recording when omitted or `0`). */
  cancel(job?: number | null): void;
  modelState(model: AnyModelId): ModelState<AnyModelId>;
  /** Starts or resumes a model's download (Wi-Fi first; `mobileData` to use mobile data too, with optional `url`/`sha256` override); progress as `onDownload`. */
  downloadModel(model: AnyModelId, mobileData?: boolean | null, url?: string | null, sha256?: string | null): void;
  /** Whether model downloads may use mobile data without asking; turning it on resumes downloads waiting for Wi-Fi. */
  setMobileDataDownloads(allow: boolean): void;
  /** Deletes a model's file or partial download from the device (rejects with `badModel` for caller-owned `path` models). */
  deleteModel(model: AnyModelId): Promise<void>;
  /**
   * Test/benchmark hook: transcribes a 16 kHz mono WAV (16-bit PCM or 32-bit float) at `path` through `model`.
   */
  transcribeFile(model: AnyModelId, path: string, hints: string | null): Promise<TranscribeFileResult>;
  addListener(event: "onLevel", fn: (e: LevelEvent) => void): EventSubscription;
  addListener(event: "onTranscript", fn: (e: TranscriptEvent) => void): EventSubscription;
  addListener(event: "onDownload", fn: (e: ModelState<AnyModelId>) => void): EventSubscription;
  addListener(event: "onHardwareEvent", fn: (e: HardwareEvent) => void): EventSubscription;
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
