import { MODEL_SIZES } from "../catalog";
import {
  setNativeModule,
  type AnyModelId,
  type CustomModel,
  type CustomModelId,
  type Heard,
  type LoadOptions,
  type ModelFamily,
  type ModelGpuBackend,
  type ModelId,
  type ModelInfo,
  type ModelState,
  type RoarVoiceNative,
  type Route,
  type TranscribeFileResult,
  type VoiceErrorCode,
} from "../native";

/**
 * Test mock for `RoarVoice` (`roar/testing`): no on-phone model is downloaded by default, recording starts, and stop
 * resolves to null. Works in Jest (returns real `jest.fn` spies when Jest is present) and in non-Jest Node test
 * runners without requiring `@types/jest` at compile time.
 *
 * Call `installRoarMock()` in tests to route all `roar` SDK calls through this mock without `moduleNameMapper` hacks,
 * and `emit("onLevel" | "onDownload" | "onTranscript" | "onHardwareEvent", payload)` to simulate native events.
 */
type Listener = (e: any) => void;
const listeners: Record<string, Set<Listener>> = {};
let mockLiveModel: AnyModelId | null = null;
let mockLiveCommitted = "";
let mockLivePartial = "";
let mockLoadedModel: ModelInfo | null = null;
let mockRoute: Route | null = null;
let mockYielded = false;
let mockJobCounter = 0;

const resetMockLive = (): void => {
  mockLiveModel = null;
  mockLiveCommitted = "";
  mockLivePartial = "";
};

const CUSTOM_ID_RE = /^[A-Za-z][A-Za-z0-9._-]{0,63}$/;
const SHA256_RE = /^[0-9a-fA-F]{64}$/;

type MockRegistered = {
  id: string;
  family: ModelFamily;
  name: string;
  hints: boolean;
  strict: boolean;
  npu: boolean;
  gpu: ModelGpuBackend;
  path?: string;
  url?: string;
  sha256?: string;
  size?: number;
};

const mockRegistered = new Map<string, MockRegistered>();
const mockCustomStates = new Map<string, ModelState<AnyModelId>>();
const mockMirrors = new Map<string, string>();

function codedError(code: VoiceErrorCode, message: string): Error & { code: VoiceErrorCode } {
  return Object.assign(new Error(message), { code });
}

function isCatalogId(id: string): id is ModelId {
  return Object.hasOwn(MODEL_SIZES, id);
}

function isSafeHttpsUrl(raw: unknown): raw is string {
  if (typeof raw !== "string" || !raw) return false;
  try {
    const u = new URL(raw);
    return u.protocol === "https:" && u.port === "" && u.username === "" && u.password === "" && u.hostname.length > 0;
  } catch {
    return false;
  }
}

function normalizeSpec(raw: unknown): MockRegistered {
  if (!raw || typeof raw !== "object") throw codedError("badModel", "Model spec must be an object");
  const m = raw as Record<string, unknown>;
  const id = m.id;
  if (typeof id !== "string" || !CUSTOM_ID_RE.test(id)) {
    throw codedError("badModel", "Invalid custom model id");
  }
  if (isCatalogId(id)) {
    throw codedError("duplicateModel", `Model "${id}" is a built-in catalog model`);
  }
  const family = m.family;
  if (family !== "whisper" && family !== "cohere" && family !== "parakeet") {
    throw codedError("badModel", "Model family must be \"whisper\", \"cohere\", or \"parakeet\"");
  }
  const gpu = m.gpu ?? "vulkan";
  if (gpu !== "vulkan" && gpu !== "opencl" && gpu !== "none") {
    throw codedError("badModel", "Model gpu must be \"vulkan\", \"opencl\", or \"none\"");
  }
  const hasPath = m.path !== undefined;
  const hasUrl = m.url !== undefined;
  if (hasPath === hasUrl) {
    throw codedError("badModel", "Specify exactly one of path or url");
  }
  if (hasPath) {
    if (typeof m.path !== "string" || !m.path.trim()) {
      throw codedError("badModel", "Model path must be a non-empty string");
    }
    if (m.sha256 !== undefined && (typeof m.sha256 !== "string" || !SHA256_RE.test(m.sha256))) {
      throw codedError("badModel", "Invalid sha256");
    }
  } else {
    if (!isSafeHttpsUrl(m.url)) {
      throw codedError("badUrl", "Model URL must be https on the default port without credentials");
    }
    if (typeof m.sha256 !== "string" || !SHA256_RE.test(m.sha256)) {
      throw codedError("badModel", "Valid 64-character hex sha256 is required for url models");
    }
    if (m.size !== undefined && (typeof m.size !== "number" || !Number.isInteger(m.size) || m.size <= 0)) {
      throw codedError("badModel", "Model size must be a positive integer");
    }
  }
  return {
    id,
    family,
    name: typeof m.name === "string" && m.name.trim().length > 0 ? m.name : id,
    hints: typeof m.hints === "boolean" ? m.hints : true,
    strict: typeof m.strict === "boolean" ? m.strict : family === "cohere",
    npu: typeof m.npu === "boolean" ? m.npu : true,
    gpu,
    ...(hasPath ? { path: m.path as string } : { url: m.url as string }),
    ...(typeof m.sha256 === "string" ? { sha256: m.sha256.toLowerCase() } : {}),
    ...(typeof m.size === "number" ? { size: m.size } : {}),
  };
}

function sameSpec(a: MockRegistered, b: MockRegistered): boolean {
  return (
    a.id === b.id &&
    a.family === b.family &&
    a.name === b.name &&
    a.hints === b.hints &&
    a.strict === b.strict &&
    a.npu === b.npu &&
    a.gpu === b.gpu &&
    a.path === b.path &&
    a.url === b.url &&
    a.sha256 === b.sha256 &&
    a.size === b.size
  );
}

export type MockFn<F extends (...args: any[]) => any> = F & {
  mock: { calls: Parameters<F>[] };
  mockReturnValue(v: ReturnType<F>): MockFn<F>;
  mockReturnValueOnce(v: ReturnType<F>): MockFn<F>;
  mockResolvedValue(v: Awaited<ReturnType<F>>): MockFn<F>;
  mockResolvedValueOnce(v: Awaited<ReturnType<F>>): MockFn<F>;
  mockRejectedValue(e: unknown): MockFn<F>;
  mockRejectedValueOnce(e: unknown): MockFn<F>;
  mockImplementation(impl: F): MockFn<F>;
  mockImplementationOnce(impl: F): MockFn<F>;
  mockClear(): void;
  mockReset(): void;
};

// Module-local declaration (not emitted into mock.d.ts) so Jest's sandbox-injected `jest.fn` is used automatically
// when running under Jest, while still compiling cleanly in consumers without `@types/jest`.
declare const jest: { fn<T extends (...a: any[]) => any>(impl?: T): MockFn<T> } | undefined;

function createSpy<F extends (...args: any[]) => any>(defaultImpl: F): MockFn<F> {
  if (typeof jest !== "undefined" && typeof jest.fn === "function") return jest.fn(defaultImpl);
  const g = globalThis as { jest?: { fn: <T extends (...a: any[]) => any>(impl?: T) => MockFn<T> } };
  if (g.jest?.fn) return g.jest.fn(defaultImpl);
  let impl: F = defaultImpl;
  const once: F[] = [];
  const calls: Parameters<F>[] = [];
  const fn = ((...args: Parameters<F>) => {
    calls.push(args);
    const next = once.shift() ?? impl;
    return next(...args);
  }) as MockFn<F>;
  fn.mock = { calls };
  fn.mockImplementation = (i: F) => { impl = i; return fn; };
  fn.mockImplementationOnce = (i: F) => { once.push(i); return fn; };
  fn.mockReturnValue = (v: ReturnType<F>) => fn.mockImplementation((() => v) as F);
  fn.mockReturnValueOnce = (v: ReturnType<F>) => fn.mockImplementationOnce((() => v) as F);
  fn.mockResolvedValue = (v: Awaited<ReturnType<F>>) => fn.mockImplementation((() => Promise.resolve(v)) as F);
  fn.mockResolvedValueOnce = (v: Awaited<ReturnType<F>>) => fn.mockImplementationOnce((() => Promise.resolve(v)) as F);
  fn.mockRejectedValue = (e: unknown) => fn.mockImplementation((() => Promise.reject(e)) as F);
  fn.mockRejectedValueOnce = (e: unknown) => fn.mockImplementationOnce((() => Promise.reject(e)) as F);
  fn.mockClear = () => { calls.length = 0; };
  fn.mockReset = () => { calls.length = 0; once.length = 0; impl = defaultImpl; };
  return fn;
}

export const SIZES: Record<ModelId, number> = { ...MODEL_SIZES };

/** A model's state as the native module reports it: absent unless overridden by `o`. */
export const modelOf = <M extends AnyModelId = ModelId>(
  model: M,
  o: Partial<ModelState<M>> = {},
): ModelState<M> => ({
  model,
  status: "absent",
  percent: 0,
  problem: null,
  bytes: 0,
  size: isCatalogId(model) ? SIZES[model] : 0,
  ...o,
});

/** A model installed and ready on the phone. */
export const readyModel = <M extends AnyModelId = ModelId>(
  model: M,
  size?: number,
): ModelState<M> => {
  const resolvedSize = size ?? (isCatalogId(model) ? SIZES[model] : 0);
  return modelOf(model, { status: "ready", percent: 100, bytes: resolvedSize, size: resolvedSize });
};

/** Builds a `modelState` implementation with the given models ready (also honors registered custom models). */
export const withReady = (...on: AnyModelId[]) => <M extends AnyModelId = ModelId>(model: M): ModelState<M> => {
  if (on.includes(model)) return readyModel(model);
  const custom = mockCustomStates.get(model);
  if (custom) return { ...custom } as ModelState<M>;
  return modelOf(model);
};

/** Constructs a `Heard` payload returned by `RoarVoice.stop()`, populated with all shared engine contract fields. */
export const heard = <M extends AnyModelId = ModelId>(
  text: string,
  model: M = "whisper" as M,
  o: Partial<Omit<Heard<M>, "text" | "model">> = {},
): Heard<M> => {
  const processor = o.processor ?? "GPU";
  const route = o.route ?? processor;
  const totalMs = o.totalMs ?? o.ms ?? 1_020;
  return {
    job: ++mockJobCounter,
    route,
    fellBack: false,
    fallbackReason: null,
    hardwareWaitMs: 0,
    firstOutputMs: totalMs,
    totalMs,
    stopped: false,
    text,
    routeDetail: o.routeDetail ?? route,
    language: null,
    audioMs: 11_000,
    swapMs: 0,
    model,
    ms: Math.trunc(totalMs),
    waitMs: 0,
    processor,
    ...o,
  };
};

export const RoarVoice = {
  isSupported: createSpy((route: Route): boolean => route !== "NPU"),
  load: createSpy(async (model: AnyModelId, options?: LoadOptions | null): Promise<ModelInfo> => {
    const route = options?.route ?? "AUTO";
    const skip = options?.skipRoutes;
    if (skip !== undefined) {
      if (!Array.isArray(skip)) {
        throw codedError("invalidUse", "options.skipRoutes must be an array of route names");
      }
      const normalized = new Set<Route>();
      for (const entry of skip) {
        if (entry !== "AUTO" && entry !== "NPU" && entry !== "GPU" && entry !== "CPU") {
          throw codedError("invalidUse", `Unknown route in skipRoutes: ${String(entry)}`);
        }
        if (entry === "AUTO") {
          throw codedError("invalidUse", "skipRoutes must not contain AUTO");
        }
        normalized.add(entry);
      }
      if (route === "AUTO" && normalized.has("NPU") && normalized.has("GPU") && normalized.has("CPU")) {
        throw codedError("invalidUse", "skipRoutes cannot skip all routes under AUTO");
      }
      mockRoute = route === "CPU"
        ? "CPU"
        : route === "NPU"
          ? "NPU"
          : route === "GPU"
            ? "GPU"
            : normalized.has("GPU")
              ? "CPU"
              : "GPU";
    } else {
      mockRoute = route === "CPU" ? "CPU" : route === "NPU" ? "NPU" : "GPU";
    }
    const custom = mockRegistered.get(model);
    const info: ModelInfo = {
      id: model,
      name: custom?.name ?? model,
      family: custom?.family ?? (model.startsWith("parakeet") ? "parakeet" : model.startsWith("whisper") ? "whisper" : "cohere"),
      license: isCatalogId(model) ? "Apache-2.0" : "",
      memoryBytes: isCatalogId(model) ? SIZES[model] : (custom?.size ?? 0),
      fileName: `${model}.gguf`,
      size: isCatalogId(model) ? SIZES[model] : (custom?.size ?? 0),
      sha256: custom?.sha256 ?? "",
      url: custom?.url ?? "",
      gpu: custom?.gpu !== "none",
      hints: custom?.hints ?? true,
      strict: custom?.strict ?? false,
      npu: custom?.npu ?? true,
    };
    mockLoadedModel = info;
    return info;
  }),
  unload: createSpy(async (): Promise<void> => {
    mockLoadedModel = null;
    mockRoute = null;
    mockYielded = false;
  }),
  verifyModel: createSpy((_path: string): void => {}),
  yieldHardware: createSpy(async (_timeoutMs?: number | null): Promise<boolean> => {
    mockYielded = true;
    if (mockRoute) emit("onHardwareEvent", { type: "yielded", route: mockRoute, reason: "appRequest", waitedMs: 0, job: 0 });
    return true;
  }),
  resumeHardware: createSpy((): void => {
    mockYielded = false;
    if (mockRoute) emit("onHardwareEvent", { type: "resumed", route: mockRoute, reason: "appRequest", waitedMs: 0, job: 0 });
  }),
  isHardwareYielded: createSpy((): boolean => mockYielded),
  currentRoute: createSpy((): Route | null => mockRoute),
  registerModel: createSpy((spec: CustomModel): ModelState<AnyModelId> => {
    const norm = normalizeSpec(spec);
    const existing = mockRegistered.get(norm.id);
    if (existing) {
      if (!sameSpec(existing, norm)) {
        throw codedError("duplicateModel", `Model "${norm.id}" is already registered with different settings`);
      }
      return { ...mockCustomStates.get(norm.id)! };
    }
    mockRegistered.set(norm.id, norm);
    const state: ModelState<AnyModelId> = norm.path
      ? modelOf(norm.id, { status: "ready", percent: 100, bytes: 0, size: 0 })
      : modelOf(norm.id, { status: "absent", percent: 0, bytes: 0, size: norm.size ?? 0 });
    mockCustomStates.set(norm.id, state);
    return { ...state };
  }),
  unregisterModel: createSpy(async (id: CustomModelId): Promise<void> => {
    if (isCatalogId(id)) {
      throw codedError("badModel", `Cannot unregister built-in catalog model "${id}"`);
    }
    mockRegistered.delete(id);
    mockCustomStates.delete(id);
    mockMirrors.delete(id);
    if (mockLoadedModel?.id === id) {
      mockLoadedModel = null;
      mockRoute = null;
    }
  }),
  setModelMirror: createSpy((id: AnyModelId, url: string | null): void => {
    if (!isCatalogId(id) && !mockRegistered.has(id)) {
      throw codedError("noModel", `Unknown speech model: ${id}`);
    }
    if (mockRegistered.get(id)?.path) {
      throw codedError("badModel", "Local path model cannot use a download mirror");
    }
    if (url === null) {
      mockMirrors.delete(id);
      return;
    }
    if (!isSafeHttpsUrl(url)) {
      throw codedError("badUrl", "Mirror URL must be https on the default port without credentials");
    }
    mockMirrors.set(id, url);
  }),
  start: createSpy(async (model: AnyModelId, _hints: string | null = null, live?: boolean | null): Promise<void> => {
    resetMockLive();
    if (live === true) mockLiveModel = model;
  }),
  stop: createSpy(async (_hints: string | null): Promise<Heard<AnyModelId> | null> => {
    if (mockLiveModel === null) return null;
    const model = mockLiveModel;
    const text = mockLiveCommitted + mockLivePartial;
    const hadPartial = mockLivePartial !== "";
    resetMockLive();
    if (!text) return null;
    if (hadPartial) emit("onTranscript", { committed: text, partial: "" });
    return heard(text, model);
  }),
  cancel: createSpy((_job?: number | null) => {
    resetMockLive();
  }),
  modelState: createSpy(withReady()),
  downloadModel: createSpy((
    model: AnyModelId,
    _mobileData?: boolean | null,
    url?: string | null,
    sha256?: string | null,
  ): void => {
    if (!isCatalogId(model) && !mockRegistered.has(model)) {
      throw codedError("noModel", `Unknown speech model: ${model}`);
    }
    const custom = mockRegistered.get(model);
    if (custom?.path) {
      throw codedError("badModel", `Local path model cannot be downloaded: "${model}"`);
    }
    if (url != null && !isSafeHttpsUrl(url)) {
      throw codedError("badUrl", "Download URL must be https on the default port without credentials");
    }
    if (sha256 != null) {
      if (!SHA256_RE.test(sha256)) {
        throw codedError("badModel", "Invalid sha256");
      }
      if (custom?.sha256 && sha256.toLowerCase() !== custom.sha256) {
        throw codedError("badModel", "sha256 does not match registered model");
      }
    }
  }),
  setMobileDataDownloads: createSpy((_allow: boolean) => {}),
  deleteModel: createSpy(async (model: AnyModelId): Promise<void> => {
    const custom = mockRegistered.get(model);
    if (custom?.path) {
      throw codedError("badModel", `Cannot delete caller-owned path model "${model}"`);
    }
    if (custom) {
      mockCustomStates.set(model, modelOf(model, { status: "absent", percent: 0, bytes: 0, size: custom.size ?? 0 }));
    }
  }),
  transcribeFile: createSpy(async (_model: AnyModelId, _path: string, _hints: string | null): Promise<TranscribeFileResult> => ({
    job: ++mockJobCounter,
    route: mockRoute ?? "GPU",
    fellBack: false,
    fallbackReason: null,
    hardwareWaitMs: 0,
    firstOutputMs: 0,
    totalMs: 0,
    stopped: false,
    text: null,
    routeDetail: mockRoute ?? "GPU",
    language: null,
    audioMs: 0,
    swapMs: 0,
    ms: 0,
    loadMs: 0,
  })),
  addListener: createSpy((event: string, fn: Listener) => {
    (listeners[event] ??= new Set()).add(fn);
    return { remove: () => { listeners[event]?.delete(fn); } };
  }),
} satisfies RoarVoiceNative;

/** Clears mock-registered custom models, mirrors, and loaded state (called automatically by `installRoarMock` / `uninstallRoarMock`). */
export const resetMockRegistry = (): void => {
  mockRegistered.clear();
  mockCustomStates.clear();
  mockMirrors.clear();
  mockLoadedModel = null;
  mockRoute = null;
  mockYielded = false;
  mockJobCounter = 0;
  resetMockLive();
};

/** Emits a native event (`onLevel`, `onDownload`, `onTranscript`, or `onHardwareEvent`) to all registered listeners. */
export const emit = (event: string, e: unknown): void => {
  if (
    event === "onTranscript" &&
    mockLiveModel !== null &&
    e &&
    typeof (e as { committed?: unknown }).committed === "string" &&
    typeof (e as { partial?: unknown }).partial === "string"
  ) {
    mockLiveCommitted = (e as { committed: string }).committed;
    mockLivePartial = (e as { partial: string }).partial;
  }
  listeners[event]?.forEach((fn) => fn(e));
};

/** Clears all registered mock event listeners (useful in `afterEach`). */
export const clearListeners = (): void => {
  Object.values(listeners).forEach((set) => set.clear());
};

/** Installs `RoarVoice` mock into `roar/native` so all SDK calls use it cleanly without `moduleNameMapper` hacks. */
export const installRoarMock = (): typeof RoarVoice => {
  resetMockRegistry();
  setNativeModule(RoarVoice);
  return RoarVoice;
};

/** Removes the mock override and clears listeners and mock registry state. */
export const uninstallRoarMock = (): void => {
  clearListeners();
  resetMockRegistry();
  setNativeModule(undefined);
};
