import { MODEL_SIZES } from "../catalog";
import {
  setNativeModule,
  type Heard,
  type ModelId,
  type ModelState,
  type RoarVoiceNative,
  type TranscribeFileResult,
} from "../native";

/**
 * Test mock for `RoarVoice` (`roar/testing`): no on-phone model is downloaded by default, recording starts, and stop
 * resolves to null. Works in Jest (returns real `jest.fn` spies when Jest is present) and in non-Jest Node test
 * runners without requiring `@types/jest` at compile time.
 *
 * Call `installRoarMock()` in tests to route all `roar` SDK calls through this mock without `moduleNameMapper` hacks,
 * and `emit("onLevel" | "onDownload", payload)` to simulate native events.
 */
type Listener = (e: any) => void;
const listeners: Record<string, Set<Listener>> = {};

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
export const modelOf = (model: ModelId, o: Partial<ModelState> = {}): ModelState => ({
  model,
  status: "absent",
  percent: 0,
  problem: null,
  bytes: 0,
  size: SIZES[model],
  ...o,
});

/** A model installed and ready on the phone. */
export const readyModel = (model: ModelId): ModelState =>
  modelOf(model, { status: "ready", percent: 100, bytes: SIZES[model] });

/** Builds a `modelState` implementation with the given models ready. */
export const withReady = (...on: ModelId[]) => (model: ModelId): ModelState =>
  on.includes(model) ? readyModel(model) : modelOf(model);

/** Constructs a `Heard` payload returned by `RoarVoice.stop()`. */
export const heard = (
  text: string,
  model: ModelId = "whisper",
  o: Partial<Omit<Heard, "text" | "model">> = {},
): Heard => ({
  text,
  model,
  audioMs: 11_000,
  ms: 1_020,
  waitMs: 0,
  fellBack: false,
  processor: "GPU",
  ...o,
});

export const RoarVoice = {
  npuSupported: createSpy((): boolean => false),
  gpuSupported: createSpy((): boolean => true),
  start: createSpy(async (_model: ModelId, _hints: string | null = null): Promise<void> => {}),
  stop: createSpy(async (_hints: string | null): Promise<Heard | null> => null),
  cancel: createSpy(() => {}),
  modelState: createSpy(withReady()),
  downloadModel: createSpy((_model: ModelId, _mobileData?: boolean) => {}),
  setMobileDataDownloads: createSpy((_allow: boolean) => {}),
  deleteModel: createSpy(async (_model: ModelId) => {}),
  transcribeFile: createSpy(async (_model: ModelId, _path: string, _hints: string | null): Promise<TranscribeFileResult> => ({
    text: null,
    ms: 0,
    loadMs: 0,
    audioMs: 0,
  })),
  addListener: createSpy((event: string, fn: Listener) => {
    (listeners[event] ??= new Set()).add(fn);
    return { remove: () => { listeners[event]?.delete(fn); } };
  }),
} satisfies RoarVoiceNative;

/** Emits a native event (`onLevel` or `onDownload`) to all registered listeners. */
export const emit = (event: string, e: unknown): void => {
  listeners[event]?.forEach((fn) => fn(e));
};

/** Clears all registered mock event listeners (useful in `afterEach`). */
export const clearListeners = (): void => {
  Object.values(listeners).forEach((set) => set.clear());
};

/** Installs `RoarVoice` mock into `roar/native` so all SDK calls use it cleanly without `moduleNameMapper` hacks. */
export const installRoarMock = (): typeof RoarVoice => {
  setNativeModule(RoarVoice);
  return RoarVoice;
};

/** Removes the mock override and clears listeners. */
export const uninstallRoarMock = (): void => {
  clearListeners();
  setNativeModule(undefined);
};
