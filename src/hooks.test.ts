// Tests the main barrel (`src/index.ts`) import safety and React hooks (`useModelStates`, `useVoiceEngine`,
// `useRoarDictation`), including effect ordering, StrictMode double-mount and state-updater purity, zero
// download-tick re-renders in `useVoiceEngine`, custom model isolation in `useModelStates`, and every edge case
// of `useRoarDictation`.
const states: unknown[] = [];
const refs: Array<{ current: unknown }> = [];
const memos: Array<{ value: unknown; deps?: unknown[] }> = [];
const callbacks: Array<{ fn: unknown; deps?: unknown[] }> = [];
const effects: Array<{ fn: () => void | (() => void); deps?: unknown[]; prevDeps?: unknown[]; cleanup?: () => void; ran?: boolean }> = [];
let stateIdx = 0;
let refIdx = 0;
let memoIdx = 0;
let callbackIdx = 0;
let effectIdx = 0;
let unmounted = false;
let setStateAfterUnmountCount = 0;
let activeRenderFn: (() => unknown) | null = null;
let latestRendered: unknown = undefined;

function depsChanged(prev?: unknown[], next?: unknown[]): boolean {
  if (!prev || !next) return true;
  if (prev.length !== next.length) return true;
  return next.some((d, i) => !Object.is(d, prev[i]));
}

jest.mock("react", () => ({
  useState<T>(init: T | (() => T)) {
    const idx = stateIdx++;
    if (!(idx in states)) {
      states[idx] = typeof init === "function" ? (init as () => T)() : init;
    }
    const setState = (next: T | ((prev: T) => T)) => {
      if (unmounted) {
        setStateAfterUnmountCount++;
        return;
      }
      if (typeof next === "function") {
        // Simulate React StrictMode invoking state updaters twice to verify purity!
        const first = (next as (prev: T) => T)(states[idx] as T);
        const second = (next as (prev: T) => T)(states[idx] as T);
        expect(second).toEqual(first);
        states[idx] = second;
      } else {
        states[idx] = next;
      }
    };
    return [states[idx], setState];
  },
  useRef<T>(init: T) {
    const idx = refIdx++;
    if (!(idx in refs)) {
      refs[idx] = { current: init };
    }
    return refs[idx] as { current: T };
  },
  useMemo<T>(fn: () => T, deps?: unknown[]) {
    const idx = memoIdx++;
    const prev = memos[idx];
    if (!prev || depsChanged(prev.deps, deps)) memos[idx] = { value: fn(), deps };
    return memos[idx].value as T;
  },
  useCallback<T>(fn: T, deps?: unknown[]) {
    const idx = callbackIdx++;
    const prev = callbacks[idx];
    if (!prev || depsChanged(prev.deps, deps)) callbacks[idx] = { fn, deps };
    return callbacks[idx].fn as T;
  },
  useEffect(fn: () => void | (() => void), deps?: unknown[]) {
    const idx = effectIdx++;
    const prev = effects[idx];
    effects[idx] = {
      fn,
      deps,
      prevDeps: prev?.prevDeps,
      cleanup: prev?.cleanup,
      ran: prev?.ran ?? false,
    };
  },
}));

import { PermissionsAndroid } from "react-native";
import * as roar from "./index";
import {
  RoarVoice,
  SIZES,
  clearListeners,
  emit,
  heard,
  installRoarMock,
  modelOf,
  readyModel,
  uninstallRoarMock,
  withReady,
} from "./testing/mock";

function resetHookHarness() {
  for (const e of effects) e.cleanup?.();
  states.length = 0;
  refs.length = 0;
  memos.length = 0;
  callbacks.length = 0;
  effects.length = 0;
  stateIdx = 0;
  refIdx = 0;
  memoIdx = 0;
  callbackIdx = 0;
  effectIdx = 0;
  unmounted = false;
  setStateAfterUnmountCount = 0;
  activeRenderFn = null;
  latestRendered = undefined;
}

function flushEffects() {
  for (const eff of effects) {
    if (!eff.ran || depsChanged(eff.prevDeps, eff.deps)) {
      eff.cleanup?.();
      eff.cleanup = eff.fn() || undefined;
      eff.prevDeps = eff.deps;
      eff.ran = true;
    }
  }
}

function renderHook<T>(run: () => T): T {
  activeRenderFn = run;
  stateIdx = 0;
  refIdx = 0;
  memoIdx = 0;
  callbackIdx = 0;
  effectIdx = 0;
  const result = run();
  latestRendered = result;
  flushEffects();
  return result;
}

function rerenderCurrent<T>(): T {
  if (!activeRenderFn) throw new Error("No active render function");
  return renderHook(activeRenderFn as () => T);
}

/** Simulates React 18/19 StrictMode initial double-mount: render -> setup -> cleanup -> setup. */
function renderHookStrictMode<T>(run: () => T): T {
  activeRenderFn = run;
  stateIdx = 0;
  refIdx = 0;
  memoIdx = 0;
  callbackIdx = 0;
  effectIdx = 0;
  const result = run();
  latestRendered = result;
  flushEffects();
  // Simulated unmount + remount without destroying state/refs:
  for (const eff of effects) {
    eff.cleanup?.();
    eff.cleanup = undefined;
  }
  for (const eff of effects) {
    eff.cleanup = eff.fn() || undefined;
  }
  return rerenderCurrent<T>();
}

function unmountHook() {
  unmounted = true;
  for (const eff of effects) {
    eff.cleanup?.();
    eff.cleanup = undefined;
  }
}

describe("barrel import safety (`src/index.ts`)", () => {
  afterEach(() => {
    uninstallRoarMock();
    resetHookHarness();
  });

  it("imports cleanly and degrades gracefully when native module is absent", async () => {
    roar.setNativeModule(null);
    expect(roar.getNative()).toBeNull();
    expect(roar.npuSupported()).toBe(false);
    expect(roar.gpuSupported()).toBe(false);
    expect(roar.vulkanSupported()).toBe(false);
    expect(roar.modelState("whisper")).toBeNull();
    expect(roar.sizeLabel(SIZES.whisper)).toBe("886 MB");
    expect(roar.buildHints({ priority: ["roar"] })).toBe("roar");
    expect(roar.fixSpelling("Open agent screen.tsx.", "AgentScreen.tsx")).toBe("Open AgentScreen.tsx.");
    expect(renderHook(() => roar.useModelStates())).toBeNull();
    resetHookHarness();
    expect(renderHook(() => roar.useVoiceEngine({ enabled: true, prefer: "whisper" }))).toBeNull();
    resetHookHarness();
    const dict = renderHook(() => roar.useRoarDictation({ model: "whisper" }));
    expect(dict.status).toBe("idle");
    expect(dict.modelState).toBeNull();
    await dict.start();
    const afterStart = rerenderCurrent<roar.RoarDictation>();
    expect(afterStart.status).toBe("idle");
    expect(afterStart.error).toBeInstanceOf(roar.VoiceError);
    expect(afterStart.error?.code).toBe("noModel");
    expect(() => roar.RoarVoice.isSupported("NPU")).toThrow(/not available/);
  });
});

describe("React hooks (`useModelStates` and `useVoiceEngine`)", () => {
  beforeEach(() => {
    resetHookHarness();
    installRoarMock();
    jest.clearAllMocks();
    clearListeners();
    RoarVoice.modelState.mockImplementation(withReady());
    RoarVoice.isSupported.mockReturnValue(true);
  });

  afterEach(() => {
    resetHookHarness();
    uninstallRoarMock();
  });

  it("subscribes to onDownload BEFORE syncing allowMobileData, keeps state updaters pure, and ignores custom model events", () => {
    const order: string[] = [];
    RoarVoice.addListener.mockImplementationOnce((event: string, _fn: any) => {
      order.push(`addListener:${event}`);
      return { remove: () => order.push(`remove:${event}`) };
    });
    RoarVoice.setMobileDataDownloads.mockImplementationOnce((allow: boolean) => {
      order.push(`setMobileData:${allow}`);
    });

    const initial = renderHook(() => roar.useModelStates({ allowMobileData: true }));
    expect(initial?.whisper.status).toBe("absent");
    expect(order.indexOf("addListener:onDownload")).toBeGreaterThanOrEqual(0);
    expect(order.indexOf("setMobileData:true")).toBeGreaterThan(order.indexOf("addListener:onDownload"));

    // Verify onDownload updates catalog models cleanly and ignores custom model IDs.
    resetHookHarness();
    RoarVoice.modelState.mockImplementation(withReady());
    renderHook(() => roar.useModelStates());

    RoarVoice.modelState.mockClear();
    emit("onDownload", readyModel("whisper"));
    // Emit a custom model download event: must NOT add a key to useModelStates!
    emit("onDownload", modelOf("my-custom-model", { status: "downloading", percent: 45, bytes: 100, size: 220 }));

    expect(RoarVoice.modelState).not.toHaveBeenCalled();
    const updated = states[0] as Record<string, roar.ModelState<roar.AnyModelId>>;
    expect(updated.whisper.status).toBe("ready");
    expect(updated.cohere2b.status).toBe("absent");
    expect(Object.keys(updated).sort()).toEqual(["cohere2b", "nano", "parakeet110m", "parakeetUltra", "whisper", "whisperSmall"]);
    expect("my-custom-model" in updated).toBe(false);
  });

  it("useVoiceEngine resolves engine without subscribing to download progress ticks", () => {
    const chosen = renderHook(() => roar.useVoiceEngine({ enabled: true, prefer: "cohere2b", allowMobileData: false }));
    expect(chosen).toBe("cohere2b");
    expect(RoarVoice.addListener).not.toHaveBeenCalled();
    expect(RoarVoice.setMobileDataDownloads).toHaveBeenCalledWith(false);
    // Emitting download ticks does not touch useVoiceEngine
    emit("onDownload", modelOf("whisper", { status: "downloading", percent: 50 }));
    expect(RoarVoice.addListener).not.toHaveBeenCalled();
  });
});

describe("useRoarDictation", () => {
  beforeEach(() => {
    resetHookHarness();
    installRoarMock();
    jest.clearAllMocks();
    clearListeners();
    (PermissionsAndroid.check as jest.Mock).mockResolvedValue(true);
    (PermissionsAndroid.request as jest.Mock).mockResolvedValue("granted");
    RoarVoice.modelState.mockImplementation(withReady("whisper"));
  });

  afterEach(() => {
    resetHookHarness();
    uninstallRoarMock();
  });

  it("runs full idle -> starting -> recording -> transcribing -> idle lifecycle, tracks level/elapsedMs/modelState, and clears errors at next start", async () => {
    let resolveStart!: () => void;
    let resolveStop!: (h: roar.Heard<roar.AnyModelId> | null) => void;
    const onHeard = jest.fn();

    let props: roar.UseRoarDictationOptions<"whisper"> = {
      model: "whisper",
      hints: "RoarVoice",
      onHeard,
    };

    const r0 = renderHook(() => roar.useRoarDictation(props));
    expect(r0.status).toBe("idle");
    expect(r0.level).toBe(0);
    expect(r0.elapsedMs).toBe(0);
    expect(r0.error).toBeNull();
    expect(r0.model).toBe("whisper");
    expect(r0.modelState?.status).toBe("ready");

    // onDownload updates modelState for matching model only
    emit("onDownload", modelOf("nano", { status: "downloading", percent: 50 }));
    expect(rerenderCurrent<roar.RoarDictation<"whisper">>().modelState?.model).toBe("whisper");
    emit("onDownload", modelOf("whisper", { status: "downloading", percent: 80, bytes: 10, size: 20 }));
    expect(rerenderCurrent<roar.RoarDictation<"whisper">>().modelState?.percent).toBe(80);
    emit("onDownload", readyModel("whisper"));
    expect(rerenderCurrent<roar.RoarDictation<"whisper">>().modelState?.status).toBe("ready");

    // Start recording
    let onStartEntered!: () => void;
    const startEntered = new Promise<void>((r) => { onStartEntered = r; });
    RoarVoice.start.mockImplementationOnce(() => new Promise<void>((r) => {
      resolveStart = r;
      onStartEntered();
    }));
    const startP = r0.start();
    expect(rerenderCurrent<roar.RoarDictation<"whisper">>().status).toBe("starting");

    await startEntered;
    resolveStart();
    await startP;
    expect(RoarVoice.start).toHaveBeenCalledWith("whisper", "RoarVoice");
    expect(rerenderCurrent<roar.RoarDictation<"whisper">>().status).toBe("recording");

    // Receive live audio level updates
    emit("onLevel", { level: 0.65, ms: 2_350 });
    const recording = rerenderCurrent<roar.RoarDictation<"whisper">>();
    expect(recording.level).toBe(0.65);
    expect(recording.elapsedMs).toBe(2_350);

    // Stop recording -> transcribing -> idle
    RoarVoice.stop.mockImplementationOnce(() => new Promise((r) => { resolveStop = r; }));
    const stopP = recording.stop();
    const transcribing = rerenderCurrent<roar.RoarDictation<"whisper">>();
    expect(transcribing.status).toBe("transcribing");
    expect(transcribing.level).toBe(0);

    // Late level events during transcribing are ignored (listener unsubscribed)
    emit("onLevel", { level: 0.9, ms: 9_999 });
    expect(rerenderCurrent<roar.RoarDictation<"whisper">>().level).toBe(0);

    resolveStop(heard("  hello world  ", "whisper"));
    const said = await stopP;
    expect(said).toBe("hello world");
    expect(onHeard).toHaveBeenCalledTimes(1);

    const done = rerenderCurrent<roar.RoarDictation<"whisper">>();
    expect(done.status).toBe("idle");
    expect(done.level).toBe(0);
    expect(done.elapsedMs).toBe(0);
    expect(done.error).toBeNull();

    // Error on stop goes to `error` and resolves null; next start clears `error`
    RoarVoice.start.mockResolvedValueOnce(undefined);
    await done.start();
    RoarVoice.stop.mockResolvedValueOnce(heard("   ", "whisper"));
    await expect(done.stop()).resolves.toBeNull();
    const errored = rerenderCurrent<roar.RoarDictation<"whisper">>();
    expect(errored.status).toBe("idle");
    expect(errored.error).toBeInstanceOf(roar.VoiceError);
    expect(errored.error?.code).toBe("input");

    RoarVoice.start.mockResolvedValueOnce(undefined);
    await errored.start();
    expect(rerenderCurrent<roar.RoarDictation<"whisper">>().error).toBeNull();
  });

  it("keeps stable callback identity across renders while always reading the latest options", async () => {
    const onHeard1 = jest.fn();
    const onHeard2 = jest.fn();
    let props: roar.UseRoarDictationOptions<roar.AnyModelId> = {
      model: "whisper",
      hints: "first-hint",
      onHeard: onHeard1,
      errorLines: { input: "First input" },
    };

    const first = renderHook(() => roar.useRoarDictation(props));
    const { start, stop, cancel, download } = first;

    // Update every option and rerender
    props = {
      model: "nano",
      hints: () => "latest-hint",
      onHeard: onHeard2,
      postProcess: (s) => s.toUpperCase(),
      errorLines: { input: "Latest input" },
    };
    RoarVoice.modelState.mockImplementation(withReady("whisper", "nano"));
    const second = rerenderCurrent<roar.RoarDictation<roar.AnyModelId>>();

    expect(second.start).toBe(start);
    expect(second.stop).toBe(stop);
    expect(second.cancel).toBe(cancel);
    expect(second.download).toBe(download);

    // Calling original `download` reference uses latest model ("nano")
    download(true);
    expect(RoarVoice.downloadModel).toHaveBeenCalledWith("nano", true);

    // Calling original `start` and `stop` references uses latest model, hints, onHeard, postProcess
    await start();
    expect(RoarVoice.start).toHaveBeenCalledWith("nano", "latest-hint");
    RoarVoice.stop.mockResolvedValueOnce(heard("hello", "nano"));
    await expect(stop()).resolves.toBe("HELLO");
    expect(RoarVoice.stop).toHaveBeenCalledWith("latest-hint");
    expect(onHeard1).not.toHaveBeenCalled();
    expect(onHeard2).toHaveBeenCalledTimes(1);

    // Latest errorLines are honored too
    await start();
    RoarVoice.stop.mockResolvedValueOnce(heard("   ", "nano"));
    await expect(stop()).resolves.toBeNull();
    expect(rerenderCurrent<roar.RoarDictation<roar.AnyModelId>>().error).toMatchObject({
      code: "input",
      message: "Latest input",
    });
  });

  it("handles double start as a no-op while starting, recording, or transcribing", async () => {
    let resolveStart!: () => void;
    let onStartEntered!: () => void;
    const startEntered = new Promise<void>((r) => { onStartEntered = r; });
    let resolveStop!: (h: roar.Heard<roar.AnyModelId> | null) => void;
    RoarVoice.start.mockImplementationOnce(() => new Promise<void>((r) => {
      resolveStart = r;
      onStartEntered();
    }));

    const hook = renderHook(() => roar.useRoarDictation({ model: "whisper" }));
    const p1 = hook.start();
    // Double start while starting
    const p2 = hook.start();
    await expect(p2).resolves.toBeUndefined();
    await startEntered;
    expect(RoarVoice.start).toHaveBeenCalledTimes(1);

    resolveStart();
    await p1;
    expect(rerenderCurrent<roar.RoarDictation>().status).toBe("recording");

    // Double start while recording
    await hook.start();
    expect(RoarVoice.start).toHaveBeenCalledTimes(1);
    expect(rerenderCurrent<roar.RoarDictation>().status).toBe("recording");

    // Double start while transcribing
    RoarVoice.stop.mockImplementationOnce(() => new Promise((r) => { resolveStop = r; }));
    const stopP = hook.stop();
    await hook.start();
    expect(RoarVoice.start).toHaveBeenCalledTimes(1);
    expect(rerenderCurrent<roar.RoarDictation>().status).toBe("transcribing");

    // Double stop while transcribing returns null without calling native stop again
    await expect(hook.stop()).resolves.toBeNull();
    expect(RoarVoice.stop).toHaveBeenCalledTimes(1);

    resolveStop(heard("done", "whisper"));
    await expect(stopP).resolves.toBe("done");
    expect(rerenderCurrent<roar.RoarDictation>().status).toBe("idle");
  });

  it("handles stop() while starting (during permission prompt or pending native start)", async () => {
    let resolveStart!: () => void;
    let onNativeStart!: () => void;
    const nativeEntered = new Promise<void>((r) => { onNativeStart = r; });
    RoarVoice.start.mockImplementationOnce(() => new Promise<void>((r) => {
      resolveStart = r;
      onNativeStart();
    }));

    const hook = renderHook(() => roar.useRoarDictation({ model: "whisper" }));
    const startP = hook.start();
    await nativeEntered;
    expect(rerenderCurrent<roar.RoarDictation>().status).toBe("starting");

    const stopResult = await hook.stop();
    expect(stopResult).toBeNull();
    expect(RoarVoice.stop).not.toHaveBeenCalled();
    expect(RoarVoice.cancel).toHaveBeenCalledTimes(1);
    expect(rerenderCurrent<roar.RoarDictation>().status).toBe("idle");

    // When pending native start settles late, status stays idle and native recording is cancelled.
    resolveStart();
    await startP;
    expect(rerenderCurrent<roar.RoarDictation>().status).toBe("idle");
    expect(rerenderCurrent<roar.RoarDictation>().error).toBeNull();
    expect(RoarVoice.cancel).toHaveBeenCalledTimes(2);
  });

  it("handles cancel() while transcribing, suppressing late transcripts, onHeard, and errors", async () => {
    let resolveStop!: (h: roar.Heard<roar.AnyModelId> | null) => void;
    const onHeard = jest.fn();
    const postProcess = jest.fn((s: string) => s);

    const hook = renderHook(() => roar.useRoarDictation({ model: "whisper", onHeard, postProcess }));
    await hook.start();

    RoarVoice.stop.mockImplementationOnce(() => new Promise((r) => { resolveStop = r; }));
    const stopP = hook.stop();
    expect(rerenderCurrent<roar.RoarDictation>().status).toBe("transcribing");

    hook.cancel();
    expect(RoarVoice.cancel).toHaveBeenCalledTimes(1);
    expect(rerenderCurrent<roar.RoarDictation>().status).toBe("idle");

    // Native stop resolves late with text: must be ignored and stopP must resolve null.
    resolveStop(heard("stale transcript", "whisper"));
    await expect(stopP).resolves.toBeNull();
    expect(onHeard).not.toHaveBeenCalled();
    expect(postProcess).not.toHaveBeenCalled();
    expect(rerenderCurrent<roar.RoarDictation>().status).toBe("idle");
    expect(rerenderCurrent<roar.RoarDictation>().error).toBeNull();

    // Also verify cancel() while transcribing suppresses late native rejection.
    let rejectStop!: (err: unknown) => void;
    await hook.start();
    RoarVoice.stop.mockImplementationOnce(() => new Promise((_, rej) => { rejectStop = rej; }));
    const stopP2 = hook.stop();
    hook.cancel();
    rejectStop(Object.assign(new Error("boom"), { code: "failed" }));
    await expect(stopP2).resolves.toBeNull();
    expect(rerenderCurrent<roar.RoarDictation>().error).toBeNull();
  });

  it("handles model changing mid-recording without cancelling the active recording", async () => {
    RoarVoice.modelState.mockImplementation(withReady("whisper", "nano"));
    let model: roar.ModelId = "whisper";

    const r1 = renderHook(() => roar.useRoarDictation({ model }));
    await r1.start();
    expect(RoarVoice.start).toHaveBeenCalledWith("whisper", null);
    expect(rerenderCurrent<roar.RoarDictation>().status).toBe("recording");

    // Change model prop mid-recording
    model = "nano";
    const r2 = rerenderCurrent<roar.RoarDictation>();
    expect(r2.model).toBe("nano");
    expect(r2.modelState?.model).toBe("nano");
    expect(r2.status).toBe("recording");
    expect(RoarVoice.cancel).not.toHaveBeenCalled();

    // Audio levels still arrive for the active recording
    emit("onLevel", { level: 0.4, ms: 1_500 });
    expect(rerenderCurrent<roar.RoarDictation>().elapsedMs).toBe(1_500);

    // Stop finishes the whisper recording cleanly
    RoarVoice.stop.mockResolvedValueOnce(heard("from whisper", "whisper"));
    await expect(r2.stop()).resolves.toBe("from whisper");
    expect(rerenderCurrent<roar.RoarDictation>().status).toBe("idle");

    // Next start uses the newly selected model ("nano")
    await r2.start();
    expect(RoarVoice.start).toHaveBeenLastCalledWith("nano", null);
  });

  it("handles React StrictMode double mount cleanly without spurious cancel or broken state updates", async () => {
    const hook = renderHookStrictMode(() => roar.useRoarDictation({ model: "whisper" }));
    expect(RoarVoice.cancel).not.toHaveBeenCalled();
    expect(hook.status).toBe("idle");

    await hook.start();
    expect(rerenderCurrent<roar.RoarDictation>().status).toBe("recording");

    emit("onLevel", { level: 0.5, ms: 500 });
    expect(rerenderCurrent<roar.RoarDictation>().level).toBe(0.5);

    RoarVoice.stop.mockResolvedValueOnce(heard("strict ok", "whisper"));
    await expect(hook.stop()).resolves.toBe("strict ok");
    expect(rerenderCurrent<roar.RoarDictation>().status).toBe("idle");
  });

  it("unmount cancels only a recording this hook started, removes listeners, and never sets state afterwards", async () => {
    // Case 1: unmount while idle MUST NOT call RoarVoice.cancel()
    const idleHook = renderHook(() => roar.useRoarDictation({ model: "whisper" }));
    expect(idleHook.status).toBe("idle");
    unmountHook();
    expect(RoarVoice.cancel).not.toHaveBeenCalled();
    emit("onDownload", modelOf("whisper", { status: "downloading", percent: 10 }));
    emit("onLevel", { level: 0.8, ms: 200 });
    expect(setStateAfterUnmountCount).toBe(0);

    // Calling cancel() when idle also does not cancel another component's recording
    resetHookHarness();
    RoarVoice.cancel.mockClear();
    const idle2 = renderHook(() => roar.useRoarDictation({ model: "whisper" }));
    idle2.cancel();
    expect(RoarVoice.cancel).not.toHaveBeenCalled();

    // Case 2: unmount while recording cancels our recording, removes listeners, and ignores late settlements/events
    let resolveStop!: (h: roar.Heard<roar.AnyModelId> | null) => void;
    await idle2.start();
    expect(rerenderCurrent<roar.RoarDictation>().status).toBe("recording");
    unmountHook();
    expect(RoarVoice.cancel).toHaveBeenCalledTimes(1);
    emit("onLevel", { level: 0.9, ms: 900 });
    emit("onDownload", modelOf("whisper", { status: "absent" }));
    expect(setStateAfterUnmountCount).toBe(0);

    // Case 3: unmount while transcribing cancels and never sets state when stop settles late
    resetHookHarness();
    RoarVoice.cancel.mockClear();
    const rec3 = renderHook(() => roar.useRoarDictation({ model: "whisper" }));
    await rec3.start();
    RoarVoice.stop.mockImplementationOnce(() => new Promise((r) => { resolveStop = r; }));
    const stopP = rec3.stop();
    unmountHook();
    expect(RoarVoice.cancel).toHaveBeenCalledTimes(1);
    resolveStop(heard("after unmount", "whisper"));
    await expect(stopP).resolves.toBeNull();
    expect(setStateAfterUnmountCount).toBe(0);

    // Case 4: unmount while starting (in native.start) cancels and ignores late native start failure
    resetHookHarness();
    RoarVoice.cancel.mockClear();
    let rejectStart!: (e: unknown) => void;
    let onStartEntered!: () => void;
    const startEntered = new Promise<void>((r) => { onStartEntered = r; });
    RoarVoice.start.mockImplementationOnce(() => new Promise((_, rej) => {
      rejectStart = rej;
      onStartEntered();
    }));
    const rec4 = renderHook(() => roar.useRoarDictation({ model: "whisper" }));
    const startP = rec4.start();
    await startEntered;
    unmountHook();
    expect(RoarVoice.cancel).toHaveBeenCalledTimes(1);
    rejectStart(Object.assign(new Error("mic failed"), { code: "hardwareFailed" }));
    await expect(startP).resolves.toBeUndefined();
    expect(setStateAfterUnmountCount).toBe(0);
  });

  it("handles 1-minute capped recording cleanly and supports registered custom models", async () => {
    roar.registerModel({ id: "custom-cohere", family: "cohere", path: "/data/c.gguf" });
    const hook = renderHook(() => roar.useRoarDictation({
      model: "custom-cohere",
      hints: "AgentScreen.tsx",
    }));
    expect(hook.modelState?.status).toBe("ready");

    await hook.start();
    emit("onLevel", { level: 0.25, ms: 60_000 });
    expect(rerenderCurrent<roar.RoarDictation<"custom-cohere">>().elapsedMs).toBe(60_000);

    RoarVoice.stop.mockResolvedValueOnce(heard("Open agent screen.tsx.", "custom-cohere", { audioMs: 60_000 }));
    await expect(hook.stop()).resolves.toBe("Open AgentScreen.tsx.");
    expect(rerenderCurrent<roar.RoarDictation<"custom-cohere">>().status).toBe("idle");
  });

  it("supports live transcript with committed/partial resets, final text on stop, error preservation, and live read at start", async () => {
    let live = false;
    const hook0 = renderHook(() => roar.useRoarDictation({ model: "cohere2b", hints: "AgentScreen.tsx", live }));
    RoarVoice.modelState.mockImplementation(withReady("cohere2b"));
    expect(hook0.committed).toBe("");
    expect(hook0.partial).toBe("");

    // With live off: no onTranscript listener and start called with 2 args
    await hook0.start();
    expect(RoarVoice.start).toHaveBeenCalledWith("cohere2b", "AgentScreen.tsx");
    expect(RoarVoice.start.mock.calls[0]).toHaveLength(2);
    expect(RoarVoice.addListener).not.toHaveBeenCalledWith("onTranscript", expect.anything());
    // Flipping live mid-recording does not affect the current run
    live = true;
    rerenderCurrent<roar.RoarDictation<"cohere2b">>();
    RoarVoice.stop.mockResolvedValueOnce(heard("normal text", "cohere2b"));
    expect(await hook0.stop()).toBe("normal text");
    expect(rerenderCurrent<roar.RoarDictation<"cohere2b">>().committed).toBe("");
    expect(rerenderCurrent<roar.RoarDictation<"cohere2b">>().partial).toBe("");

    // Next start reads live=true
    RoarVoice.start.mockClear();
    await hook0.start();
    expect(RoarVoice.start).toHaveBeenCalledWith("cohere2b", "AgentScreen.tsx", true);
    emit("onTranscript", { committed: "Open agent screen.tsx", partial: " now" });
    const mid = rerenderCurrent<roar.RoarDictation<"cohere2b">>();
    expect(mid.committed).toBe("Open AgentScreen.tsx");
    expect(mid.partial).toBe(" now");

    // Flipping live off mid-recording keeps current live run active
    live = false;
    rerenderCurrent<roar.RoarDictation<"cohere2b">>();
    RoarVoice.stop.mockResolvedValueOnce(heard("Open agent screen.tsx now.", "cohere2b"));
    const finalText = await hook0.stop();
    expect(finalText).toBe("Open AgentScreen.tsx now.");
    const done = rerenderCurrent<roar.RoarDictation<"cohere2b">>();
    expect(done.committed).toBe("Open AgentScreen.tsx now.");
    expect(done.partial).toBe("");

    // Next live start resets committed and partial; cancel resets both
    live = true;
    rerenderCurrent<roar.RoarDictation<"cohere2b">>();
    await hook0.start();
    const afterRestart = rerenderCurrent<roar.RoarDictation<"cohere2b">>();
    expect(afterRestart.committed).toBe("");
    expect(afterRestart.partial).toBe("");
    emit("onTranscript", { committed: "first", partial: " draft" });
    expect(rerenderCurrent<roar.RoarDictation<"cohere2b">>().partial).toBe(" draft");
    hook0.cancel();
    const afterCancel = rerenderCurrent<roar.RoarDictation<"cohere2b">>();
    expect(afterCancel.committed).toBe("");
    expect(afterCancel.partial).toBe("");

    // Error after stop keeps committed and clears partial
    await hook0.start();
    emit("onTranscript", { committed: "kept text", partial: " dropped guess" });
    RoarVoice.stop.mockRejectedValueOnce(Object.assign(new Error("Transcription failed (oom)"), { code: "failed" }));
    expect(await hook0.stop()).toBeNull();
    const afterErr = rerenderCurrent<roar.RoarDictation<"cohere2b">>();
    expect(afterErr.error?.code).toBe("failed");
    expect(afterErr.committed).toBe("kept text");
    expect(afterErr.partial).toBe("");

    // Unmount prevents any late transcript state updates
    await hook0.start();
    unmountHook();
    emit("onTranscript", { committed: "after unmount", partial: " nope" });
    expect(setStateAfterUnmountCount).toBe(0);
  });
});
