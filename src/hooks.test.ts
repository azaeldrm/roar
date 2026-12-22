// Tests the main barrel (`src/index.ts`) import safety and React hooks (`useModelStates`, `useVoiceEngine`),
// including effect ordering, StrictMode state-updater purity, and zero download-tick re-renders in `useVoiceEngine`.
const states: unknown[] = [];
const memos: Array<{ value: unknown; deps?: unknown[] }> = [];
const effects: Array<{ fn: () => void | (() => void); deps?: unknown[]; cleanup?: () => void }> = [];
let stateIdx = 0;
let memoIdx = 0;
let effectIdx = 0;
let setStateCalls: Array<(prev: any) => any> = [];

jest.mock("react", () => ({
  useState<T>(init: T | (() => T)) {
    const idx = stateIdx++;
    if (!(idx in states)) {
      states[idx] = typeof init === "function" ? (init as () => T)() : init;
    }
    const setState = (next: T | ((prev: T) => T)) => {
      if (typeof next === "function") {
        setStateCalls.push(next as (prev: any) => any);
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
  useMemo<T>(fn: () => T, deps?: unknown[]) {
    const idx = memoIdx++;
    const prev = memos[idx];
    const changed = !prev || !deps || !prev.deps || deps.some((d, i) => !Object.is(d, prev.deps![i]));
    if (changed) memos[idx] = { value: fn(), deps };
    return memos[idx].value as T;
  },
  useEffect(fn: () => void | (() => void), deps?: unknown[]) {
    const idx = effectIdx++;
    effects[idx] = { fn, deps, cleanup: effects[idx]?.cleanup };
  },
}));

import * as roar from "./index";
import { RoarVoice, SIZES, clearListeners, emit, installRoarMock, modelOf, readyModel, uninstallRoarMock, withReady } from "./testing/mock";

function resetHookHarness() {
  states.length = 0;
  memos.length = 0;
  effects.forEach((e) => e.cleanup?.());
  effects.length = 0;
  stateIdx = 0;
  memoIdx = 0;
  effectIdx = 0;
  setStateCalls = [];
}

function renderHook<T>(run: () => T): T {
  stateIdx = 0;
  memoIdx = 0;
  effectIdx = 0;
  const result = run();
  for (const eff of effects) {
    eff.cleanup?.();
    eff.cleanup = eff.fn() || undefined;
  }
  return result;
}

describe("barrel import safety (`src/index.ts`)", () => {
  afterEach(() => {
    uninstallRoarMock();
    resetHookHarness();
  });

  it("imports cleanly and degrades gracefully when native module is absent", () => {
    roar.setNativeModule(null);
    expect(roar.getNative()).toBeNull();
    expect(roar.npuSupported()).toBe(false);
    expect(roar.gpuSupported()).toBe(false);
    expect(roar.modelState("whisper")).toBeNull();
    expect(roar.sizeLabel(SIZES.whisper)).toBe("886 MB");
    expect(roar.buildHints({ priority: ["roar"] })).toBe("roar");
    expect(roar.fixSpelling("Open agent screen.tsx.", "AgentScreen.tsx")).toBe("Open AgentScreen.tsx.");
    expect(renderHook(() => roar.useModelStates())).toBeNull();
    expect(renderHook(() => roar.useVoiceEngine({ enabled: true, prefer: "whisper" }))).toBeNull();
    expect(() => roar.RoarVoice.npuSupported()).toThrow(/not available/);
  });
});

describe("React hooks (`useModelStates` and `useVoiceEngine`)", () => {
  beforeEach(() => {
    resetHookHarness();
    installRoarMock();
    jest.clearAllMocks();
    clearListeners();
    RoarVoice.modelState.mockImplementation(withReady());
    RoarVoice.npuSupported.mockReturnValue(true);
  });

  afterEach(() => {
    resetHookHarness();
    uninstallRoarMock();
  });

  it("subscribes to onDownload BEFORE syncing allowMobileData and keeps state updaters pure", () => {
    const order: string[] = [];
    RoarVoice.addListener.mockImplementation((event: string, fn: any) => {
      order.push(`addListener:${event}`);
      return { remove: () => order.push(`remove:${event}`) };
    });
    RoarVoice.setMobileDataDownloads.mockImplementation((allow: boolean) => {
      order.push(`setMobileData:${allow}`);
    });

    const initial = renderHook(() => roar.useModelStates({ allowMobileData: true }));
    expect(initial?.whisper.status).toBe("absent");
    expect(order.indexOf("addListener:onDownload")).toBeGreaterThanOrEqual(0);
    expect(order.indexOf("setMobileData:true")).toBeGreaterThan(order.indexOf("addListener:onDownload"));

    // Wire real listener to verify onDownload updates state cleanly under StrictMode
    resetHookHarness();
    const listeners = new Set<(e: any) => void>();
    RoarVoice.addListener.mockImplementation((_e: string, fn: any) => {
      listeners.add(fn);
      return { remove: () => listeners.delete(fn) };
    });
    RoarVoice.modelState.mockImplementation(withReady());
    renderHook(() => roar.useModelStates());

    RoarVoice.modelState.mockClear();
    const readyWhisper = readyModel("whisper");
    listeners.forEach((fn) => fn(readyWhisper));
    expect(RoarVoice.modelState).not.toHaveBeenCalled();
    const updated = states[0] as Record<roar.ModelId, roar.ModelState>;
    expect(updated.whisper.status).toBe("ready");
    expect(updated.cohere2b.status).toBe("absent");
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
