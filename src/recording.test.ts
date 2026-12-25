import { PermissionsAndroid } from "react-native";
import { setNativeModule } from "./native";
import { registerModel } from "./models";
import { RoarVoice, clearListeners, emit, heard, installRoarMock, modelOf, uninstallRoarMock, withReady } from "./testing/mock";
import { VOICE_LINES, createRecorder, defaultPostProcess, insertSaid, toVoiceError } from "./recording";

describe("insertSaid", () => {
  it("puts what was said at the cursor, spaced from the words around it", () => {
    expect(insertSaid("", "hi")).toEqual({ text: "hi", cursor: 2 });
    expect(insertSaid("check", "the disk")).toEqual({ text: "check the disk", cursor: 14 });
    expect(insertSaid("restart now", "immich", { start: 7, end: 7 })).toEqual({ text: "restart immich now", cursor: 14 });
    expect(insertSaid("restart now", "immich", { start: 8, end: 8 })).toEqual({ text: "restart immich now", cursor: 14 });
    expect(insertSaid("fix it.", "the reader", { start: 6, end: 6 })).toEqual({ text: "fix it the reader.", cursor: 17 });
    expect(insertSaid("restart X now", "immich", { start: 8, end: 9 })).toEqual({ text: "restart immich now", cursor: 14 });
    expect(insertSaid("go", "first", { start: 0, end: 0 })).toEqual({ text: "first go", cursor: 5 });
    expect(insertSaid("abc", "x", { start: 99, end: 120 })).toEqual({ text: "abc x", cursor: 5 });
  });
});

describe("toVoiceError", () => {
  it("preserves nested parentheses, honors custom failed/file lines, and rejects prototype keys", () => {
    expect(toVoiceError(Object.assign(new Error("Transcription failed (foo(bar))"), { code: "failed" })).message)
      .toBe("Transcription failed (foo(bar)). Try again.");
    expect(toVoiceError(Object.assign(new Error("Transcription failed (oom)"), { code: "failed" }), { failed: "Custom failure." }).message)
      .toBe("Custom failure.");
    expect(toVoiceError(Object.assign(new Error("weird"), { code: "toString" })).code).toBe("failed");
    expect(toVoiceError(Object.assign(new Error("weird"), { code: "toString" })).message).toContain("toString: weird");
  });

  it("maps badModel, duplicateModel, and badUrl preserving native messages or falling back to VOICE_LINES", () => {
    expect(toVoiceError(Object.assign(new Error("Not a GGUF file"), { code: "badModel" })))
      .toMatchObject({ code: "badModel", message: "Not a GGUF file" });
    expect(toVoiceError({ code: "badModel" }))
      .toMatchObject({ code: "badModel", message: VOICE_LINES.badModel });
    expect(toVoiceError(Object.assign(new Error("Already exists"), { code: "duplicateModel" }), { duplicateModel: "Custom dup." }))
      .toMatchObject({ code: "duplicateModel", message: "Custom dup." });
    expect(toVoiceError(Object.assign(new Error("Must use https"), { code: "badUrl" })))
      .toMatchObject({ code: "badUrl", message: "Must use https" });
  });
});

describe("createRecorder", () => {
  beforeEach(() => {
    installRoarMock();
    jest.clearAllMocks();
    clearListeners();
    (PermissionsAndroid.check as jest.Mock).mockResolvedValue(true);
    (PermissionsAndroid.request as jest.Mock).mockResolvedValue("granted");
    RoarVoice.modelState.mockImplementation(withReady("whisper"));
  });

  afterAll(() => {
    uninstallRoarMock();
  });

  it("asks for the microphone the first time, then records", async () => {
    (PermissionsAndroid.check as jest.Mock).mockResolvedValueOnce(false);
    await createRecorder(() => "whisper", () => "").start();
    expect(PermissionsAndroid.request).toHaveBeenCalled();
    expect(RoarVoice.start).toHaveBeenCalledWith("whisper", null);
  });

  it("rejects with permission when microphone is denied", async () => {
    (PermissionsAndroid.check as jest.Mock).mockResolvedValueOnce(false);
    (PermissionsAndroid.request as jest.Mock).mockResolvedValueOnce("never_ask_again");
    await expect(createRecorder(() => "whisper", () => "").start()).rejects.toMatchObject({
      code: "permission",
      message: VOICE_LINES.permission,
    });
    expect(RoarVoice.start).not.toHaveBeenCalled();
  });

  it("checks model readiness before asking for the microphone", async () => {
    RoarVoice.modelState.mockReturnValueOnce(modelOf("whisper", { status: "downloading", percent: 5, bytes: 1 }));
    (PermissionsAndroid.check as jest.Mock).mockResolvedValueOnce(false);
    await expect(createRecorder(() => "whisper", () => "").start()).rejects.toMatchObject({ code: "noModel" });
    expect(PermissionsAndroid.request).not.toHaveBeenCalled();
    expect(RoarVoice.start).not.toHaveBeenCalled();
  });

  it("passes hints at start for background pieces and fresh hints at stop", async () => {
    let folder = "a";
    RoarVoice.stop.mockResolvedValueOnce(heard("  restart immich "));
    const rec = createRecorder(() => "whisper", () => folder);
    await rec.start();
    expect(RoarVoice.start).toHaveBeenCalledWith("whisper", "a");
    folder = "roar";
    expect(await rec.stop()).toBe("restart immich");
    expect(RoarVoice.stop).toHaveBeenCalledWith("roar");
  });

  it("fixes spelling for Cohere and Parakeet models, leaving Whisper untouched", async () => {
    const rec = createRecorder(() => "cohere2b", () => "AgentScreen.tsx, --children, devbox");
    RoarVoice.stop
      .mockResolvedValueOnce(heard("Open agent screen.tsx on Dev Box for the children.", "cohere2b", { processor: "NPU" }))
      .mockResolvedValueOnce(heard("Open agent screen.tsx on Dev Box.", "whisper"))
      .mockResolvedValueOnce(heard("Open agent screen.tsx.", "cohere2b", { fellBack: true, processor: "CPU" }))
      .mockResolvedValueOnce(heard("Open agent screen.tsx.", "nano", { processor: "NPU" }))
      .mockResolvedValueOnce(heard("Open agent screen.tsx.", "parakeetUltra", { processor: "NPU" }))
      .mockResolvedValueOnce(heard("Open agent screen.tsx.", "parakeet110m", { processor: "CPU" }));
    expect(await rec.stop()).toBe("Open AgentScreen.tsx on devbox for the children.");
    expect(await rec.stop()).toBe("Open agent screen.tsx on Dev Box.");
    expect(await rec.stop()).toBe("Open AgentScreen.tsx.");
    expect(await rec.stop()).toBe("Open AgentScreen.tsx.");
    expect(await rec.stop()).toBe("Open AgentScreen.tsx.");
    expect(await rec.stop()).toBe("Open AgentScreen.tsx.");
  });

  it("invokes onHeard with timing metadata on non-empty speech, skips silent, and does not disguise callback bugs", async () => {
    const onHeard = jest.fn();
    RoarVoice.stop
      .mockResolvedValueOnce(heard("restart immich", "whisper"))
      .mockResolvedValueOnce(heard("   "))
      .mockResolvedValueOnce(heard("hello", "whisper"));
    const rec = createRecorder(() => "whisper", () => "", { onHeard });
    await rec.stop();
    await expect(rec.stop()).rejects.toMatchObject({ code: "silent" });
    expect(onHeard).toHaveBeenCalledTimes(1);
    expect(onHeard.mock.calls[0][0]).toMatchObject({ model: "whisper", audioMs: 11_000, ms: 1_020, processor: "GPU" });

    // Application exception in onHeard must propagate untouched (not disguised as VoiceError("failed"))
    const appBug = new TypeError("app store crash");
    onHeard.mockImplementationOnce(() => { throw appBug; });
    await expect(rec.stop()).rejects.toBe(appBug);
  });

  it("preserves diagnostic details on failure and returns null when cancelled", async () => {
    RoarVoice.stop
      .mockRejectedValueOnce(Object.assign(new Error("Transcription failed (out of memory)"), { code: "failed" }))
      .mockRejectedValueOnce(Object.assign(new Error("boom"), { code: "ERR_UNEXPECTED" }))
      .mockResolvedValueOnce(null);
    const rec = createRecorder(() => "whisper", () => "");
    await expect(rec.stop()).rejects.toMatchObject({ code: "failed", message: "Transcription failed (out of memory). Try again." });
    await expect(rec.stop()).rejects.toMatchObject({ code: "failed", message: "Transcription failed (ERR_UNEXPECTED: boom). Try again." });
    expect(await rec.stop()).toBeNull();
  });

  it("subscribes and unsubscribes onLevel events and degrades cleanly when native module is absent", () => {
    const fn = jest.fn();
    const off = createRecorder(() => "whisper").onLevel(fn);
    emit("onLevel", { level: 0.5, ms: 1200 });
    off();
    emit("onLevel", { level: 0.7, ms: 1250 });
    expect(fn).toHaveBeenCalledTimes(1);
    expect(fn).toHaveBeenCalledWith(0.5, 1200);

    setNativeModule(null);
    const noop = createRecorder(() => "whisper").onLevel(fn);
    expect(() => noop()).not.toThrow();
  });

  it("leaves no recording when cancel() runs while awaiting microphone permission", async () => {
    let resolvePerm!: (v: string) => void;
    let onPermRequested!: () => void;
    const permRequested = new Promise<void>((r) => { onPermRequested = r; });
    (PermissionsAndroid.check as jest.Mock).mockResolvedValueOnce(false);
    (PermissionsAndroid.request as jest.Mock).mockImplementationOnce(
      () => new Promise<string>((r) => { resolvePerm = r; onPermRequested(); }),
    );
    const rec = createRecorder(() => "whisper", () => "ctx");
    const starting = rec.start();
    await permRequested;
    rec.cancel();
    resolvePerm("granted");
    await expect(starting).resolves.toBeUndefined();
    expect(RoarVoice.start).not.toHaveBeenCalled();
  });

  it("resolves null and leaves no recording when stop() runs while awaiting microphone permission", async () => {
    let resolvePerm!: (v: string) => void;
    let onPermRequested!: () => void;
    const permRequested = new Promise<void>((r) => { onPermRequested = r; });
    (PermissionsAndroid.check as jest.Mock).mockResolvedValueOnce(false);
    (PermissionsAndroid.request as jest.Mock).mockImplementationOnce(
      () => new Promise<string>((r) => { resolvePerm = r; onPermRequested(); }),
    );
    const rec = createRecorder(() => "whisper", () => "ctx");
    const starting = rec.start();
    await permRequested;
    await expect(rec.stop()).resolves.toBeNull();
    resolvePerm("granted");
    await expect(starting).resolves.toBeUndefined();
    expect(RoarVoice.start).not.toHaveBeenCalled();
    expect(RoarVoice.stop).not.toHaveBeenCalled();
  });

  it("cancels native recording if cancel() or stop() runs while native start() is pending", async () => {
    let resolveNative1!: () => void;
    let onNative1!: () => void;
    const native1Entered = new Promise<void>((r) => { onNative1 = r; });
    RoarVoice.start.mockImplementationOnce(() => new Promise<void>((r) => { resolveNative1 = r; onNative1(); }));
    const rec = createRecorder(() => "whisper", () => "");
    const p1 = rec.start();
    await native1Entered;
    rec.cancel();
    expect(RoarVoice.cancel).toHaveBeenCalledTimes(1);
    resolveNative1();
    await expect(p1).resolves.toBeUndefined();
    expect(RoarVoice.cancel).toHaveBeenCalledTimes(2);

    RoarVoice.cancel.mockClear();
    let resolveNative2!: () => void;
    let onNative2!: () => void;
    const native2Entered = new Promise<void>((r) => { onNative2 = r; });
    RoarVoice.start.mockImplementationOnce(() => new Promise<void>((r) => { resolveNative2 = r; onNative2(); }));
    const p2 = rec.start();
    await native2Entered;
    await expect(rec.stop()).resolves.toBeNull();
    expect(RoarVoice.stop).not.toHaveBeenCalled();
    expect(RoarVoice.cancel).toHaveBeenCalledTimes(1);
    resolveNative2();
    await expect(p2).resolves.toBeUndefined();
    expect(RoarVoice.cancel).toHaveBeenCalledTimes(2);
  });

  it("does not let an earlier start()'s late continuation cancel a newer recording or undo a later cancel", async () => {
    // Case A: start #1 pending in native.start -> cancel -> start #2 succeeds -> start #1 resolves late.
    let resolveFirst!: () => void;
    let onFirstEntered!: () => void;
    const firstEntered = new Promise<void>((r) => { onFirstEntered = r; });
    RoarVoice.start
      .mockImplementationOnce(() => new Promise<void>((r) => { resolveFirst = r; onFirstEntered(); }))
      .mockResolvedValueOnce(undefined);
    const rec = createRecorder(() => "whisper", () => "hints");
    const p1 = rec.start();
    await firstEntered;
    rec.cancel();
    expect(RoarVoice.cancel).toHaveBeenCalledTimes(1);

    await rec.start();
    resolveFirst();
    await expect(p1).resolves.toBeUndefined();
    // Late continuation of start #1 must NOT cancel start #2's active recording.
    expect(RoarVoice.cancel).toHaveBeenCalledTimes(1);

    // Case B: start #1 superseded directly by start #2 -> cancel -> start #1's permission resolves late.
    RoarVoice.start.mockClear();
    RoarVoice.cancel.mockClear();
    let resolvePerm1!: (v: boolean) => void;
    const ask = jest.fn<Promise<boolean>, []>()
      .mockImplementationOnce(() => new Promise<boolean>((r) => { resolvePerm1 = r; }))
      .mockResolvedValueOnce(true);
    const rec2 = createRecorder(() => "whisper", () => "", { requestMicrophone: ask });
    const s1 = rec2.start();
    const s2 = rec2.start();
    await s2;
    expect(RoarVoice.start).toHaveBeenCalledTimes(1);
    rec2.cancel();
    resolvePerm1(true);
    await expect(s1).resolves.toBeUndefined();
    // Superseded start #1 must just resolve and must NOT call native start or undo the cancel.
    expect(RoarVoice.start).toHaveBeenCalledTimes(1);
  });

  it("records with registered custom models and applies defaultPostProcess spelling fixes for custom cohere and parakeet models only", async () => {
    registerModel({ id: "custom-cohere", family: "cohere", path: "/data/c.gguf" });
    registerModel({ id: "custom-whisper", family: "whisper", path: "/data/w.gguf" });
    registerModel({ id: "custom-parakeet", family: "parakeet", path: "/data/p.gguf" });

    const cohereRec = createRecorder(() => "custom-cohere", () => "AgentScreen.tsx, devbox");
    await cohereRec.start();
    expect(RoarVoice.start).toHaveBeenCalledWith("custom-cohere", "AgentScreen.tsx, devbox");
    RoarVoice.stop.mockResolvedValueOnce(heard("Open agent screen.tsx on Dev Box.", "custom-cohere", { processor: "GPU" }));
    expect(await cohereRec.stop()).toBe("Open AgentScreen.tsx on devbox.");

    const whisperRec = createRecorder(() => "custom-whisper", () => "AgentScreen.tsx, devbox");
    await whisperRec.start();
    expect(RoarVoice.start).toHaveBeenCalledWith("custom-whisper", "AgentScreen.tsx, devbox");
    RoarVoice.stop.mockResolvedValueOnce(heard("Open agent screen.tsx on Dev Box.", "custom-whisper", { processor: "GPU" }));
    expect(await whisperRec.stop()).toBe("Open agent screen.tsx on Dev Box.");

    // Direct defaultPostProcess call checks
    expect(defaultPostProcess("Open agent screen.tsx.", "AgentScreen.tsx", heard("Open agent screen.tsx.", "custom-cohere")))
      .toBe("Open AgentScreen.tsx.");
    expect(defaultPostProcess("Open agent screen.tsx.", "AgentScreen.tsx", heard("Open agent screen.tsx.", "custom-parakeet")))
      .toBe("Open AgentScreen.tsx.");
    expect(defaultPostProcess("Open agent screen.tsx.", "AgentScreen.tsx", heard("Open agent screen.tsx.", "custom-whisper")))
      .toBe("Open agent screen.tsx.");
  });
});
