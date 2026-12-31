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
  it("preserves nested parentheses, honors custom internal/failed lines, and rejects prototype keys", () => {
    expect(toVoiceError(Object.assign(new Error("Transcription failed (foo(bar))"), { code: "internal" })).message)
      .toBe("Transcription failed (foo(bar)). Try again.");
    expect(toVoiceError(Object.assign(new Error("Transcription failed (oom)"), { code: "internal" }), { internal: "Custom failure." }).message)
      .toBe("Custom failure.");
    expect(toVoiceError(Object.assign(new Error("Transcription failed (oom)"), { code: "failed" }), { failed: "Custom store failure." }).message)
      .toBe("Custom store failure.");
    expect(toVoiceError(Object.assign(new Error("weird"), { code: "toString" })).code).toBe("internal");
    expect(toVoiceError(Object.assign(new Error("weird"), { code: "toString" })).message).toContain("toString: weird");
  });

  it("maps Draft 7 ErrorKind camelCase codes and model store codes", () => {
    for (const code of [
      "invalidUse",
      "outOfMemory",
      "modelInvalid",
      "hardwareFailed",
      "npuBusy",
      "engineBusy",
      "cancelled",
      "timeout",
      "input",
      "inputTooLong",
      "permission",
    ] as const) {
      expect(toVoiceError({ code })).toMatchObject({ code, message: VOICE_LINES[code] });
    }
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
    await expect(rec.stop()).rejects.toMatchObject({ code: "input" });
    expect(onHeard).toHaveBeenCalledTimes(1);
    expect(onHeard.mock.calls[0][0]).toMatchObject({ model: "whisper", audioMs: 11_000, ms: 1_020, processor: "GPU" });

    // Application exception in onHeard must propagate untouched (not disguised as VoiceError("failed"))
    const appBug = new TypeError("app store crash");
    onHeard.mockImplementationOnce(() => { throw appBug; });
    await expect(rec.stop()).rejects.toBe(appBug);
  });

  it("preserves diagnostic details on failure and returns null when cancelled", async () => {
    RoarVoice.stop
      .mockRejectedValueOnce(Object.assign(new Error("Transcription failed (out of memory)"), { code: "internal" }))
      .mockRejectedValueOnce(Object.assign(new Error("boom"), { code: "ERR_UNEXPECTED" }))
      .mockRejectedValueOnce(Object.assign(new Error("cancelled"), { code: "cancelled" }))
      .mockResolvedValueOnce(null);
    const rec = createRecorder(() => "whisper", () => "");
    await expect(rec.stop()).rejects.toMatchObject({ code: "internal", message: "Transcription failed (out of memory). Try again." });
    await expect(rec.stop()).rejects.toMatchObject({ code: "internal", message: "Transcription failed (ERR_UNEXPECTED: boom). Try again." });
    expect(await rec.stop()).toBeNull();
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

describe("createRecorder live transcript", () => {
  beforeEach(() => {
    installRoarMock();
    jest.clearAllMocks();
    clearListeners();
    (PermissionsAndroid.check as jest.Mock).mockResolvedValue(true);
    (PermissionsAndroid.request as jest.Mock).mockResolvedValue("granted");
    RoarVoice.modelState.mockImplementation(withReady("whisper", "cohere2b", "nano", "parakeetUltra"));
  });

  afterAll(() => {
    uninstallRoarMock();
  });

  it("never passes live or subscribes to onTranscript when live is off", async () => {
    const rec = createRecorder(() => "whisper", () => "hints");
    const fn = jest.fn();
    const off = rec.onTranscript(fn);
    await rec.start();
    expect(RoarVoice.start).toHaveBeenCalledWith("whisper", "hints");
    expect(RoarVoice.start.mock.calls[0]).toHaveLength(2);
    expect(RoarVoice.addListener).not.toHaveBeenCalledWith("onTranscript", expect.anything());
    emit("onTranscript", { committed: "ignored", partial: " guess" });
    expect(fn).not.toHaveBeenCalled();
    RoarVoice.stop.mockResolvedValueOnce(heard("done", "whisper"));
    expect(await rec.stop()).toBe("done");
    expect(fn).not.toHaveBeenCalled();
    off();
  });

  it("spells live text and holds back committed words that may be the start of a hinted name", async () => {
    let hints = "AgentScreen.tsx";
    const seen: Array<{ committed: string; partial: string }> = [];
    const rec = createRecorder(() => "cohere2b", () => hints, { live: true });
    const off = rec.onTranscript((t) => seen.push(t));

    await rec.start();
    expect(RoarVoice.start).toHaveBeenCalledWith("cohere2b", "AgentScreen.tsx", true);

    // First guess: partial spelled separately
    emit("onTranscript", { committed: "", partial: "Open agent screen.tsx" });
    // First committed piece + next partial starting with ". "
    emit("onTranscript", { committed: "Open agent screen.tsx", partial: ". Check agent screen.tsx" });
    // Half a name is locked: it stays in the guess until the rest of the name is locked too
    emit("onTranscript", { committed: "Open agent screen.tsx. Check agent", partial: " screen.tsx" });
    emit("onTranscript", { committed: "Open agent screen.tsx. Check agent screen.tsx", partial: "" });
    // Duplicate unchanged event is not emitted twice
    emit("onTranscript", { committed: "Open agent screen.tsx. Check agent screen.tsx", partial: "" });

    // Hints change before stop: tail committed after stop uses stop hints
    hints = "AgentScreen.tsx, devbox";
    RoarVoice.stop.mockImplementationOnce(async () => {
      emit("onTranscript", {
        committed: "Open agent screen.tsx. Check agent screen.tsx on dev box",
        partial: " now",
      });
      return heard("Open agent screen.tsx. Check agent screen.tsx on dev box now.", "cohere2b");
    });

    const finalText = await rec.stop();
    expect(RoarVoice.stop).toHaveBeenCalledWith("AgentScreen.tsx, devbox");
    expect(finalText).toBe("Open AgentScreen.tsx. Check AgentScreen.tsx on devbox now.");

    expect(seen).toEqual([
      { committed: "", partial: "Open AgentScreen.tsx" },
      { committed: "Open AgentScreen.tsx", partial: ". Check AgentScreen.tsx" },
      { committed: "Open AgentScreen.tsx. Check", partial: " AgentScreen.tsx" },
      { committed: "Open AgentScreen.tsx. Check AgentScreen.tsx", partial: "" },
      { committed: "Open AgentScreen.tsx. Check AgentScreen.tsx on devbox", partial: " now" },
      { committed: "Open AgentScreen.tsx. Check AgentScreen.tsx on devbox now.", partial: "" },
    ]);

    // Every committed value strictly extends the previous one
    for (let i = 1; i < seen.length; i++) {
      expect(seen[i].committed.startsWith(seen[i - 1].committed)).toBe(true);
    }
    expect(seen[seen.length - 1]).toEqual({ committed: finalText, partial: "" });

    off();
  });

  it("gives a held-back word at the end and leaves text in another language alone", async () => {
    const seen: Array<{ committed: string; partial: string }> = [];
    const rec = createRecorder(() => "nano", () => "AgentScreen.tsx, todoapp", { live: true });
    rec.onTranscript((t) => seen.push(t));
    await rec.start();
    emit("onTranscript", { committed: "Ask the agent", partial: "" });
    expect(seen).toEqual([{ committed: "Ask the", partial: " agent" }]);
    RoarVoice.stop.mockResolvedValueOnce(heard("Ask the agent.", "nano"));
    expect(await rec.stop()).toBe("Ask the agent.");

    seen.length = 0;
    await rec.start();
    emit("onTranscript", { committed: "Quiero que revises", partial: " eso" });
    emit("onTranscript", { committed: "Quiero que revises todo app", partial: " ahora mismo" });
    RoarVoice.stop.mockResolvedValueOnce(heard("Quiero que revises todo app ahora mismo.", "nano"));
    expect(await rec.stop()).toBe("Quiero que revises todo app ahora mismo.");
    for (let i = 1; i < seen.length; i++) expect(seen[i].committed.startsWith(seen[i - 1].committed)).toBe(true);
  });

  it("does not emit a redundant final event when stop() matches the last committed text", async () => {
    const seen: Array<{ committed: string; partial: string }> = [];
    const rec = createRecorder(() => "whisper", () => "", { live: true });
    rec.onTranscript((t) => seen.push(t));

    await rec.start();
    emit("onTranscript", { committed: "Hello world.", partial: "" });
    RoarVoice.stop.mockResolvedValueOnce(heard("Hello world.", "whisper"));
    expect(await rec.stop()).toBe("Hello world.");
    expect(seen).toEqual([{ committed: "Hello world.", partial: "" }]);
  });

  it("keeps live text raw with custom postProcess and returns postProcess(whole) at stop()", async () => {
    const seen: Array<{ committed: string; partial: string }> = [];
    const postProcess = jest.fn((said: string, _hints: string) => said.toUpperCase());
    const rec = createRecorder(() => "cohere2b", () => "AgentScreen.tsx", { live: true, postProcess });
    rec.onTranscript((t) => seen.push(t));

    await rec.start();
    emit("onTranscript", { committed: "open agent screen.tsx", partial: " now" });
    RoarVoice.stop.mockResolvedValueOnce(heard("open agent screen.tsx now", "cohere2b"));
    const result = await rec.stop();
    expect(postProcess).toHaveBeenCalledWith(
      "open agent screen.tsx now",
      "AgentScreen.tsx",
      expect.objectContaining({ model: "cohere2b" }),
    );
    expect(result).toBe("OPEN AGENT SCREEN.TSX NOW");
    expect(seen).toEqual([
      { committed: "open agent screen.tsx", partial: " now" },
      { committed: "OPEN AGENT SCREEN.TSX NOW", partial: "" },
    ]);
  });

  it("ignores events before native start resolves, after cancel, after replacement, and resets state on every start", async () => {
    const seen: Array<{ committed: string; partial: string }> = [];
    const rec = createRecorder(() => "whisper", () => "", { live: true });
    rec.onTranscript((t) => seen.push(t));

    let resolveStart1!: () => void;
    let enteredStart1!: () => void;
    const start1Entered = new Promise<void>((r) => { enteredStart1 = r; });
    RoarVoice.start.mockImplementationOnce(() => new Promise<void>((r) => {
      resolveStart1 = r;
      enteredStart1();
    }));

    const p1 = rec.start();
    await start1Entered;
    // Before native start resolves: must be ignored
    emit("onTranscript", { committed: "stale before start", partial: "" });
    expect(seen).toEqual([]);

    resolveStart1();
    await p1;
    emit("onTranscript", { committed: "first", partial: " guess" });
    expect(seen).toEqual([{ committed: "first", partial: " guess" }]);

    // Cancel suppresses any late events
    rec.cancel();
    emit("onTranscript", { committed: "first late", partial: "" });
    expect(seen).toEqual([{ committed: "first", partial: " guess" }]);

    // Starting again resets raw/committed/partial state
    await rec.start();
    emit("onTranscript", { committed: "second", partial: "" });
    RoarVoice.stop.mockResolvedValueOnce(heard("second", "whisper"));
    expect(await rec.stop()).toBe("second");
    expect(seen).toEqual([
      { committed: "first", partial: " guess" },
      { committed: "second", partial: "" },
    ]);

    // Replacing a pending start ignores the old start's events
    seen.length = 0;
    let resolveOld!: () => void;
    let enteredOld!: () => void;
    const oldEntered = new Promise<void>((r) => { enteredOld = r; });
    RoarVoice.start
      .mockImplementationOnce(() => new Promise<void>((r) => { resolveOld = r; enteredOld(); }))
      .mockResolvedValueOnce(undefined);
    const oldStart = rec.start();
    await oldEntered;
    const newStart = rec.start();
    await newStart;
    resolveOld();
    await oldStart;
    emit("onTranscript", { committed: "fresh", partial: "" });
    expect(seen).toEqual([{ committed: "fresh", partial: "" }]);
    rec.cancel();
  });

  it("degrades to normal dictation on older native builds without onTranscript or 3-arg start", async () => {
    RoarVoice.addListener.mockImplementationOnce((event: string, _fn: any) => {
      if (event === "onTranscript") throw new Error("Unknown event: onTranscript");
      return { remove: () => {} };
    });
    RoarVoice.start
      .mockRejectedValueOnce(new Error("Received 3 arguments, but 2 was expected"))
      .mockResolvedValueOnce(undefined);

    const seen: Array<{ committed: string; partial: string }> = [];
    const rec = createRecorder(() => "cohere2b", () => "AgentScreen.tsx", { live: true });
    rec.onTranscript((t) => seen.push(t));

    await rec.start();
    expect(RoarVoice.start).toHaveBeenNthCalledWith(1, "cohere2b", "AgentScreen.tsx", true);
    expect(RoarVoice.start).toHaveBeenNthCalledWith(2, "cohere2b", "AgentScreen.tsx");

    RoarVoice.stop.mockResolvedValueOnce(heard("Open agent screen.tsx.", "cohere2b"));
    expect(await rec.stop()).toBe("Open AgentScreen.tsx.");
    expect(seen).toEqual([{ committed: "Open AgentScreen.tsx.", partial: "" }]);
  });

  it("keeps mock default stop() consistent with emitted onTranscript updates", async () => {
    const seen: Array<{ committed: string; partial: string }> = [];
    const rec = createRecorder(() => "whisper", () => "", { live: true });
    rec.onTranscript((t) => seen.push(t));

    await rec.start();
    emit("onTranscript", { committed: "Hello", partial: " world" });
    const result = await rec.stop();
    expect(result).toBe("Hello world");
    expect(seen).toEqual([
      { committed: "Hello", partial: " world" },
      { committed: "Hello world", partial: "" },
    ]);
  });
});
