import { setNativeModule } from "./native";
import { VoiceError } from "./recording";
import { RoarVoice, installRoarMock, modelOf, readyModel, uninstallRoarMock } from "./testing/mock";
import {
  chooseEngine,
  deleteModel,
  dictationLine,
  downloadModel,
  effectiveEngine,
  engineCanRun,
  fallbackEngineAfterDelete,
  gpuSupported,
  modelLine,
  modelState,
  offeredModels,
  recommendedModel,
  registerModel,
  registeredModels,
  setModelMirror,
  sizeLabel,
  unregisterModel,
  vulkanSupported,
} from "./models";

const HASH_A = "a".repeat(64);
const HASH_B = "b".repeat(64);

describe("models and engine selection", () => {
  beforeEach(() => {
    installRoarMock();
    jest.clearAllMocks();
    RoarVoice.npuSupported.mockReturnValue(false);
    RoarVoice.gpuSupported.mockReturnValue(true);
    RoarVoice.vulkanSupported.mockReturnValue(true);
  });

  afterAll(() => {
    uninstallRoarMock();
  });

  const base = { enabled: true, prefer: "whisper" as const };

  it("picks the chosen model, or null when voice input is off", () => {
    expect(chooseEngine(base)).toBe("whisper");
    expect(chooseEngine({ ...base, prefer: "cohere2b", npu: true })).toBe("cohere2b");
    expect(chooseEngine({ ...base, enabled: false })).toBeNull();
  });

  it("offers cohere2b only when NPU support is available and maps it to whisper otherwise", () => {
    expect(offeredModels(true)).toEqual(["whisper", "whisperSmall", "nano", "cohere2b"]);
    expect(offeredModels(false)).toEqual(["whisper", "whisperSmall", "nano"]);
    expect(effectiveEngine("cohere2b", false)).toBe("whisper");
    expect(effectiveEngine("cohere2b", true)).toBe("cohere2b");
    expect(chooseEngine({ ...base, prefer: "cohere2b", npu: false })).toBe("whisper");
    // Defaults npu to npuSupported() (false here), never assuming true.
    expect(chooseEngine({ ...base, prefer: "cohere2b" })).toBe("whisper");
    RoarVoice.npuSupported.mockReturnValue(true);
    expect(chooseEngine({ ...base, prefer: "cohere2b" })).toBe("cohere2b");
  });

  it("supports Whisper, Whisper Small, and Cohere Nano on every phone", () => {
    expect(chooseEngine({ ...base, prefer: "whisperSmall", npu: true })).toBe("whisperSmall");
    expect(chooseEngine({ ...base, prefer: "nano", npu: false })).toBe("nano");
    expect(engineCanRun("nano", { nano: readyModel("nano") } as any)).toBe(true);
    expect(engineCanRun("whisperSmall", { whisperSmall: modelOf("whisperSmall") } as any)).toBe(false);
    expect(engineCanRun("cohere2b", { cohere2b: readyModel("cohere2b"), whisper: modelOf("whisper") } as any, false)).toBe(false);
    expect(engineCanRun("cohere2b", { cohere2b: readyModel("cohere2b") } as any, true)).toBe(true);
  });

  it("recommends the best default model for hardware capabilities", () => {
    expect(recommendedModel({ npu: true, gpu: true })).toBe("whisper");
    expect(recommendedModel({ npu: true, gpu: false })).toBe("whisper");
    expect(recommendedModel({ npu: false, gpu: true })).toBe("nano");
    expect(recommendedModel({ npu: false, gpu: false })).toBe("nano");
    // Read from the phone: without an NPU, a usable GPU must not pick Whisper Turbo.
    RoarVoice.npuSupported.mockReturnValueOnce(false);
    expect(gpuSupported()).toBe(true);
    expect(recommendedModel()).toBe("nano");
    RoarVoice.npuSupported.mockReturnValueOnce(true);
    expect(recommendedModel()).toBe("whisper");
  });

  it("reports vulkanSupported and gpuSupported safely with and without native module", () => {
    expect(vulkanSupported()).toBe(true);
    expect(gpuSupported()).toBe(true);
    RoarVoice.vulkanSupported.mockReturnValueOnce(false);
    expect(vulkanSupported()).toBe(false);
    RoarVoice.vulkanSupported.mockImplementationOnce(() => { throw new Error("boom"); });
    expect(vulkanSupported()).toBe(false);

    setNativeModule(null);
    expect(vulkanSupported()).toBe(false);
    expect(gpuSupported()).toBe(false);
  });

  it("chooses fallback engine after deletion", () => {
    const bothReady = { whisper: readyModel("whisper"), nano: readyModel("nano") } as any;
    expect(fallbackEngineAfterDelete(["nano"], bothReady, ["whisper", "nano"])).toBe("whisper");
    expect(fallbackEngineAfterDelete(["whisper", "nano"], bothReady, ["whisper", "nano"])).toBeNull();
  });

  it("formats dictation summaries, sizes, and status lines", () => {
    expect(dictationLine({ model: "whisper", audioMs: 11_000, ms: 1_020, waitMs: 3, processor: "CPU" }))
      .toBe("Whisper on CPU: 11 s of speech in 1.0 s");
    expect(dictationLine({ model: "whisper", audioMs: 2_960, ms: 3_080, waitMs: 2_240, processor: "GPU" }))
      .toBe("Whisper on GPU: 3.0 s of speech in 3.1 s, after 2.2 s loading the model");
    expect(dictationLine({ model: "whisper", audioMs: 11_000, ms: 1_126, waitMs: 0, fellBack: false, processor: "NPU" }))
      .toBe("Whisper on NPU: 11 s of speech in 1.1 s");
    expect(dictationLine({ model: "whisper", audioMs: 11_000, ms: 3_200, waitMs: 0, fellBack: true, processor: "GPU" }))
      .toBe("Whisper (NPU fell back) on GPU: 11 s of speech in 3.2 s");
    expect(dictationLine({ model: "cohere2b", audioMs: 11_000, ms: 1_035, waitMs: 0, fellBack: false, processor: "NPU" }))
      .toBe("Cohere 2B on NPU: 11 s of speech in 1.0 s");
    expect(dictationLine({ model: "cohere2b", audioMs: 11_000, ms: 3_200, waitMs: 0, fellBack: true, processor: "CPU" }))
      .toBe("Cohere 2B (NPU fell back) on CPU: 11 s of speech in 3.2 s");
    expect([sizeLabel(8_321_920), sizeLabel(619_628_096), sizeLabel(1_625_935_488), sizeLabel(0)])
      .toEqual(["8.3 MB", "620 MB", "1.6 GB", "0 MB"]);
    expect(modelLine(readyModel("whisper"))).toBe("Ready · 886 MB");
    expect(modelLine(modelOf("cohere2b"))).toBe("Not downloaded · 2.4 GB");
    expect(modelLine(modelOf("nano", { status: "downloading", percent: 42, bytes: 220_000_000 })))
      .toBe("Downloading 42% · 220 MB of 528 MB");
    expect(modelLine(modelOf("whisper", { status: "failed", problem: "space", bytes: 100_000_000 })))
      .toBe("Download stopped: not enough space · 100 MB of 886 MB");
  });
});

describe("custom model registration, mirrors, and downloadModel", () => {
  beforeEach(() => {
    installRoarMock();
    jest.clearAllMocks();
  });

  afterAll(() => {
    uninstallRoarMock();
  });

  it("registers path and url models with defaults, tracks registeredModels, and uses registered name in dictationLine", async () => {
    const pathState = registerModel({
      id: "custom-cohere",
      family: "cohere",
      path: "/data/user/0/app/files/cohere.gguf",
      name: "Medical Cohere",
    });
    expect(pathState).toMatchObject({ model: "custom-cohere", status: "ready", percent: 100 });
    expect(modelState("custom-cohere")).toMatchObject({ model: "custom-cohere", status: "ready" });

    const urlState = registerModel({
      id: "custom-whisper",
      family: "whisper",
      url: "https://models.example.com/custom-whisper.gguf",
      sha256: HASH_A,
      size: 400_000_000,
    });
    expect(urlState).toMatchObject({ model: "custom-whisper", status: "absent", size: 400_000_000 });

    const list = registeredModels();
    expect(list).toEqual([
      {
        id: "custom-cohere",
        family: "cohere",
        path: "/data/user/0/app/files/cohere.gguf",
        name: "Medical Cohere",
        hints: true,
        strict: true,
        npu: true,
        gpu: "vulkan",
      },
      {
        id: "custom-whisper",
        family: "whisper",
        url: "https://models.example.com/custom-whisper.gguf",
        sha256: HASH_A,
        size: 400_000_000,
        name: "custom-whisper",
        hints: true,
        strict: false,
        npu: true,
        gpu: "vulkan",
      },
    ]);
    // Mutating returned array does not affect internal registry.
    list.pop();
    expect(registeredModels()).toHaveLength(2);

    // dictationLine uses registered name, or falls back to id when unregistered.
    expect(dictationLine({ model: "custom-cohere", audioMs: 5_000, ms: 800, waitMs: 0, processor: "GPU" }))
      .toBe("Medical Cohere on GPU: 5.0 s of speech in 0.8 s");
    expect(dictationLine({ model: "custom-whisper", audioMs: 5_000, ms: 800, waitMs: 0, processor: "CPU" }))
      .toBe("custom-whisper on CPU: 5.0 s of speech in 0.8 s");

    // Re-registering with identical settings is an idempotent no-op.
    const again = registerModel({
      id: "custom-cohere",
      family: "cohere",
      path: "/data/user/0/app/files/cohere.gguf",
      name: "Medical Cohere",
    });
    expect(again).toEqual(pathState);
    expect(registeredModels()).toHaveLength(2);

    // deleteModel rejects with badModel on caller-owned path models, succeeds on url models.
    await expect(deleteModel("custom-cohere")).rejects.toMatchObject({ code: "badModel" });
    await expect(deleteModel("custom-whisper")).resolves.toBeUndefined();

    // unregisterModel removes it from the registry; dictationLine then falls back to the raw id.
    await unregisterModel("custom-cohere");
    expect(registeredModels().map((m) => m.id)).toEqual(["custom-whisper"]);
    expect(dictationLine({ model: "custom-cohere", audioMs: 5_000, ms: 800, waitMs: 0, processor: "GPU" }))
      .toBe("custom-cohere on GPU: 5.0 s of speech in 0.8 s");
  });

  it("propagates native registration and mirror errors as VoiceError with native codes", async () => {
    registerModel({ id: "m1", family: "whisper", path: "/data/m1.gguf" });

    // Catalog ID collision -> duplicateModel
    expect(() => registerModel({ id: "whisper", family: "whisper", path: "/data/w.gguf" }))
      .toThrow(VoiceError);
    try {
      registerModel({ id: "whisper", family: "whisper", path: "/data/w.gguf" });
    } catch (e) {
      expect(e).toBeInstanceOf(VoiceError);
      expect((e as VoiceError).code).toBe("duplicateModel");
    }

    // Re-registering same id with different settings -> duplicateModel, registry preserved
    try {
      registerModel({ id: "m1", family: "cohere", path: "/data/other.gguf" });
      fail("expected duplicateModel");
    } catch (e) {
      expect(e).toBeInstanceOf(VoiceError);
      expect((e as VoiceError).code).toBe("duplicateModel");
    }
    expect(registeredModels()).toHaveLength(1);
    expect(registeredModels()[0].family).toBe("whisper");

    // Bad id -> badModel
    try {
      registerModel({ id: "123-bad", family: "whisper", path: "/data/x.gguf" });
      fail("expected badModel");
    } catch (e) {
      expect(e).toBeInstanceOf(VoiceError);
      expect((e as VoiceError).code).toBe("badModel");
    }

    // Bad URL (http, non-default port, credentials) -> badUrl
    for (const badUrl of [
      "http://models.example.com/m.gguf",
      "https://models.example.com:8443/m.gguf",
      "https://user:pass@models.example.com/m.gguf",
    ]) {
      try {
        registerModel({ id: "bad-url-model", family: "whisper", url: badUrl, sha256: HASH_A });
        fail(`expected badUrl for ${badUrl}`);
      } catch (e) {
        expect(e).toBeInstanceOf(VoiceError);
        expect((e as VoiceError).code).toBe("badUrl");
      }
      try {
        setModelMirror("whisper", badUrl);
        fail(`expected badUrl mirror for ${badUrl}`);
      } catch (e) {
        expect(e).toBeInstanceOf(VoiceError);
        expect((e as VoiceError).code).toBe("badUrl");
      }
    }

    // Valid mirror and clearing mirror
    setModelMirror("whisper", "https://mirror.example.com/whisper.gguf");
    expect(RoarVoice.setModelMirror).toHaveBeenCalledWith("whisper", "https://mirror.example.com/whisper.gguf");
    setModelMirror("whisper", null);
    expect(RoarVoice.setModelMirror).toHaveBeenCalledWith("whisper", null);

    // Unknown model mirror -> noModel; local path model mirror -> badModel
    try {
      setModelMirror("does-not-exist", "https://mirror.example.com/x.gguf");
      fail("expected noModel");
    } catch (e) {
      expect(e).toBeInstanceOf(VoiceError);
      expect((e as VoiceError).code).toBe("noModel");
    }
    try {
      setModelMirror("m1", "https://mirror.example.com/m1.gguf");
      fail("expected badModel");
    } catch (e) {
      expect(e).toBeInstanceOf(VoiceError);
      expect((e as VoiceError).code).toBe("badModel");
    }

    // Unregistering catalog model -> badModel
    await expect(unregisterModel("whisper")).rejects.toMatchObject({ code: "badModel" });
  });

  it("throws noContext when native module is absent for registration, mirrors, unregister, and options download", async () => {
    setNativeModule(null);

    try {
      registerModel({ id: "m1", family: "whisper", path: "/data/m1.gguf" });
      fail("expected noContext");
    } catch (e) {
      expect(e).toBeInstanceOf(VoiceError);
      expect((e as VoiceError).code).toBe("noContext");
    }

    try {
      setModelMirror("whisper", "https://mirror.example.com/w.gguf");
      fail("expected noContext");
    } catch (e) {
      expect(e).toBeInstanceOf(VoiceError);
      expect((e as VoiceError).code).toBe("noContext");
    }

    await expect(unregisterModel("m1")).rejects.toMatchObject({ code: "noContext" });

    // Old boolean/omitted downloadModel remains a silent no-op without native module.
    expect(() => downloadModel("whisper")).not.toThrow();
    expect(() => downloadModel("whisper", true)).not.toThrow();

    // Options form throws noContext without native module.
    try {
      downloadModel("whisper", { mobileData: true });
      fail("expected noContext");
    } catch (e) {
      expect(e).toBeInstanceOf(VoiceError);
      expect((e as VoiceError).code).toBe("noContext");
    }
  });

  it("supports both legacy boolean and new options forms of downloadModel", () => {
    registerModel({
      id: "remote-1",
      family: "cohere",
      url: "https://models.example.com/r1.gguf",
      sha256: HASH_A,
    });

    // Legacy boolean form passes (model, mobileData) and swallows errors silently.
    downloadModel("whisper");
    expect(RoarVoice.downloadModel).toHaveBeenLastCalledWith("whisper", false);
    downloadModel("whisper", true);
    expect(RoarVoice.downloadModel).toHaveBeenLastCalledWith("whisper", true);
    expect(() => downloadModel("unknown-id", false)).not.toThrow();

    // Options form forwards (model, mobileData, url, sha256) and surfaces errors as VoiceError.
    downloadModel("remote-1", {
      mobileData: true,
      url: "https://cdn.example.com/r1.gguf",
      sha256: HASH_A,
    });
    expect(RoarVoice.downloadModel).toHaveBeenLastCalledWith(
      "remote-1",
      true,
      "https://cdn.example.com/r1.gguf",
      HASH_A,
    );

    // Mismatched sha256 -> VoiceError("badModel")
    try {
      downloadModel("remote-1", { sha256: HASH_B });
      fail("expected badModel");
    } catch (e) {
      expect(e).toBeInstanceOf(VoiceError);
      expect((e as VoiceError).code).toBe("badModel");
    }

    // Bad URL in options -> VoiceError("badUrl")
    try {
      downloadModel("whisper", { url: "http://insecure.example.com/w.gguf" });
      fail("expected badUrl");
    } catch (e) {
      expect(e).toBeInstanceOf(VoiceError);
      expect((e as VoiceError).code).toBe("badUrl");
    }
  });
});
