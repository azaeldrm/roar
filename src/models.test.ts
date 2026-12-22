import { RoarVoice, installRoarMock, modelOf, readyModel, uninstallRoarMock } from "./testing/mock";
import {
  chooseEngine,
  dictationLine,
  effectiveEngine,
  engineCanRun,
  fallbackEngineAfterDelete,
  modelLine,
  offeredModels,
  recommendedModel,
  sizeLabel,
} from "./models";

describe("models and engine selection", () => {
  beforeEach(() => {
    installRoarMock();
    jest.clearAllMocks();
    RoarVoice.npuSupported.mockReturnValue(false);
    RoarVoice.gpuSupported.mockReturnValue(true);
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
    expect(recommendedModel({ npu: false, gpu: true })).toBe("whisper");
    expect(recommendedModel({ npu: false, gpu: false })).toBe("nano");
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
