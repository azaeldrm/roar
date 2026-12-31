// Compile-time type tests ensuring existing v0.1 consumer code compiles unchanged and new v0.2 types enforce
// their invariants (`ModelId` stays closed, `CustomModel` requires exactly one of `path` or `url`+`sha256`,
// generic defaults preserve old types while allowing custom IDs to flow through).
import type {
  AnyModelId,
  CustomModel,
  CustomModelId,
  DictationStatus,
  DownloadOptions,
  Heard,
  LastDictation,
  LoadOptions,
  ModelFamily,
  ModelId,
  ModelState,
  Recording,
  RecordingOptions,
  RegisteredModel,
  RoarDictation,
  TranscriptEvent,
  UseRoarDictationOptions,
  VoiceErrorCode,
} from "./index";
import {
  VoiceError,
  createRecorder,
  defaultPostProcess,
  dictationLine,
  downloadModel,
  modelLine,
  modelState,
  registerModel,
  setModelMirror,
  unregisterModel,
  useModelStates,
  useRoarDictation,
  useVoiceEngine,
} from "./index";
import { installRoarMock, uninstallRoarMock } from "./testing/mock";

type AssertEqual<A, B> =
  (<T>() => T extends A ? 1 : 2) extends (<T>() => T extends B ? 1 : 2) ? true : false;
type AssertTrue<T extends true> = T;

// 1. Existing v0.1 consumer types stay exact and backward-compatible.
type _ModelIdClosed = AssertTrue<AssertEqual<ModelId, "whisper" | "whisperSmall" | "nano" | "cohere2b" | "parakeetUltra" | "parakeet110m">>;
type _HeardDefaultModel = AssertTrue<AssertEqual<Heard["model"], ModelId>>;
type _ModelStateDefaultModel = AssertTrue<AssertEqual<ModelState["model"], ModelId>>;
type _LastDictationDefaultModel = AssertTrue<AssertEqual<LastDictation["model"], ModelId>>;

function _legacyConsumerCode(
  states: Record<ModelId, ModelState> | null,
  heardItem: Heard,
  stateItem: ModelState,
  last: LastDictation,
) {
  const byId: Record<ModelId, number> = {
    whisper: 1,
    whisperSmall: 2,
    nano: 3,
    cohere2b: 4,
    parakeetUltra: 5,
    parakeet110m: 6,
  };
  const idFromHeard: ModelId = heardItem.model;
  const idFromState: ModelId = stateItem.model;
  const idFromLast: ModelId = last.model;

  const opts: RecordingOptions = {
    onHeard: (h: Heard) => {
      const m: ModelId = h.model;
      void m;
    },
    postProcess: (said: string, hints: string, h: Heard) => defaultPostProcess(said, hints, h),
  };

  const rec: Recording = createRecorder(() => "whisper", () => "hints", opts);
  const recDynamic: Recording = createRecorder((): ModelId => idFromHeard, () => "", opts);
  const hookStates: Record<ModelId, ModelState> | null = useModelStates({ allowMobileData: false });
  const hookEngine: ModelId | null = useVoiceEngine({ enabled: true, prefer: "whisper" });
  const ms: ModelState | null = modelState("whisper");
  downloadModel("whisper");
  downloadModel("whisper", true);
  const line1: string = dictationLine(last);
  const line2: string = modelLine(stateItem);

  void [byId, idFromState, idFromLast, rec, recDynamic, hookStates, hookEngine, ms, states, line1, line2];
}

// 2. ModelId must NOT widen to string/AnyModelId.
function _modelIdCannotAcceptArbitraryString(anyId: AnyModelId, customId: CustomModelId) {
  // @ts-expect-error AnyModelId is wider than closed ModelId
  const bad1: ModelId = anyId;
  // @ts-expect-error CustomModelId is not assignable to closed ModelId
  const bad2: ModelId = customId;
  // @ts-expect-error arbitrary literal is not a catalog ModelId
  const bad3: ModelId = "my-custom";
  void [bad1, bad2, bad3];
}

// 3. CustomModel discriminated union: exactly one of `path` or `url` + `sha256`.
const _validPathModel: CustomModel = {
  id: "local-whisper",
  family: "whisper",
  path: "/data/local/model.gguf",
};

const _validPathWithHash: CustomModel = {
  id: "local-cohere",
  family: "cohere",
  path: "/data/local/cohere.gguf",
  sha256: "a".repeat(64),
  name: "Local Cohere",
  hints: true,
  strict: true,
  npu: false,
  gpu: "vulkan",
};

const _validUrlModel: CustomModel = {
  id: "remote-cohere",
  family: "cohere",
  url: "https://models.example.com/cohere.gguf",
  sha256: "b".repeat(64),
  size: 123_456,
  gpu: "opencl",
};

const _validParakeetModel: CustomModel = {
  id: "local-parakeet",
  family: "parakeet",
  path: "/data/local/parakeet.gguf",
};

// @ts-expect-error neither path nor url provided
const _missingSource: CustomModel = {
  id: "broken-1",
  family: "whisper",
};

// @ts-expect-error url without required sha256
const _urlWithoutSha: CustomModel = {
  id: "broken-2",
  family: "whisper",
  url: "https://models.example.com/w.gguf",
};

// @ts-expect-error both path and url provided
const _bothPathAndUrl: CustomModel = {
  id: "broken-3",
  family: "whisper",
  path: "/data/w.gguf",
  url: "https://models.example.com/w.gguf",
  sha256: "c".repeat(64),
};

// @ts-expect-error size is not allowed on path models
const _pathWithSize: CustomModel = {
  id: "broken-4",
  family: "whisper",
  path: "/data/w.gguf",
  size: 1000,
};

// @ts-expect-error only "whisper" | "cohere" | "parakeet" are valid families
const _badFamily: ModelFamily = "llama";

// 4. Generic flow-through for custom IDs, DownloadOptions, VoiceErrorCode, and useRoarDictation.
function _newApiUsage() {
  const s1: ModelState<"my-cohere"> = registerModel({
    id: "my-cohere",
    family: "cohere",
    path: "/data/my-cohere.gguf",
  });
  const s2: ModelState<AnyModelId> = s1;
  const dlOpts: DownloadOptions = {
    mobileData: true,
    url: "https://mirror.example.com/model.gguf",
    sha256: "d".repeat(64),
  };
  downloadModel("my-cohere", dlOpts);
  downloadModel("whisper", { mobileData: false });
  setModelMirror("whisper", "https://mirror.example.com/whisper.gguf");
  setModelMirror("my-cohere", null);
  void unregisterModel("my-cohere");

  const customRec: Recording = createRecorder(
    () => "my-cohere" as const,
    () => "hints",
    {
      onHeard(h) {
        const id: "my-cohere" = h.model;
        void id;
      },
      postProcess: defaultPostProcess,
    },
  );

  const anyOpts: RecordingOptions<AnyModelId> = {
    onHeard(h: Heard<AnyModelId>) {
      dictationLine(h);
    },
  };
  const anyRec: Recording = createRecorder((): AnyModelId => "my-cohere", () => "", anyOpts);

  const dictCatalog: RoarDictation<"whisper"> = useRoarDictation({
    model: "whisper",
    hints: "Roar",
  });
  const dictCustom: RoarDictation<"my-cohere"> = useRoarDictation({
    model: "my-cohere",
    hints: () => "dynamic",
    onHeard(h) {
      const id: "my-cohere" = h.model;
      void id;
    },
  });
  const dictOpts: UseRoarDictationOptions<AnyModelId> = {
    model: "my-cohere",
    hints: "abc",
    live: true,
  };
  const statusCheck: DictationStatus = dictCustom.status;
  const committedCheck: string = dictCustom.committed;
  const partialCheck: string = dictCustom.partial;
  const liveRec: Recording = createRecorder(() => "whisper", () => "", { live: true });
  const offTranscript: () => void = liveRec.onTranscript((t: TranscriptEvent) => {
    const c: string = t.committed;
    const p: string = t.partial;
    void [c, p];
  });
  void [committedCheck, partialCheck, offTranscript];

  const newErr1 = new VoiceError("badModel", "bad");
  const newErr2 = new VoiceError("duplicateModel", "dup");
  const newErr3 = new VoiceError("badUrl", "url");
  const errCode: VoiceErrorCode = newErr1.code;
  // @ts-expect-error invalid VoiceErrorCode
  const badErr = new VoiceError("notACode", "nope");

  const reg: RegisteredModel | undefined = undefined;
  void [
    _legacyConsumerCode,
    _modelIdCannotAcceptArbitraryString,
    _validPathModel,
    _validPathWithHash,
    _validUrlModel,
    _missingSource,
    _urlWithoutSha,
    _bothPathAndUrl,
    _pathWithSize,
    _badFamily,
    s2,
    customRec,
    anyRec,
    dictCatalog,
    dictOpts,
    statusCheck,
    newErr2,
    newErr3,
    errCode,
    badErr,
    reg,
  ];
}

void _newApiUsage;

describe("type-level compatibility checks", () => {
  it("compiled all v0.1 backward-compatibility and v0.2 generic/custom-model assertions cleanly", () => {
    expect(typeof registerModel).toBe("function");
    expect(typeof useRoarDictation).toBe("function");
  });

  it("validates skipRoutes on mock load options and forwards accepted values", async () => {
    const mock = installRoarMock();
    try {
      const opts: LoadOptions = { route: "AUTO", skipRoutes: ["GPU"] };
      await mock.load("whisper", opts);
      expect(mock.currentRoute()).toBe("CPU");
      expect(mock.load.mock.calls.at(-1)?.[1]).toEqual(opts);

      // Fixed route ignores skipRoutes (including all three concrete routes).
      await mock.load("whisper", { route: "CPU", skipRoutes: ["NPU", "GPU", "CPU"] });
      expect(mock.currentRoute()).toBe("CPU");

      // AUTO in skipRoutes is rejected with invalidUse.
      await expect(
        mock.load("whisper", { route: "AUTO", skipRoutes: ["AUTO"] }),
      ).rejects.toMatchObject({ code: "invalidUse" });

      // All three concrete routes skipped under AUTO is rejected with invalidUse.
      await expect(
        mock.load("whisper", { route: "AUTO", skipRoutes: ["NPU", "GPU", "CPU"] }),
      ).rejects.toMatchObject({ code: "invalidUse" });

      // Unknown route name is rejected with invalidUse.
      await expect(
        mock.load("whisper", { route: "AUTO", skipRoutes: ["OPENCL" as unknown as "GPU"] }),
      ).rejects.toMatchObject({ code: "invalidUse" });
    } finally {
      uninstallRoarMock();
    }
  });
});
