export {
  RoarVoice,
  getNative,
  requireNative,
  setNativeModule,
  type AnyModelId,
  type CustomModel,
  type CustomModelId,
  type CustomModelPath,
  type CustomModelUrl,
  type DownloadOptions,
  type Heard,
  type LevelEvent,
  type ModelFamily,
  type ModelGpuBackend,
  type ModelId,
  type ModelState,
  type RoarVoiceNative,
  type TranscribeFileResult,
  type TranscriptEvent,
  type VoiceErrorCode,
} from "./native";

export {
  MODEL_NAMES,
  MODELS,
  allModelStates,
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
  npuSupported,
  offeredModels,
  recommendedModel,
  registerModel,
  registeredModels,
  setMobileDataDownloads,
  setModelMirror,
  sizeLabel,
  unregisterModel,
  vulkanSupported,
  type LastDictation,
  type RegisteredModel,
} from "./models";

export {
  HINT_BUDGET,
  buildHints,
  recentTexts,
  techWords,
  tokensIn,
  type HintSources,
} from "./hints";

export { fixSpelling, isOrdinary } from "./spelling";

export {
  VOICE_LINES,
  VoiceError,
  createRecorder,
  defaultPostProcess,
  insertSaid,
  openAppSettings,
  requestMicrophonePermission,
  toVoiceError,
  type Recording,
  type RecordingOptions,
} from "./recording";

export {
  useModelStates,
  useRoarDictation,
  useVoiceEngine,
  type DictationStatus,
  type RoarDictation,
  type UseModelStatesOptions,
  type UseRoarDictationOptions,
} from "./hooks";
