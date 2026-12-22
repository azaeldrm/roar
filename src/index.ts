export {
  RoarVoice,
  getNative,
  requireNative,
  setNativeModule,
  type Heard,
  type LevelEvent,
  type ModelId,
  type ModelState,
  type RoarVoiceNative,
  type TranscribeFileResult,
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
  setMobileDataDownloads,
  sizeLabel,
  type LastDictation,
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
  useVoiceEngine,
  type UseModelStatesOptions,
} from "./hooks";
