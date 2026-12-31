import { MODEL_IDS, MODEL_NAMES as CATALOG_NAMES } from "./catalog";
import { VOICE_LINES, VoiceError, toVoiceError } from "./errors";
import {
  getNative,
  requireNative,
  type AnyModelId,
  type CustomModel,
  type CustomModelId,
  type DownloadOptions,
  type Heard,
  type ModelId,
  type ModelState,
  type Route,
} from "./native";
import {
  deleteRegisteredModel,
  getRegisteredModel,
  listRegisteredModels,
  setRegisteredModel,
  type RegisteredModel,
} from "./registry";

export type { RegisteredModel };

/** Human-readable display names for each built-in catalog model. */
export const MODEL_NAMES: Record<ModelId, string> = { ...CATALOG_NAMES };

export const MODELS: ModelId[] = [...MODEL_IDS];

/** Whether `route` (`"AUTO"`, `"NPU"`, `"GPU"`, or `"CPU"`) is supported on this device; false without the native module. */
export function isSupported(route: Route): boolean {
  try { return Boolean(getNative()?.isSupported(route)); } catch { return false; }
}

/** Whether this phone has a supported Hexagon NPU and the packaged DSP library; false without the native module. */
export function npuSupported(): boolean {
  return isSupported("NPU");
}

/** Whether this phone can run speech on its GPU. Vulkan is the only GPU backend, so this is the same as
 * `vulkanSupported()`; false without the native module. */
export function gpuSupported(): boolean {
  return isSupported("GPU");
}

/** Whether the Vulkan GPU engine is usable on this phone (used by every model: as the decoder beside
 * the NPU, or alone without an NPU); false without the native module. */
export function vulkanSupported(): boolean {
  return isSupported("GPU");
}

/** The models offered on this device: all models, with `cohere2b` offered only when NPU support is available. */
export function offeredModels(npu = npuSupported()): ModelId[] {
  return MODELS.filter((m) => m !== "cohere2b" || npu);
}

/** A stored choice that isn't offered on this device maps to Whisper without overwriting the caller's setting. */
export function effectiveEngine(engine: ModelId, npu = npuSupported()): ModelId {
  return offeredModels(npu).includes(engine) ? engine : "whisper";
}

/**
 * Recommended default model: `nano` on every phone.
 * `npu` and `gpu` are accepted for compatibility and don't change the result.
 */
export function recommendedModel(_opts?: { npu?: boolean; gpu?: boolean }): ModelId {
  return "nano";
}

/** Whether `engine` can run right now with the installed models. */
export function engineCanRun(
  engine: ModelId,
  states: Record<ModelId, ModelState> | null,
  npu = npuSupported(),
): boolean {
  const eff = effectiveEngine(engine, npu);
  return states?.[eff]?.status === "ready";
}

/** Next runnable engine when the selected engine is deleted: another ready model if any, else null. */
export function fallbackEngineAfterDelete(
  deleted: readonly ModelId[],
  states: Record<ModelId, ModelState>,
  available: readonly ModelId[],
): ModelId | null {
  return available.find((m) => !deleted.includes(m) && states[m].status === "ready") ?? null;
}

/** A speech model's state (built-in or registered custom model), or null on a build without the native module. */
export function modelState<M extends AnyModelId = ModelId>(model: M): ModelState<M> | null {
  try { return (getNative()?.modelState(model) as ModelState<M> | undefined) ?? null; } catch { return null; }
}

/** Snapshot of every built-in catalog model's current state, or null when the native module is absent. */
export function allModelStates(): Record<ModelId, ModelState> | null {
  const entries = MODELS.map((m) => [m, modelState(m)] as const);
  return entries.every(([, s]) => s !== null) ? (Object.fromEntries(entries) as Record<ModelId, ModelState>) : null;
}

/**
 * Resolves which engine takes the mic: the effective model when enabled (even if not yet downloaded so the tap can
 * offer the download), or null when voice input is disabled. Defaults `npu` to the device's capability.
 */
export function chooseEngine(o: {
  enabled: boolean;
  prefer: ModelId;
  npu?: boolean;
}): ModelId | null {
  if (!o.enabled) return null;
  const npu = o.npu ?? npuSupported();
  return effectiveEngine(o.prefer, npu);
}

function stripUndefined<T extends Record<string, unknown>>(obj: T): T {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(obj)) {
    if (v !== undefined) out[k] = v;
  }
  return out as T;
}

function normalizeCustomModel<M extends CustomModelId>(model: CustomModel<M>): RegisteredModel<M> {
  const base = {
    id: model.id,
    family: model.family,
    name: model.name?.trim() ? model.name : model.id,
    hints: model.hints ?? true,
    strict: model.strict ?? (model.family === "cohere"),
    npu: model.npu ?? true,
    gpu: model.gpu ?? "vulkan",
  };
  if ("path" in model && model.path !== undefined) {
    return {
      ...base,
      path: model.path,
      ...(model.sha256 !== undefined ? { sha256: model.sha256 } : {}),
    } as RegisteredModel<M>;
  }
  return {
    ...base,
    url: model.url,
    sha256: model.sha256,
    ...(model.size !== undefined ? { size: model.size } : {}),
  } as RegisteredModel<M>;
}

/**
 * Registers a custom speech model in memory for the life of this Roar instance and returns its current state.
 * Throws `VoiceError` (`noContext`, `badModel`, `duplicateModel`, or `badUrl`).
 */
export function registerModel<M extends CustomModelId>(model: CustomModel<M>): ModelState<M> {
  const mod = getNative();
  if (!mod) throw new VoiceError("noContext", VOICE_LINES.noContext);
  let state: ModelState<AnyModelId>;
  try {
    state = mod.registerModel(stripUndefined(model as unknown as Record<string, unknown>) as unknown as CustomModel);
  } catch (e) {
    throw toVoiceError(e);
  }
  setRegisteredModel(normalizeCustomModel(model));
  return state as ModelState<M>;
}

/**
 * Stops work using a registered custom model, unloads it, and deletes any file Roar downloaded for it (never deletes a
 * caller-owned `path` file). Throws `VoiceError` on native errors or when the native module is absent.
 */
export async function unregisterModel(id: CustomModelId): Promise<void> {
  const mod = getNative();
  if (!mod) throw new VoiceError("noContext", VOICE_LINES.noContext);
  try {
    await mod.unregisterModel(id);
  } catch (e) {
    throw toVoiceError(e);
  }
  deleteRegisteredModel(id);
}

/** Returns the custom models currently registered with the active Roar instance. */
export function registeredModels(): RegisteredModel[] {
  return listRegisteredModels();
}

/**
 * Sets or clears (`null`) a persistent HTTPS mirror URL for a built-in or registered model.
 * Throws `VoiceError` (`noContext`, `badModel`, or `badUrl`).
 */
export function setModelMirror(id: AnyModelId, url: string | null): void {
  const mod = getNative();
  if (!mod) throw new VoiceError("noContext", VOICE_LINES.noContext);
  try {
    mod.setModelMirror(id, url);
  } catch (e) {
    throw toVoiceError(e);
  }
}

/**
 * Starts or resumes a model's download (Wi-Fi first unless `mobileData` is true or app-wide mobile data is enabled).
 * Passing an options object (`{ mobileData?, url?, sha256? }`) propagates native validation errors as `VoiceError`.
 */
export function downloadModel(model: AnyModelId, options?: boolean | DownloadOptions): void {
  if (options === undefined || typeof options === "boolean") {
    try { getNative()?.downloadModel(model, options ?? false); } catch { /* no module */ }
    return;
  }
  const mod = getNative();
  if (!mod) throw new VoiceError("noContext", VOICE_LINES.noContext);
  try {
    mod.downloadModel(
      model,
      options.mobileData ?? false,
      options.url ?? null,
      options.sha256 ?? null,
    );
  } catch (e) {
    throw toVoiceError(e);
  }
}

/** Updates the native mobile-data download preference (turning it on resumes waiting downloads). */
export function setMobileDataDownloads(allow: boolean): void {
  try { getNative()?.setMobileDataDownloads(allow); } catch { /* no module */ }
}

/** Deletes a model's file or partial download from the device (rejects with `VoiceError("badModel")` for caller-owned `path` models). */
export async function deleteModel(model: AnyModelId): Promise<void> {
  const mod = requireNative();
  try {
    await mod.deleteModel(model);
  } catch (e) {
    throw toVoiceError(e);
  }
}

/** Timing & processor metadata from the last completed dictation (never stores spoken text). */
export type LastDictation<M extends AnyModelId = ModelId> = Pick<
  Heard<M>,
  "model" | "audioMs" | "ms" | "waitMs" | "processor"
> &
  Partial<Omit<Heard<M>, "text" | "model" | "audioMs" | "ms" | "waitMs" | "processor">>;

/** Formats a summary line for the last dictation, e.g. `"Whisper on NPU: 11 s of speech in 1.1 s"`. */
export function dictationLine(d: LastDictation<AnyModelId>): string {
  const s = (ms: number) => (ms / 1000).toFixed(1);
  const speech = d.audioMs < 9_950 ? s(d.audioMs) : Math.round(d.audioMs / 1000);
  const name =
    (Object.hasOwn(MODEL_NAMES, d.model) ? MODEL_NAMES[d.model as ModelId] : undefined) ??
    getRegisteredModel(d.model)?.name ??
    d.model;
  const processor = d.processor ?? "CPU";
  const who = d.fellBack ? `${name} (NPU fell back) on ${processor}` : `${name} on ${processor}`;
  return `${who}: ${speech} s of speech in ${s(d.ms)} s${d.waitMs >= 100 ? `, after ${s(d.waitMs)} s loading the model` : ""}`;
}

/** Formats byte counts for settings UI: `"8.3 MB"`, `"620 MB"`, `"2.4 GB"`. */
export function sizeLabel(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes > 0 && bytes < 10_000_000) return `${Math.max(0.1, Math.round(bytes / 1e5) / 10).toFixed(1)} MB`;
  return `${Math.max(bytes > 0 ? 1 : 0, Math.round(bytes / 1e6))} MB`;
}

/** One-line human-readable status for a speech model in settings UI. */
export function modelLine(m: ModelState<AnyModelId>): string {
  const of = `${sizeLabel(m.bytes)} of ${sizeLabel(m.size)}`;
  switch (m.status) {
    case "ready": return `Ready · ${sizeLabel(m.bytes)}`;
    case "downloading": return `Downloading ${m.percent}% · ${of}`;
    case "waiting": return `Waiting for Wi-Fi${m.bytes ? ` · ${of}` : ""}`;
    case "paused": return `Paused at ${m.percent}% · ${of}`;
    case "failed":
      return `Download stopped: ${m.problem === "space" ? "not enough space" : m.problem === "connection" ? "no connection" : "the server failed"}${m.bytes ? ` · ${of}` : ""}`;
    default: return `Not downloaded · ${sizeLabel(m.size)}`;
  }
}
