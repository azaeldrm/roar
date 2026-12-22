import { MODEL_IDS, MODEL_NAMES as CATALOG_NAMES } from "./catalog";
import { getNative, requireNative, type Heard, type ModelId, type ModelState } from "./native";

/** Human-readable display names for each model. */
export const MODEL_NAMES: Record<ModelId, string> = { ...CATALOG_NAMES };

export const MODELS: ModelId[] = [...MODEL_IDS];

/** Whether this phone has a supported Hexagon NPU and the packaged DSP library; false without the native module. */
export function npuSupported(): boolean {
  try { return Boolean(getNative()?.npuSupported()); } catch { return false; }
}

/** Whether Whisper can run on this phone's GPU (ggml's Adreno or Intel kernels); false on a Mali phone or a build
 * without the native module. */
export function gpuSupported(): boolean {
  try { return Boolean(getNative()?.gpuSupported()); } catch { return false; }
}

/** The models offered on this device: all models, with `cohere2b` offered only when NPU support is available. */
export function offeredModels(npu = npuSupported()): ModelId[] {
  return MODELS.filter((m) => m !== "cohere2b" || npu);
}

/** A stored choice that isn't offered on this device maps to Whisper without overwriting the caller's setting. */
export function effectiveEngine(engine: ModelId, npu = npuSupported()): ModelId {
  return offeredModels(npu).includes(engine) ? engine : "whisper";
}

/** Recommended default model for a device's hardware capabilities. */
export function recommendedModel(opts?: { npu?: boolean; gpu?: boolean }): ModelId {
  const npu = opts?.npu ?? npuSupported();
  const gpu = opts?.gpu ?? gpuSupported();
  return npu || gpu ? "whisper" : "nano";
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

/** A speech model's state, or null on a build without the native module. */
export function modelState(model: ModelId): ModelState | null {
  try { return getNative()?.modelState(model) ?? null; } catch { return null; }
}

/** Snapshot of every model's current state, or null when the native module is absent. */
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

/** Starts or resumes a model's download (Wi-Fi first unless `mobileData` is true or app-wide mobile data is enabled). */
export function downloadModel(model: ModelId, mobileData = false): void {
  try { getNative()?.downloadModel(model, mobileData); } catch { /* no module */ }
}

/** Updates the native mobile-data download preference (turning it on resumes waiting downloads). */
export function setMobileDataDownloads(allow: boolean): void {
  try { getNative()?.setMobileDataDownloads(allow); } catch { /* no module */ }
}

/** Deletes a model's file or partial download from the device. */
export async function deleteModel(model: ModelId): Promise<void> {
  await requireNative().deleteModel(model);
}

/** Timing & processor metadata from the last completed dictation (never stores spoken text). */
export type LastDictation = Omit<Heard, "text" | "fellBack"> & { fellBack?: boolean };

/** Formats a summary line for the last dictation, e.g. `"Whisper on NPU: 11 s of speech in 1.1 s"`. */
export function dictationLine(d: LastDictation): string {
  const s = (ms: number) => (ms / 1000).toFixed(1);
  const speech = d.audioMs < 9_950 ? s(d.audioMs) : Math.round(d.audioMs / 1000);
  const name = MODEL_NAMES[d.model];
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
export function modelLine(m: ModelState): string {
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
