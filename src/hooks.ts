import { useEffect, useMemo, useState } from "react";
import { getNative, type ModelId, type ModelState } from "./native";
import {
  allModelStates,
  chooseEngine,
  npuSupported,
  setMobileDataDownloads,
} from "./models";

export type UseModelStatesOptions = {
  /** If provided, syncs the native mobile-data download setting once the listener is registered and on updates. */
  allowMobileData?: boolean;
};

/**
 * Tracks every model's live download state (`onDownload`). Returns `null` on builds without the native module.
 */
export function useModelStates(options: UseModelStatesOptions = {}): Record<ModelId, ModelState> | null {
  const [states, setStates] = useState<Record<ModelId, ModelState> | null>(() => allModelStates());

  // Subscribe BEFORE syncing allowMobileData so resumed downloads never drop onDownload events.
  useEffect(() => {
    const mod = getNative();
    if (!mod) return;
    let sub: { remove(): void } | null = null;
    try {
      sub = mod.addListener("onDownload", (s) => {
        setStates((was) => (was ? { ...was, [s.model]: s } : was));
      });
      // Catch any transition that happened between initial render and listener attachment.
      const snapshot = allModelStates();
      if (snapshot) setStates(snapshot);
    } catch {
      /* no module */
    }
    return () => sub?.remove();
  }, []);

  useEffect(() => {
    if (options.allowMobileData !== undefined) {
      setMobileDataDownloads(options.allowMobileData);
    }
  }, [options.allowMobileData]);

  return states;
}

/**
 * Resolves the active `ModelId` for a mic button, or `null` when voice input is disabled or the native module is absent.
 * Avoids subscribing to download progress ticks so composer UIs don't re-render while models download.
 */
export function useVoiceEngine(options: {
  enabled: boolean;
  prefer: ModelId;
  allowMobileData?: boolean;
}): ModelId | null {
  const available = getNative() !== null;
  const npu = useMemo(() => (available ? npuSupported() : false), [available]);

  useEffect(() => {
    if (available && options.allowMobileData !== undefined) {
      setMobileDataDownloads(options.allowMobileData);
    }
  }, [available, options.allowMobileData]);

  if (!available) return null;
  return chooseEngine({
    enabled: options.enabled,
    prefer: options.prefer,
    npu,
  });
}
