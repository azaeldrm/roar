import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { VoiceError, toVoiceError } from "./errors";
import {
  getNative,
  type AnyModelId,
  type DownloadOptions,
  type Heard,
  type ModelId,
  type ModelState,
  type VoiceErrorCode,
} from "./native";
import {
  MODELS,
  allModelStates,
  chooseEngine,
  downloadModel,
  modelState,
  npuSupported,
  setMobileDataDownloads,
} from "./models";
import {
  createRecorder,
  defaultPostProcess,
  requestMicrophonePermission,
  type Recording,
  type RecordingOptions,
} from "./recording";

const CATALOG_MODEL_SET = new Set<string>(MODELS);

export type UseModelStatesOptions = {
  /** If provided, syncs the native mobile-data download setting once the listener is registered and on updates. */
  allowMobileData?: boolean;
};

/**
 * Tracks every built-in catalog model's live download state (`onDownload`). Returns `null` on builds without the
 * native module. Ignores `onDownload` events for custom registered models so keys remain strictly the four catalog IDs.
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
        if (!CATALOG_MODEL_SET.has(s.model)) return;
        const catalogState = s as ModelState;
        setStates((was) => (was ? { ...was, [catalogState.model]: catalogState } : was));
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

export type DictationStatus = "idle" | "starting" | "recording" | "transcribing";

export type UseRoarDictationOptions<M extends AnyModelId = ModelId> = RecordingOptions<M> & {
  /** Model ID to record with (built-in catalog model or registered custom model). */
  model: M;
  /** Vocabulary hints (static string or function evaluated at start and stop). */
  hints?: string | (() => string);
};

export type RoarDictation<M extends AnyModelId = ModelId> = {
  status: DictationStatus;
  level: number;
  elapsedMs: number;
  error: VoiceError | null;
  model: M;
  modelState: ModelState<M> | null;
  download: (options?: boolean | DownloadOptions) => void;
  start: () => Promise<void>;
  stop: () => Promise<string | null>;
  cancel: () => void;
};

function readHints(hints: string | (() => string) | undefined): string {
  return typeof hints === "function" ? hints() : (hints ?? "");
}

function applyErrorLines(err: VoiceError, lines?: Partial<Record<VoiceErrorCode, string>>): VoiceError {
  if (lines && Object.hasOwn(lines, err.code) && lines[err.code]) {
    return new VoiceError(err.code, lines[err.code]!);
  }
  return err;
}

/**
 * Stateful React hook wrapping `createRecorder` and live model download state for `options.model`.
 *
 * Callbacks (`download`, `start`, `stop`, `cancel`) keep a stable identity across renders while always reading the
 * latest `options`. Unmounting cancels only a recording started by this hook, removes listeners, and never sets state
 * afterwards.
 */
export function useRoarDictation<M extends AnyModelId = ModelId>(
  options: UseRoarDictationOptions<M>,
): RoarDictation<M> {
  const { model } = options;
  const optionsRef = useRef<UseRoarDictationOptions<M>>(options);
  optionsRef.current = options;

  const [status, setStatus] = useState<DictationStatus>("idle");
  const [level, setLevel] = useState<number>(0);
  const [elapsedMs, setElapsedMs] = useState<number>(0);
  const [error, setError] = useState<VoiceError | null>(null);
  const [state, setState] = useState<ModelState<M> | null>(() => modelState(model));

  const mountedRef = useRef(true);
  const statusRef = useRef<DictationStatus>("idle");
  const ownedRef = useRef(false);
  const runIdRef = useRef(0);
  const recorderRef = useRef<Recording | null>(null);
  const levelUnsubRef = useRef<(() => void) | null>(null);

  const unsubscribeLevel = () => {
    const off = levelUnsubRef.current;
    levelUnsubRef.current = null;
    off?.();
  };

  // Lifecycle effect: tracks mount state across React StrictMode double-mounts and cancels only our own recording on unmount.
  useEffect(() => {
    mountedRef.current = true;
    if (statusRef.current === "idle") {
      setStatus((prev) => (prev === "idle" ? prev : "idle"));
    }
    return () => {
      mountedRef.current = false;
      runIdRef.current++;
      unsubscribeLevel();
      if (ownedRef.current) {
        const rec = recorderRef.current;
        recorderRef.current = null;
        ownedRef.current = false;
        statusRef.current = "idle";
        rec?.cancel();
      }
    };
  }, []);

  // Track live download state for the selected model only.
  useEffect(() => {
    const mod = getNative();
    if (!mod) {
      setState(null);
      return;
    }
    let active = true;
    let sub: { remove(): void } | null = null;
    try {
      sub = mod.addListener("onDownload", (s) => {
        if (active && mountedRef.current && s.model === model) {
          setState(s as ModelState<M>);
        }
      });
      setState(modelState(model));
    } catch {
      /* no module */
    }
    return () => {
      active = false;
      sub?.remove();
    };
  }, [model]);

  const download = useCallback((opts?: boolean | DownloadOptions): void => {
    downloadModel(optionsRef.current.model, opts);
  }, []);

  const start = useCallback(async (): Promise<void> => {
    if (!mountedRef.current || statusRef.current !== "idle") return;
    const myRun = ++runIdRef.current;
    statusRef.current = "starting";
    ownedRef.current = true;
    setError(null);
    setLevel(0);
    setElapsedMs(0);
    setStatus("starting");

    const rec = createRecorder<AnyModelId>(
      () => optionsRef.current.model,
      () => readHints(optionsRef.current.hints),
      {
        onHeard: (heard) => {
          if (runIdRef.current !== myRun) return;
          optionsRef.current.onHeard?.(heard as Heard<M>);
        },
        postProcess: (said, hints, heard) => {
          if (runIdRef.current !== myRun) return said;
          const fn = optionsRef.current.postProcess ?? defaultPostProcess;
          return fn(said, hints, heard as Heard<M>);
        },
        requestMicrophone: () => {
          const fn = optionsRef.current.requestMicrophone ?? requestMicrophonePermission;
          return fn();
        },
      },
    );
    recorderRef.current = rec;

    unsubscribeLevel();
    levelUnsubRef.current = rec.onLevel((lv, ms) => {
      if (!mountedRef.current || runIdRef.current !== myRun) return;
      setLevel(lv);
      setElapsedMs(ms);
    });

    try {
      await rec.start();
    } catch (e) {
      if (runIdRef.current !== myRun) return;
      unsubscribeLevel();
      recorderRef.current = null;
      ownedRef.current = false;
      statusRef.current = "idle";
      if (mountedRef.current) {
        setError(applyErrorLines(toVoiceError(e), optionsRef.current.errorLines));
        setLevel(0);
        setElapsedMs(0);
        setStatus("idle");
      }
      return;
    }

    if (runIdRef.current !== myRun) return;
    statusRef.current = "recording";
    if (mountedRef.current) {
      setStatus("recording");
    }
  }, []);

  const stop = useCallback(async (): Promise<string | null> => {
    const current = statusRef.current;
    if (current === "idle" || current === "transcribing") return null;

    const rec = recorderRef.current;
    unsubscribeLevel();

    if (current === "starting") {
      runIdRef.current++;
      recorderRef.current = null;
      ownedRef.current = false;
      statusRef.current = "idle";
      if (mountedRef.current) {
        setLevel(0);
        setElapsedMs(0);
        setStatus("idle");
      }
      if (rec) {
        try { await rec.stop(); } catch { /* cancelled while starting */ }
      }
      return null;
    }

    const myRun = runIdRef.current;
    statusRef.current = "transcribing";
    if (mountedRef.current) {
      setLevel(0);
      setStatus("transcribing");
    }

    let text: string | null;
    try {
      text = rec ? await rec.stop() : null;
    } catch (e) {
      if (runIdRef.current !== myRun) return null;
      recorderRef.current = null;
      ownedRef.current = false;
      statusRef.current = "idle";
      if (mountedRef.current) {
        setError(applyErrorLines(toVoiceError(e), optionsRef.current.errorLines));
        setLevel(0);
        setElapsedMs(0);
        setStatus("idle");
      }
      return null;
    }

    if (runIdRef.current !== myRun) return null;
    recorderRef.current = null;
    ownedRef.current = false;
    statusRef.current = "idle";
    if (mountedRef.current) {
      setLevel(0);
      setElapsedMs(0);
      setStatus("idle");
    }
    return text;
  }, []);

  const cancel = useCallback((): void => {
    if (statusRef.current === "idle" && !ownedRef.current) return;
    runIdRef.current++;
    unsubscribeLevel();
    const rec = recorderRef.current;
    recorderRef.current = null;
    ownedRef.current = false;
    statusRef.current = "idle";
    rec?.cancel();
    if (mountedRef.current) {
      setLevel(0);
      setElapsedMs(0);
      setStatus("idle");
    }
  }, []);

  const currentModelState: ModelState<M> | null =
    state !== null && state.model === model ? state : modelState(model);

  return {
    status,
    level,
    elapsedMs,
    error,
    model,
    modelState: currentModelState,
    download,
    start,
    stop,
    cancel,
  };
}
