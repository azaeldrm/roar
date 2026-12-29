// Generated from core/models.json by scripts/gen-catalog.mjs — do not edit.

export const MODEL_IDS = [
  "whisper",
  "whisperSmall",
  "nano",
  "cohere2b",
  "parakeetUltra",
  "parakeet110m",
] as const;

export type CatalogModelId = (typeof MODEL_IDS)[number];

export const MODEL_NAMES: Record<CatalogModelId, string> = {
  whisper: "Whisper",
  whisperSmall: "Whisper Small",
  nano: "Cohere Nano",
  cohere2b: "Cohere 2B",
  parakeetUltra: "Parakeet Ultra",
  parakeet110m: "Parakeet 110M",
};

export const MODEL_SIZES: Record<CatalogModelId, number> = {
  whisper: 886381728,
  whisperSmall: 269751136,
  nano: 527797280,
  cohere2b: 2352361856,
  parakeetUltra: 740363168,
  parakeet110m: 135373280,
};
