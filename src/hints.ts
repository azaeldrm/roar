/** Whisper's prompt holds 223 tokens (transcribe.cpp); hints stay well under by a conservative count. */
export const HINT_BUDGET = 200;

/**
 * A conservative token count for Whisper's byte-pair tokenizer (never undercounts): each run of letters counts as 1
 * token per 3 letters (a capital starts a new run so camelCase splits), each digit and each other symbol counts as 1.
 * Spaces ride on the next word.
 */
export function tokensIn(text: string): number {
  let n = 0;
  for (const m of text.matchAll(/[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d|[^\sA-Za-z\d]/g)) {
    n += /^[A-Za-z]/.test(m[0]) ? Math.ceil(m[0].length / 3) : 1;
  }
  return n;
}

const STOP = new Set(
  "the and for that this with from have will your you are was were what when where which while would could should there their them then than into about after before because just like only also some more most other been being does done here make made over such very want need sure okay yes not can its it's".split(" "),
);

/**
 * Extracts domain-specific identifiers (filenames, commands, flags, camelCase/snake_case symbols, acronyms, mixed
 * alphanumeric tokens) from recent text, newest first. Plain English words are omitted.
 */
export function techWords(texts: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const text of [...texts].reverse()) {
    const words = text.match(/[~./\w@:+-]*\w[\w./@:+-]*/g) ?? [];
    for (let w of [...words].reverse()) {
      w = w.replace(/^[./:]+|[.:]+$/g, "");
      if (w.length < 3 || w.length > 40 || /^\d+$/.test(w) || /^https?:/.test(w)) continue;
      const tech = /[./_@-]/.test(w) || /[a-z][A-Z]/.test(w) || (/\d/.test(w) && /[a-z]/i.test(w)) || /^[A-Z]{2,}$/.test(w);
      if (!tech || STOP.has(w.toLowerCase())) continue;
      // A path counts by its last part (speech says "AgentScreen dot tsx", not the folders)
      const leaf = w.includes("/") ? w.split("/").filter(Boolean).pop() ?? w : w;
      const key = leaf.toLowerCase();
      if (leaf.length < 3 || seen.has(key)) continue;
      seen.add(key);
      out.push(leaf);
    }
  }
  return out;
}

export type HintSources = {
  /** Highest-priority terms (e.g. hostnames, key entities). Placed last in the prompt where Whisper keeps them. */
  priority?: string[];
  /** Alias for `priority` (e.g. machine names in multi-host apps). */
  machines?: string[];
  /** Optional active folder path (its leaf segment is kept near the end). */
  folder?: string | null;
  /** Secondary named entities (projects, containers, contacts, vocabulary terms). */
  names?: string[];
  /** Additional explicit domain terms (same tier as `names`). */
  terms?: string[];
  /** Recent conversation/document texts scanned for technical identifiers via `techWords`. */
  recent?: string[];
  /** Maximum token budget (defaults to `HINT_BUDGET` = 200). */
  budget?: number;
};

/**
 * Builds a comma-separated prompt / vocabulary hint string for one dictation, ordered **most important last** (over
 * its token budget `transcribe.cpp` keeps the tail of the prompt):
 * recent technical words → `names` / `terms` → `folder` leaf → `priority` / `machines`.
 *
 * Trimmed to `budget` tokens (least important dropped first); control-token syntax (`<|…|>`, which Whisper refuses) is
 * stripped. Returns `""` when there is nothing to hint.
 */
export function buildHints(o: HintSources): string {
  const budget = o.budget ?? HINT_BUDGET;
  const clean = (s: string) => s.replace(/<\|?|\|?>/g, "").trim();
  const folder = o.folder ? clean(o.folder).replace(/\/+$/, "") : "";
  const leaf = folder.split("/").filter(Boolean).pop() ?? "";
  // Most important first; reversed at the end so it sits last in the prompt.
  const ranked = [
    ...(o.priority ?? []),
    ...(o.machines ?? []),
    leaf,
    ...(o.names ?? []),
    ...(o.terms ?? []),
    ...techWords(o.recent ?? []),
  ].map(clean).filter(Boolean);
  const seen = new Set<string>();
  const kept: string[] = [];
  let used = 0;
  for (const word of ranked) {
    const key = word.toLowerCase();
    if (seen.has(key)) continue;
    const cost = tokensIn(word) + 1; // +1 for comma separator
    if (used + cost > budget) continue;
    seen.add(key);
    kept.push(word);
    used += cost;
  }
  return kept.reverse().join(", ");
}

/** Extracts recent message text and tool target descriptions from chat-like rows for `techWords`. */
export function recentTexts(messages: Array<{ text?: unknown; calls?: Array<{ d?: unknown }> }>, last = 16): string[] {
  const out: string[] = [];
  for (const m of messages.slice(-last)) {
    if (typeof m?.text === "string") out.push(m.text.slice(-2000));
    for (const c of m?.calls ?? []) {
      if (typeof c?.d === "string") out.push(c.d);
    }
  }
  return out;
}
