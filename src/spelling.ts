import { ORDINARY } from "./ordinary-words";

/**
 * Cohere Nano takes no hints, and Cohere 2B's vocabulary boost doesn't settle every spelling, so names they heard right
 * but spelled their own way are put right afterwards: a run of words whose letters and digits are exactly a hint's is
 * written as the hint (`"agent screen.tsx"` → `"AgentScreen.tsx"`, `"home lab"` → `"homelab"`). Nothing is matched by
 * sound.
 *
 * The guard: ordinary words must never become flags, file names or symbols (`"the children"` is not `"the --children"`),
 * so a run is changed only when it shows it was a name, and left alone when in doubt (`isName`).
 */

const key = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, "");
/** The longest run of words compared with a hint. */
const MAX_RUN = 5;

const ENDINGS: [string, string][] = [
  ["ies", "y"], ["es", ""], ["s", ""], ["ied", "y"], ["ed", ""], ["ed", "e"],
  ["ing", ""], ["ing", "e"], ["ly", ""], ["er", ""], ["er", "e"], ["ness", ""],
];

/** Whether the sorted list has `w`: binary search by byte offset, so a lookup allocates nothing. */
function listed(w: string): boolean {
  let lo = 0;
  let hi = ORDINARY.length - 1; // spaces: before the first word that may be it, and after the last
  while (lo < hi) {
    const start = ORDINARY.lastIndexOf(" ", Math.max(lo, ((lo + hi) >> 1) - 1));
    const end = ORDINARY.indexOf(" ", start + 1);
    const at = ORDINARY.slice(start + 1, end);
    if (at === w) return true;
    if (at < w) lo = end; else hi = start;
  }
  return false;
}

/** Whether `word` is everyday English, a common name, an acronym (API, GPU), a letter or a number, in any case. */
export function isOrdinary(word: string): boolean {
  if (word.length === 1 || /^[A-Z]{2,5}s?$/.test(word) || /^([1-9][\d.,]*|0)$/.test(word)) return true;
  return word.toLowerCase().replace(/['’](s|re|ve|ll|d|m|t)?$/, "").split(/['’-]/).filter(Boolean).every((w) =>
    listed(w) || ENDINGS.some(([end, stem]) => w.endsWith(end) && w.length - end.length >= 3 && listed(w.slice(0, -end.length) + stem)));
}

/** Little words that join others in any sentence: "to do", "set up" and "every day" aren't names run apart. */
const LITTLE = new Set((
  "a an the and or but if so as at by for from in into of off on onto out over to up down with back through under about after before " +
  "all any each every no not some one two this that these those it its he she we you they i me my us him her them his our your their who what when where why how " +
  "is are was were be been am do does did done has have had can could may might must shall should will would go get let then than there here now just very too more most other own same self"
).split(" "));

/** A word written as only code and files are: `useAuth.ts`, `HomeLab`, `S24`. */
const technical = (w: string) =>
  /[A-Za-z]\w+[._:@\\][A-Za-z0-9]/.test(w) ||
  /[a-z][A-Z]/.test(w) ||
  (/\d/.test(w) && /[A-Za-z]{2}|^[A-Z]\d/.test(w) && !/^\d/.test(w));

/** Whether the words heard were the name `hint`, and not ordinary speech with the same letters. */
function isName(heard: string[], hint: string): boolean {
  // A flag's dashes, a dotfile's dot, an @: only where they were heard
  const lead = /^[^A-Za-z0-9]*/.exec(hint)![0];
  if (lead) return heard[0].startsWith(lead);
  if (heard.some(technical)) return true;
  const plain = /^[A-Za-z]+\d*$/.test(hint);
  const capitals = /^[^a-z]+$/.test(hint);
  if (!heard.every(isOrdinary)) return !capitals; // "todo" (Spanish, or a list) isn't TODO
  // One ordinary word stays as it is; an acronym may take its own capitals (EBPF -> eBPF)
  if (heard.length < 2) return plain && /^[A-Z]{4,}$/.test(heard[0]) && /[a-z][A-Z]/.test(hint);
  // Several: only a plain name written together, never one with symbols, and not "phase 2" or "a fast API"
  if (!plain || capitals || heard.some((w) => /\d|[A-Z]{2}/.test(w))) return false;
  const titled = heard.every((w) => /^[A-Z]/.test(w));
  if (heard.some((w) => LITTLE.has(w.toLowerCase())) && !(titled && heard.length > 2)) return false;
  return titled || /^[a-z]+$/.test(hint);
}

/** The names in a hint list by their letters and digits. Shorter ones are never looked for. */
const names = (hints: string) =>
  new Map(hints.split(", ").filter((h) => key(h).length >= 4 && /[A-Za-z]/.test(h)).map((h) => [key(h), h]));

/**
 * Where the words at the end of `text` that may be the start of a name in `hints` begin ("Open agent" before
 * "screen.tsx"), with the space before them; `text.length` when there are none.
 */
export function unfinishedName(text: string, hints: string): number {
  const keys = [...names(hints).keys()];
  if (!keys.length) return text.length;
  let from = text.length;
  let run = "";
  const words = [...text.matchAll(/\s*\S+/g)].slice(1 - MAX_RUN);
  for (const m of words.reverse()) {
    // Punctuation after a word ends the phrase: a name doesn't go on over it
    if (/["'”’)\]}.,?!;:…]$/.test(m[0])) break;
    run = key(m[0]) + run;
    if (run && keys.some((k) => k.length > run.length && k.startsWith(run))) from = m.index;
  }
  return from;
}

/** Returns `text` with names from `hints` (`buildHints`'s comma-separated list, most important last) spelled as hinted. */
export function fixSpelling(text: string, hints: string): string {
  const want = names(hints);
  if (!want.size) return text;
  // Each word without the quotes and punctuation around it, and its byte span
  const words = [...text.matchAll(/\S+/g)].map((m) => {
    const before = /^["'“‘([{]*/.exec(m[0])![0].length;
    const core = m[0].slice(before).replace(/["'”’)\]}.,?!;:…]+$/, "");
    return { core, start: m.index + before, end: m.index + before + core.length, next: m.index + m[0].length };
  }).filter((w) => w.core);
  // The list is English: in another language every word would look like a name
  const plain = words.filter((w) => /^[\p{L}'’-]+$/u.test(w.core));
  if (plain.length > 3 && plain.filter((w) => isOrdinary(w.core)).length * 2 < plain.length) return text;
  let out = "";
  let at = 0;
  for (let i = 0; i < words.length; i++) {
    for (let n = Math.min(MAX_RUN, words.length - i); n > 0; n--) {
      const run = words.slice(i, i + n);
      const hint = want.get(key(run.map((w) => w.core).join("")));
      // Punctuation inside the run ends a phrase: not one name; nor is "use checkout.ts" useCheckout.ts when checkout.ts is also a hint
      if (n > 1 && run.some((w) => technical(w.core) && want.has(key(w.core)))) continue;
      if (!hint || run.slice(0, -1).some((w) => w.end !== w.next) || run.slice(1).some((w, k) => /\S/.test(text.slice(run[k].next, w.start)))) continue;
      if (isName(run.map((w) => w.core), hint)) {
        out += text.slice(at, run[0].start) + hint;
        at = run[n - 1].end;
      }
      i += n - 1;
      break;
    }
  }
  return out + text.slice(at);
}
