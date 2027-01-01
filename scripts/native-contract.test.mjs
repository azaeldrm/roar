// Verifies that Roar's Kotlin native module (RoarVoiceModule.kt + android-core), its TypeScript declaration (src/native.ts),
// its generated catalog (src/catalog.ts), its exported test mock (src/testing/mock.ts), and core/models.json agree on every
// Function, AsyncFunction, Event, error code (including all 12 camelCase ErrorKind codes), payload map key
// (including onHardwareEvent, ModelInfo, Heard, TranscribeFileResult), ModelId, and model byte size.
import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const read = (p) => readFileSync(join(root, p), "utf8");
const sorted = (xs) => [...new Set(xs)].sort();

const CONTRACT_ERROR_CODES = sorted([
  "invalidUse",
  "outOfMemory",
  "modelInvalid",
  "hardwareFailed",
  "npuBusy",
  "engineBusy",
  "cancelled",
  "timeout",
  "input",
  "inputTooLong",
  "permission",
  "internal",
]);

function readKotlin() {
  const dirs = ["android/src/main/java", "android-core/src/main/java"];
  const chunks = [];
  for (const rel of dirs) {
    const dir = join(root, rel);
    assert.ok(existsSync(dir), `expected Kotlin source directory ${rel}`);
    for (const f of readdirSync(dir, { recursive: true }).map(String)) {
      if (f.endsWith(".kt")) chunks.push(read(join(rel, f)));
    }
  }
  return chunks.join("\n");
}

/** Extracts the balanced parenthesized substring starting at `openParenIdx` (handles nested parens and string literals). */
function extractBalancedParens(text, openParenIdx, label) {
  assert.equal(text[openParenIdx], "(", `expected '(' for ${label}`);
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let i = openParenIdx; i < text.length; i++) {
    const ch = text[i];
    if (inString) {
      if (escaped) escaped = false;
      else if (ch === "\\") escaped = true;
      else if (ch === '"') inString = false;
      continue;
    }
    if (ch === '"') {
      inString = true;
    } else if (ch === "(") {
      depth++;
    } else if (ch === ")") {
      depth--;
      if (depth === 0) return text.slice(openParenIdx + 1, i);
    }
  }
  assert.fail(`unterminated '(' while parsing ${label}`);
}

function parseKotlinMapKeys(sourceKt, anchorRegex, label) {
  const m = anchorRegex.exec(sourceKt);
  assert.ok(m, `could not locate ${label} mapOf(...)`);
  const openIdx = m.index + m[0].length - 1;
  const body = extractBalancedParens(sourceKt, openIdx, label);
  const keys = sorted([...body.matchAll(/"(\w+)"\s+to\b/g)].map((x) => x[1]));
  assert.ok(keys.length > 0, `parsed 0 payload keys for ${label}`);
  return keys;
}

function parseErrorKindCamelCase(contractKt) {
  const m = /enum\s+class\s+ErrorKind[\s\S]*?val\s+camelCase:\s*String\s*get\(\)\s*=\s*when\s*\(this\)\s*\{([\s\S]*?)\}/.exec(
    contractKt,
  );
  assert.ok(m, "could not locate ErrorKind.camelCase block in Contract.kt");
  const codes = sorted([...m[1].matchAll(/->\s*"(\w+)"/g)].map((x) => x[1]));
  assert.ok(codes.length > 0, "parsed 0 ErrorKind camelCase codes from Contract.kt");
  return codes;
}

function parseTsObjectKeys(ts, typeName) {
  const m = new RegExp(`export\\s+type\\s+${typeName}(?:\\s*<[^>{};]+>)?\\s*=\\s*\\{([\\s\\S]*?)\\};`).exec(ts);
  assert.ok(m, `could not locate 'export type ${typeName} = { ... };' in src/native.ts`);
  const stripped = m[1].replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
  const keys = sorted(
    stripped
      .split(";")
      .map((entry) => /^\s*(\w+)\??\s*:/.exec(entry)?.[1])
      .filter(Boolean),
  );
  assert.ok(keys.length > 0, `parsed 0 keys for TypeScript type ${typeName} in src/native.ts`);
  return keys;
}

function parseNativeContract(kt, moduleKt, contractKt) {
  const fns = Object.fromEntries(
    [...kt.matchAll(/\b(Async)?Function\("(\w+)"\)/g)].map(([, a, n]) => [n, a ? "async" : "sync"]),
  );
  assert.ok(Object.keys(fns).length > 0, "parsed 0 native functions from Kotlin sources");

  const events = sorted(
    [...kt.matchAll(/\bEvents\(([^)]*)\)/g)].flatMap(([, list]) => [...list.matchAll(/"(\w+)"/g)].map((x) => x[1])),
  );
  assert.ok(events.length > 0, "parsed 0 native events from Kotlin sources");

  const errorKindCodes = parseErrorKindCamelCase(contractKt);
  const literalCodes = [
    ...kt.matchAll(
      /\b(?:CodedException|ModelStoreException)\((?:if \([^)]*\)\s*)?"(\w+)"(?:\s*else\s*"(\w+)")?/g,
    ),
  ].flatMap(([, a, b]) => (b ? [a, b] : [a]));
  const codes = sorted([...errorKindCodes, ...literalCodes]);
  assert.ok(codes.length > 0, "parsed 0 native error codes from Kotlin sources");

  const payloads = {
    ModelState: parseKotlinMapKeys(
      contractKt,
      /data\s+class\s+ModelState[\s\S]*?fun\s+toWireMap\([^)]*\)[^{=]*=\s*mapOf\(/,
      "ModelState.toWireMap",
    ),
    ModelInfo: parseKotlinMapKeys(
      contractKt,
      /data\s+class\s+ModelInfo[\s\S]*?fun\s+toWireMap\([^)]*\)[^{=]*=\s*mapOf\(/,
      "ModelInfo.toWireMap",
    ),
    Heard: parseKotlinMapKeys(moduleKt, /fun\s+TranscribeResult\.toHeardMap\([^)]*\)[^{=]*=\s*mapOf\(/, "TranscribeResult.toHeardMap"),
    transcribeFile: parseKotlinMapKeys(
      moduleKt,
      /fun\s+TranscribeResult\.toFileMap\([^)]*\)[^{=]*=\s*mapOf\(/,
      "TranscribeResult.toFileMap",
    ),
    onLevel: parseKotlinMapKeys(moduleKt, /sendEvent\("onLevel"\s*,\s*mapOf\(/, "onLevel"),
    onTranscript: parseKotlinMapKeys(moduleKt, /sendEvent\("onTranscript"\s*,\s*mapOf\(/, "onTranscript"),
    onHardwareEvent: parseKotlinMapKeys(
      contractKt,
      /class\s+HardwareEvent[\s\S]*?fun\s+toWireMap\([^)]*\)[^{=]*=\s*mapOf\(/,
      "HardwareEvent.toWireMap",
    ),
  };

  assert.match(moduleKt, /sendEvent\("onDownload",\s*state\.toWireMap\(\)\)/, "RoarVoiceModule.kt must emit onDownload via ModelState.toWireMap()");
  assert.match(moduleKt, /roar\.model\.toWireMap\(\)/, "RoarVoiceModule.kt must return ModelInfo via toWireMap()");
  assert.match(moduleKt, /sendEvent\("onHardwareEvent",\s*event\.toWireMap\(\)\)/, "RoarVoiceModule.kt must emit onHardwareEvent via HardwareEvent.toWireMap()");

  const startMatch = /AsyncFunction\("start"\)\s*\{([^>]*?)->/.exec(moduleKt);
  assert.ok(startMatch, 'could not locate AsyncFunction("start") signature in RoarVoiceModule.kt');
  const startParams = startMatch[1]
    .split(",")
    .map((p) => p.trim().split(":")[0]?.trim())
    .filter((p) => p && p !== "promise");

  return { fns, events, errorKindCodes, codes, payloads, startParams };
}

function parseWrapperContract(ts) {
  const bodyMatch = /type Native = \{([\s\S]*?)\n\};/.exec(ts);
  assert.ok(bodyMatch, "could not locate 'type Native = { ... };' in src/native.ts");
  const body = bodyMatch[1];

  const fns = Object.fromEntries(
    [...body.matchAll(/^ {2}(\w+)\([^)]*\): ([^;]+);/gm)]
      .filter(([, n]) => n !== "addListener")
      .map(([, n, r]) => [n, /^Promise</.test(r) ? "async" : "sync"]),
  );
  assert.ok(Object.keys(fns).length > 0, "parsed 0 wrapper functions from src/native.ts");

  const events = sorted([...body.matchAll(/addListener\(event: "(\w+)"/g)].map((x) => x[1]));
  assert.ok(events.length > 0, "parsed 0 wrapper events from src/native.ts");

  const coreCodesMatch = /export type CoreErrorCode\s*=\s*([\s\S]*?);/.exec(ts);
  assert.ok(coreCodesMatch, "could not locate 'export type CoreErrorCode = ...;' in src/native.ts");
  const coreCodes = sorted([...coreCodesMatch[1].matchAll(/"(\w+)"/g)].map((x) => x[1]));

  const storeCodesMatch = /export type ModelStoreErrorCode\s*=\s*([\s\S]*?);/.exec(ts);
  assert.ok(storeCodesMatch, "could not locate 'export type ModelStoreErrorCode = ...;' in src/native.ts");
  const storeCodes = sorted([...storeCodesMatch[1].matchAll(/"(\w+)"/g)].map((x) => x[1]));

  const codes = sorted([...coreCodes, ...storeCodes]);
  assert.ok(codes.length > 0, "parsed 0 error codes from src/native.ts");

  const modelIdsMatch = /export type ModelId\s*=\s*([\s\S]*?);/.exec(ts);
  assert.ok(modelIdsMatch, "could not locate 'export type ModelId = ...;' in src/native.ts");
  const modelIds = sorted([...modelIdsMatch[1].matchAll(/"(\w+)"/g)].map((x) => x[1]));
  assert.ok(modelIds.length > 0, "parsed 0 ModelId values from src/native.ts");

  const payloads = {
    ModelState: parseTsObjectKeys(ts, "ModelState"),
    ModelInfo: parseTsObjectKeys(ts, "ModelInfo"),
    Heard: parseTsObjectKeys(ts, "Heard"),
    transcribeFile: parseTsObjectKeys(ts, "TranscribeFileResult"),
    onLevel: parseTsObjectKeys(ts, "LevelEvent"),
    onTranscript: parseTsObjectKeys(ts, "TranscriptEvent"),
    onHardwareEvent: parseTsObjectKeys(ts, "HardwareEvent"),
  };

  const startMatch = /^ {2}start\(([^)]*)\):\s*Promise</m.exec(body);
  assert.ok(startMatch, "could not locate start(...) signature in src/native.ts");
  const startParams = startMatch[1]
    .split(",")
    .map((p) => p.trim().split(/[?:]/)[0]?.trim())
    .filter(Boolean);

  return { fns, events, coreCodes, storeCodes, codes, modelIds, payloads, startParams };
}

function parseNumericRecord(body, label) {
  const out = Object.fromEntries(
    [...body.matchAll(/^\s*(\w+):\s*([\d_]+)/gm)].map(([, id, num]) => [id, Number(num.replaceAll("_", ""))]),
  );
  assert.ok(Object.keys(out).length > 0, `parsed 0 numeric entries for ${label}`);
  return out;
}

function parseCatalogTsSizes(text) {
  const bodyMatch = /export const MODEL_SIZES:[^=]+=\s*\{([\s\S]*?)\n\};/.exec(text);
  assert.ok(bodyMatch, "could not locate MODEL_SIZES in src/catalog.ts");
  return parseNumericRecord(bodyMatch[1], "MODEL_SIZES in src/catalog.ts");
}

function parseMockContract(text, catalogTsText) {
  const bodyMatch = /export const RoarVoice = \{([\s\S]*?)\n\}\s+satisfies\s+RoarVoiceNative;/.exec(text);
  assert.ok(bodyMatch, "src/testing/mock.ts must declare 'export const RoarVoice = { ... } satisfies RoarVoiceNative;'");
  assert.doesNotMatch(
    text,
    /as\s+unknown\s+as\s+RoarVoiceNative/,
    "src/testing/mock.ts must not use a blanket 'as unknown as RoarVoiceNative' cast",
  );
  const keys = sorted([...bodyMatch[1].matchAll(/^ {2}(\w+):/gm)].map((x) => x[1]));
  assert.ok(keys.length > 0, "parsed 0 mocked properties from src/testing/mock.ts");

  const sizesDecl = /export const SIZES: Record<ModelId, number> = ([^;]+);/.exec(text)?.[1]?.trim() ?? "";
  assert.ok(sizesDecl, "src/testing/mock.ts must export SIZES: Record<ModelId, number>");
  let sizes;
  if (/^(?:\{\s*\.\.\.MODEL_SIZES\s*\}|MODEL_SIZES)$/.test(sizesDecl)) {
    assert.match(text, /import\s*\{[^}]*\bMODEL_SIZES\b[^}]*\}\s*from\s*"\.\.\/catalog"/, "mock.ts SIZES must import MODEL_SIZES from ../catalog");
    sizes = parseCatalogTsSizes(catalogTsText);
  } else {
    const sizesBody = /^\{([\s\S]*)\}$/.exec(sizesDecl)?.[1] ?? "";
    sizes = parseNumericRecord(sizesBody, "SIZES in src/testing/mock.ts");
  }
  const startMatch = /^ {2}start:\s*createSpy\(async\s*\(([^)]*)\)/m.exec(bodyMatch[1]);
  assert.ok(startMatch, "could not locate start spy signature in src/testing/mock.ts");
  const startParams = startMatch[1]
    .split(",")
    .map((p) => p.trim().split(/[?:=]/)[0]?.trim().replace(/^_/, ""))
    .filter(Boolean);

  return { keys, sizes, startParams };
}

function parseModelsJsonContract(jsonText) {
  const data = JSON.parse(jsonText);
  assert.ok(Array.isArray(data.files) && data.files.length > 0, "core/models.json must list at least one model file");
  const sizes = Object.fromEntries(data.files.map((f) => [f.id, f.size]));
  return { modelIds: sorted(data.files.map((f) => f.id)), sizes };
}

const nativeContract = () =>
  parseNativeContract(
    readKotlin(),
    read("android/src/main/java/dev/azaeldrm/roar/RoarVoiceModule.kt"),
    read("android-core/src/main/java/dev/azaeldrm/roar/Contract.kt"),
  );
const wrapperContract = () => parseWrapperContract(read("src/native.ts"));
const mockContract = () => parseMockContract(read("src/testing/mock.ts"), read("src/catalog.ts"));
const modelsJsonContract = () => parseModelsJsonContract(read("core/models.json"));

test("RoarVoice: Kotlin module, TypeScript wrapper, and mock expose identical functions and events", () => {
  const k = nativeContract();
  const w = wrapperContract();
  assert.deepEqual(w.fns, k.fns, "src/native.ts must list every Function (sync) and AsyncFunction (Promise) in RoarVoiceModule.kt");
  assert.deepEqual(w.events, k.events, "src/native.ts must declare an addListener overload for every Event in RoarVoiceModule.kt");
  assert.ok(w.events.includes("onHardwareEvent"), "RoarVoice must expose onHardwareEvent");
  assert.deepEqual(
    mockContract().keys,
    sorted([...Object.keys(k.fns), ...(k.events.length ? ["addListener"] : [])]),
    "src/testing/mock.ts must mock every native function and addListener",
  );
});

test("RoarVoice: Kotlin error codes and TypeScript CoreErrorCode + ModelStoreErrorCode match contract in both directions", () => {
  const k = nativeContract();
  const w = wrapperContract();
  assert.deepEqual(k.errorKindCodes, CONTRACT_ERROR_CODES, "Contract.kt ErrorKind.camelCase must match shared contract error codes");
  assert.deepEqual(w.coreCodes, CONTRACT_ERROR_CODES, "src/native.ts CoreErrorCode must match shared contract error codes");
  assert.deepEqual(
    w.codes,
    k.codes,
    "CoreErrorCode | ModelStoreErrorCode in src/native.ts must match the exact set of error codes rejected by Kotlin (both ways)",
  );
});

test("RoarVoice: Kotlin payload map keys match TypeScript types (incl. shared contract fields & onHardwareEvent)", () => {
  const k = nativeContract();
  const w = wrapperContract();
  assert.deepEqual(k.payloads.ModelState, w.payloads.ModelState, "ModelState.toWireMap() keys must match TS ModelState");
  assert.deepEqual(k.payloads.ModelInfo, w.payloads.ModelInfo, "ModelInfo.toWireMap() keys must match TS ModelInfo");
  assert.deepEqual(k.payloads.Heard, w.payloads.Heard, "TranscribeResult.toHeardMap() keys must match TS Heard");
  assert.deepEqual(
    k.payloads.transcribeFile,
    w.payloads.transcribeFile,
    "TranscribeResult.toFileMap() keys must match TS TranscribeFileResult",
  );
  assert.deepEqual(k.payloads.onLevel, w.payloads.onLevel, "onLevel map keys must match TS LevelEvent");
  assert.deepEqual(
    k.payloads.onTranscript,
    w.payloads.onTranscript,
    "onTranscript map keys must match TS TranscriptEvent",
  );
  assert.deepEqual(
    k.payloads.onHardwareEvent,
    w.payloads.onHardwareEvent,
    "HardwareEvent.toWireMap() keys must match TS HardwareEvent",
  );
  assert.deepEqual(w.startParams, k.startParams, "src/native.ts start() params must match RoarVoiceModule.kt");
  assert.deepEqual(mockContract().startParams, k.startParams, "src/testing/mock.ts start() params must match RoarVoiceModule.kt");
});

test("RoarVoice: ModelId union and mock SIZES match core/models.json", () => {
  const catalog = modelsJsonContract();
  assert.deepEqual(wrapperContract().modelIds, catalog.modelIds, "src/native.ts ModelId must match core/models.json models");
  assert.deepEqual(mockContract().sizes, catalog.sizes, "src/testing/mock.ts SIZES must match core/models.json sizes");
});

test("contract parsers fail loudly when declarations are missing or empty", () => {
  assert.throws(() => parseNativeContract("", "", ""), /parsed 0 native functions/);
  assert.throws(() => parseErrorKindCamelCase(""), /could not locate ErrorKind\.camelCase/);
  assert.throws(() => parseKotlinMapKeys("", /mapOf\(/, "ModelState"), /could not locate/);
  assert.throws(() => parseKotlinMapKeys("mapOf()", /mapOf\(/, "ModelState"), /parsed 0 payload keys/);
  assert.throws(() => parseWrapperContract(""), /could not locate 'type Native/);
  assert.throws(() => parseTsObjectKeys("", "Heard"), /could not locate/);
  assert.throws(() => parseTsObjectKeys("export type Heard = {};", "Heard"), /parsed 0 keys/);
  assert.throws(() => parseTsObjectKeys("export type Heard<M extends string = string> = {};", "Heard"), /parsed 0 keys/);
  assert.deepEqual(
    parseTsObjectKeys("export type ModelState<M extends AnyModelId = ModelId> = { model: M; status: string; };", "ModelState"),
    ["model", "status"],
  );
  assert.throws(() => parseCatalogTsSizes(""), /could not locate MODEL_SIZES/);
  assert.throws(() => parseMockContract("", ""), /satisfies RoarVoiceNative/);
  assert.throws(() => parseModelsJsonContract('{"files":[]}'), /at least one model file/);
});
