#!/usr/bin/env node
// Generates C++, Kotlin, and TypeScript catalog files from core/models.json.
// Usage: node scripts/gen-catalog.mjs [--check]
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const HEADER = "// Generated from core/models.json by scripts/gen-catalog.mjs — do not edit.";

const SHA256_RE = /^[0-9a-f]{64}$/;
const COMMIT_RE = /^[0-9a-f]{40}$/;
const VERSION_RE = /^\d+\.\d+\.\d+$/;
const IDENT_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;

function fail(msg) {
  throw new Error(`core/models.json: ${msg}`);
}

function assertObject(val, path) {
  if (!val || typeof val !== "object" || Array.isArray(val)) fail(`${path} must be an object`);
}

function assertString(val, path) {
  if (typeof val !== "string" || val.length === 0) fail(`${path} must be a non-empty string`);
}

function assertBoolean(val, path) {
  if (typeof val !== "boolean") fail(`${path} must be a boolean`);
}

function assertPositiveInt(val, path) {
  if (typeof val !== "number" || !Number.isSafeInteger(val) || val <= 0) {
    fail(`${path} must be a positive safe integer`);
  }
}

function assertPattern(val, re, desc, path) {
  if (typeof val !== "string" || !re.test(val)) fail(`${path} must be ${desc}`);
}

function assertHttpsUrl(val, path) {
  assertString(val, path);
  let url;
  try {
    url = new URL(val);
  } catch {
    fail(`${path} is not a valid URL`);
  }
  if (url.protocol !== "https:") fail(`${path} must use https`);
  if (url.username || url.password) fail(`${path} must not include credentials`);
  if (url.port !== "") fail(`${path} must use the default HTTPS port`);
}

export function validateCatalog(data) {
  assertObject(data, "root");

  assertObject(data.engine, "engine");
  assertString(data.engine.name, "engine.name");
  assertPattern(data.engine.version, VERSION_RE, "a x.y.z version", "engine.version");
  assertPattern(data.engine.commit, COMMIT_RE, "a 40-char lowercase hex commit", "engine.commit");
  assertHttpsUrl(data.engine.url, "engine.url");
  assertPattern(data.engine.sha256, SHA256_RE, "a 64-char lowercase hex sha256", "engine.sha256");

  for (const key of ["openclHeaders", "openclIcdLoader", "vulkanHeaders", "spirvHeaders", "llamaCpp", "fastrpc"]) {
    assertObject(data[key], key);
    assertPattern(data[key].commit, COMMIT_RE, "a 40-char lowercase hex commit", `${key}.commit`);
    assertHttpsUrl(data[key].url, `${key}.url`);
    assertPattern(data[key].sha256, SHA256_RE, "a 64-char lowercase hex sha256", `${key}.sha256`);
  }

  for (const key of ["vulkanHeaders", "spirvHeaders"]) assertString(data[key].tag, `${key}.tag`);

  assertObject(data.hexagonToolchain, "hexagonToolchain");
  assertString(data.hexagonToolchain.name, "hexagonToolchain.name");
  assertHttpsUrl(data.hexagonToolchain.url, "hexagonToolchain.url");
  assertPattern(data.hexagonToolchain.commit, COMMIT_RE, "a 40-char lowercase hex commit", "hexagonToolchain.commit");

  if (!Array.isArray(data.files) || data.files.length === 0) fail("files must be a non-empty array");

  const allIds = new Set();
  for (let i = 0; i < data.files.length; i++) {
    const f = data.files[i];
    const p = `files[${i}]`;
    assertObject(f, p);
    assertPattern(f.id, IDENT_RE, "a valid identifier", `${p}.id`);
    if (allIds.has(f.id)) fail(`duplicate id "${f.id}"`);
    allIds.add(f.id);

    assertString(f.name, `${p}.name`);
    assertString(f.prefix, `${p}.prefix`);
    assertPositiveInt(f.size, `${p}.size`);
    assertPattern(f.sha256, SHA256_RE, "a 64-char lowercase hex sha256", `${p}.sha256`);

    assertHttpsUrl(f.url, `${p}.url`);
    if (f.gpu !== "vulkan" && f.gpu !== "opencl") fail(`${p}.gpu must be "vulkan" or "opencl"`);
    assertBoolean(f.hints, `${p}.hints`);
    assertBoolean(f.strict, `${p}.strict`);
    if (f.npuDecoder !== undefined && f.npuDecoder !== "cpu" && f.npuDecoder !== "vulkan") {
      fail(`${p}.npuDecoder must be "cpu" or "vulkan", or left out when the model has no NPU route`);
    }
  }

}

const cStr = (s) => JSON.stringify(s);
const ktStr = (s) => JSON.stringify(s).replaceAll("$", "\\$");

function renderCatalogInc(data) {
  const rows = data.files.map((f) => {
    const fileName = `${f.prefix}-${f.sha256.slice(0, 16)}.gguf`;
    return [
      "{",
      "    sizeof(roar_model_info),",
      `    ${cStr(f.id)},`,
      `    ${cStr(f.name)},`,
      `    ${cStr(fileName)},`,
      `    ${f.size}ULL,`,
      `    ${cStr(f.sha256)},`,
      `    ${cStr(f.url)},`,
      "    1,",
      `    ${f.hints ? 1 : 0},`,
      `    ${f.strict ? 1 : 0},`,
      `    ${f.npuDecoder ? 1 : 0},`,
      `    ${f.npuDecoder === "vulkan" ? "ROAR_BACKEND_GPU" : "ROAR_BACKEND_CPU"},`,
      `    ROAR_BACKEND_${f.gpu.toUpperCase()},`,
      "},",
    ].join("\n");
  });
  return `${HEADER}\n${rows.join("\n")}\n`;
}

function renderCatalogKt(data) {
  const fileVals = data.files.map((f) => [
    `  val ${f.id}: File = File(`,
    `    id = ${ktStr(f.id)},`,
    `    name = ${ktStr(f.name)},`,
    `    prefix = ${ktStr(f.prefix)},`,
    `    size = ${f.size}L,`,
    `    sha256 = ${ktStr(f.sha256)},`,
    `    url = ${ktStr(f.url)},`,
    `    gpu = GpuBackend.${f.gpu.toUpperCase()},`,
    `    hints = ${f.hints},`,
    `    strict = ${f.strict},`,
    `    npuDecoder = ${f.npuDecoder ? `NpuDecoder.${f.npuDecoder.toUpperCase()}` : "null"},`,
    "  )",
  ].join("\n"));

  const modelList = data.files.map((f) => `    ${ktStr(f.id)},`).join("\n");

  return [
    HEADER,
    "package dev.azaeldrm.roar",
    "",
    "/** Processor that runs a model's decoder while its encoder is on the NPU. */",
    "internal enum class NpuDecoder { CPU, VULKAN }",
    "",
    "/** GPU engine a model runs on where there is no NPU. */",
    "internal enum class GpuBackend { VULKAN, OPENCL }",
    "",
    "internal object Catalog {",
    "  data class File(",
    "    val id: String,",
    "    val name: String,",
    "    val prefix: String,",
    "    val size: Long,",
    "    val sha256: String,",
    "    val url: String,",
    "    val gpu: GpuBackend,",
    "    val hints: Boolean,",
    "    val strict: Boolean,",
    "    /** Null when the model has no NPU route. */",
    "    val npuDecoder: NpuDecoder?,",
    "  )",
    "",
    ...fileVals.flatMap((block) => [block, ""]),
    "  val models: List<String> = listOf(",
    modelList,
    "  )",
    "}",
    "",
  ].join("\n");
}

function renderCatalogTs(data) {
  const idLines = data.files.map((f) => `  ${JSON.stringify(f.id)},`).join("\n");
  const nameLines = data.files.map((f) => `  ${f.id}: ${JSON.stringify(f.name)},`).join("\n");
  const sizeLines = data.files.map((f) => `  ${f.id}: ${f.size},`).join("\n");

  return [
    HEADER,
    "",
    "export const MODEL_IDS = [",
    idLines,
    "] as const;",
    "",
    "export type CatalogModelId = (typeof MODEL_IDS)[number];",
    "",
    "export const MODEL_NAMES: Record<CatalogModelId, string> = {",
    nameLines,
    "};",
    "",
    "export const MODEL_SIZES: Record<CatalogModelId, number> = {",
    sizeLines,
    "};",
    "",
  ].join("\n");
}

export function generateOutputs(data) {
  validateCatalog(data);
  return {
    "core/src/generated/catalog.inc": renderCatalogInc(data),
    "android-core/src/main/java/dev/azaeldrm/roar/Catalog.kt": renderCatalogKt(data),
    "src/catalog.ts": renderCatalogTs(data),
  };
}

function main() {
  const args = process.argv.slice(2);
  const check = args.includes("--check");
  const unknown = args.filter((a) => a !== "--check");
  if (unknown.length > 0) {
    console.error(`Usage: node scripts/gen-catalog.mjs [--check] (unknown: ${unknown.join(", ")})`);
    process.exit(1);
  }

  const data = JSON.parse(readFileSync(join(root, "core/models.json"), "utf8"));
  const outputs = generateOutputs(data);

  if (check) {
    const stale = [];
    for (const [rel, expected] of Object.entries(outputs)) {
      const full = join(root, rel);
      let actual = null;
      try {
        actual = readFileSync(full, "utf8");
      } catch {
        // missing file
      }
      if (actual !== expected) stale.push(rel);
    }
    if (stale.length > 0) {
      console.error(`Generated catalog files are out of date:\n  - ${stale.join("\n  - ")}\nRun: node scripts/gen-catalog.mjs`);
      process.exit(1);
    }
    return;
  }

  for (const [rel, content] of Object.entries(outputs)) {
    const full = join(root, rel);
    mkdirSync(dirname(full), { recursive: true });
    writeFileSync(full, content, "utf8");
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
