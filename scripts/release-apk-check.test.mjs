// Tests scripts/release-apk-check.sh with small synthetic APKs (ZIP archives):
// default pass, --no-hexagon pass, and one failure test per rule.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { deflateRawSync } from "node:zlib";

const root = fileURLToPath(new URL("..", import.meta.url));
const script = join(root, "scripts", "release-apk-check.sh");

// Standard IEEE 802.3 CRC-32 table for ZIP headers.
const CRC_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  CRC_TABLE[i] = c >>> 0;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/** Builds a minimal valid ZIP archive with controllable per-entry compression (method 8 = deflate, 0 = store). */
function makeZip(entries) {
  const locals = [];
  const centrals = [];
  let offset = 0;

  for (const { name, data, stored = false } of entries) {
    const nameBuf = Buffer.from(name, "utf8");
    const raw = Buffer.isBuffer(data) ? data : Buffer.from(data, "utf8");
    const method = stored ? 0 : 8;
    const payload = stored ? raw : deflateRawSync(raw);
    const crc = crc32(raw);

    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0); // signature
    local.writeUInt16LE(20, 4); // version needed
    local.writeUInt16LE(0, 6); // flags
    local.writeUInt16LE(method, 8);
    local.writeUInt16LE(0, 10); // mod time
    local.writeUInt16LE(0, 12); // mod date
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(payload.length, 18);
    local.writeUInt32LE(raw.length, 22);
    local.writeUInt16LE(nameBuf.length, 26);
    local.writeUInt16LE(0, 28); // extra len
    locals.push(local, nameBuf, payload);

    const central = Buffer.alloc(46);
    central.writeUInt32LE(0x02014b50, 0); // signature
    central.writeUInt16LE(20, 4); // version made by
    central.writeUInt16LE(20, 6); // version needed
    central.writeUInt16LE(0, 8); // flags
    central.writeUInt16LE(method, 10);
    central.writeUInt16LE(0, 12);
    central.writeUInt16LE(0, 14);
    central.writeUInt32LE(crc, 16);
    central.writeUInt32LE(payload.length, 20);
    central.writeUInt32LE(raw.length, 24);
    central.writeUInt16LE(nameBuf.length, 28);
    central.writeUInt16LE(0, 30); // extra len
    central.writeUInt16LE(0, 32); // comment len
    central.writeUInt16LE(0, 34); // disk start
    central.writeUInt16LE(0, 36); // internal attrs
    central.writeUInt32LE(0, 38); // external attrs
    central.writeUInt32LE(offset, 42);
    centrals.push(central, nameBuf);

    offset += local.length + nameBuf.length + payload.length;
  }

  const centralBuf = Buffer.concat(centrals);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(centralBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);

  return Buffer.concat([...locals, centralBuf, eocd]);
}

/** Builds a minimal 64-bit little-endian ELF with the given PT_LOAD alignments (bytes). */
function makeElf64({ eMachine = 183, loadAligns = [16384, 16384] } = {}) {
  const phoff = 64;
  const phentsize = 56;
  const buf = Buffer.alloc(phoff + phentsize * loadAligns.length);
  buf[0] = 0x7f;
  buf[1] = 0x45; // E
  buf[2] = 0x4c; // L
  buf[3] = 0x46; // F
  buf[4] = 2; // ELFCLASS64
  buf[5] = 1; // ELFDATA2LSB
  buf[6] = 1; // EV_CURRENT
  buf.writeUInt16LE(3, 16); // ET_DYN
  buf.writeUInt16LE(eMachine, 18);
  buf.writeUInt32LE(1, 20); // EV_CURRENT
  buf.writeBigUInt64LE(BigInt(phoff), 32);
  buf.writeUInt16LE(64, 52); // e_ehsize
  buf.writeUInt16LE(phentsize, 54);
  buf.writeUInt16LE(loadAligns.length, 56);
  loadAligns.forEach((align, i) => {
    const off = phoff + i * phentsize;
    buf.writeUInt32LE(1, off); // PT_LOAD
    buf.writeBigUInt64LE(BigInt(align), off + 48);
  });
  return buf;
}

/** Builds a minimal 32-bit little-endian Hexagon ELF (e_machine = 164, 4 KB page alignment). */
function makeHexagonElf(eMachine = 164) {
  const buf = Buffer.alloc(64);
  buf[0] = 0x7f;
  buf[1] = 0x45;
  buf[2] = 0x4c;
  buf[3] = 0x46;
  buf[4] = 1; // ELFCLASS32
  buf[5] = 1; // ELFDATA2LSB
  buf[6] = 1;
  buf.writeUInt16LE(3, 16); // ET_DYN
  buf.writeUInt16LE(eMachine, 18);
  return buf;
}

const sha256Hex = (buf) => createHash("sha256").update(buf).digest("hex");

function defaultEntries() {
  const dsp = makeHexagonElf(164);
  return [
    { name: "lib/arm64-v8a/libroar.so", data: makeElf64() },
    { name: "lib/arm64-v8a/libroar_vulkan.so", data: makeElf64() },
    { name: "lib/arm64-v8a/libroar_hexagon.so", data: makeElf64() },
    { name: "lib/x86_64/libroar.so", data: makeElf64({ eMachine: 62 }) },
    { name: "assets/dsp/libggml-htp-v75.so", data: dsp },
    { name: "assets/dsp/libggml-htp-v75.so.sha256", data: `${sha256Hex(dsp)}\n` },
  ];
}

function runCheck(entries, { args = [], env = {} } = {}) {
  const dir = mkdtempSync(join(tmpdir(), "roar-apk-check-test-"));
  const apk = join(dir, "app-release.apk");
  try {
    writeFileSync(apk, makeZip(entries));
    return spawnSync("bash", [script, ...args, apk], {
      cwd: root,
      encoding: "utf8",
      env: { ...process.env, ...env },
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

test("passes on a valid default Hexagon APK", () => {
  const r = runCheck(defaultEntries());
  assert.equal(r.status, 0, r.stderr);
  assert.match(r.stdout, /passed/i);
});

test("passes on a valid --no-hexagon APK", () => {
  const entries = defaultEntries().filter(
    (e) => !e.name.includes("libroar_hexagon.so") && !e.name.startsWith("assets/dsp/"),
  );
  const r = runCheck(entries, { args: ["--no-hexagon"] });
  assert.equal(r.status, 0, r.stderr);
  assert.match(r.stdout, /--no-hexagon/);
});

test("fails when a required arm64 library is missing", () => {
  for (const missing of [
    "lib/arm64-v8a/libroar.so",
    "lib/arm64-v8a/libroar_vulkan.so",
    "lib/arm64-v8a/libroar_hexagon.so",
  ]) {
    const entries = defaultEntries().filter((e) => e.name !== missing);
    const r = runCheck(entries);
    assert.notEqual(r.status, 0, `expected failure when ${missing} is missing`);
    assert.match(r.stderr, new RegExp(`missing ${missing.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`));
  }
});

test("fails when DSP hash does not match assets/dsp/libggml-htp-v75.so.sha256", () => {
  const entries = defaultEntries().map((e) =>
    e.name === "assets/dsp/libggml-htp-v75.so.sha256" ? { ...e, data: "0".repeat(64) + "\n" } : e,
  );
  const r = runCheck(entries);
  assert.notEqual(r.status, 0);
  assert.match(r.stderr, /mismatched DSP hash/i);
});

test("fails when DSP asset has wrong ELF e_machine", () => {
  const badDsp = makeHexagonElf(183); // AArch64 instead of 164 (Hexagon)
  const entries = defaultEntries().map((e) => {
    if (e.name === "assets/dsp/libggml-htp-v75.so") return { ...e, data: badDsp };
    if (e.name === "assets/dsp/libggml-htp-v75.so.sha256") return { ...e, data: `${sha256Hex(badDsp)}\n` };
    return e;
  });
  const r = runCheck(entries);
  assert.notEqual(r.status, 0);
  assert.match(r.stderr, /e_machine=183, expected 164/);
});

test("fails when any native .so library is stored uncompressed", () => {
  const entries = defaultEntries().map((e) =>
    e.name === "lib/arm64-v8a/libroar_vulkan.so" ? { ...e, stored: true } : e,
  );
  const r = runCheck(entries);
  assert.notEqual(r.status, 0);
  assert.match(r.stderr, /uncompressed/);
});

test("fails when any 64-bit Roar .so has PT_LOAD alignment < 16384", () => {
  for (const target of ["lib/arm64-v8a/libroar.so", "lib/arm64-v8a/libroar_vulkan.so", "lib/x86_64/libroar.so"]) {
    const entries = defaultEntries().map((e) =>
      e.name === target ? { ...e, data: makeElf64({ loadAligns: [16384, 4096] }) } : e,
    );
    const r = runCheck(entries);
    assert.notEqual(r.status, 0, `expected failure for 4 KB aligned ${target}`);
    assert.match(r.stderr, /alignment 4096, expected >= 16384/);
  }
});

test("fails when forbidden QNN, ONNX Runtime, libroar_npu.so, or notice files are present", () => {
  const forbiddenPaths = [
    "lib/arm64-v8a/libQnnHtp.so",
    "lib/arm64-v8a/libonnxruntime.so",
    "lib/arm64-v8a/libroar_npu.so",
    "assets/notices/qnn-runtime-2.52.0-NOTICE.txt",
    "assets/notices/onnxruntime-1.29.0-ThirdPartyNotices.txt",
  ];
  for (const badPath of forbiddenPaths) {
    const entries = [...defaultEntries(), { name: badPath, data: "forbidden" }];
    const r = runCheck(entries);
    assert.notEqual(r.status, 0, `expected failure when ${badPath} is present`);
    assert.match(r.stderr, /forbidden/i);
  }
});

test("fails when retired libroar_opencl.so is present under any ABI in both default and --no-hexagon modes", () => {
  const leaked = [
    { name: "lib/arm64-v8a/libroar_opencl.so", data: makeElf64() },
    { name: "lib/x86_64/libroar_opencl.so", data: makeElf64({ eMachine: 62 }) },
    { name: "lib/armeabi-v7a/libroar_opencl.so", data: makeElf64() },
  ];
  const noHexBase = defaultEntries().filter(
    (e) => !e.name.includes("libroar_hexagon.so") && !e.name.startsWith("assets/dsp/"),
  );
  for (const bad of leaked) {
    const rDefault = runCheck([...defaultEntries(), bad]);
    assert.notEqual(rDefault.status, 0, `expected default check failure when ${bad.name} is present`);
    assert.match(rDefault.stderr, /retired OpenCL library libroar_opencl\.so/);

    const rNoHex = runCheck([...noHexBase, bad], { args: ["--no-hexagon"] });
    assert.notEqual(rNoHex.status, 0, `expected --no-hexagon failure when ${bad.name} is present`);
    assert.match(rNoHex.stderr, /retired OpenCL library libroar_opencl\.so/);
  }
});

test("fails when vendor stubs or DSP libraries leak into lib/ in both default and --no-hexagon modes", () => {
  const leaked = [
    { name: "lib/arm64-v8a/libvulkan.so", data: makeElf64() },
    { name: "lib/arm64-v8a/libOpenCL.so", data: makeElf64() },
    { name: "lib/arm64-v8a/libcdsprpc.so", data: makeElf64() },
    { name: "lib/arm64-v8a/libggml-htp-v75.so", data: makeHexagonElf(164) },
  ];
  const noHexBase = defaultEntries().filter(
    (e) => !e.name.includes("libroar_hexagon.so") && !e.name.startsWith("assets/dsp/"),
  );
  for (const bad of leaked) {
    const rDefault = runCheck([...defaultEntries(), bad]);
    assert.notEqual(rDefault.status, 0, `expected default check failure when ${bad.name} is in lib/`);
    assert.match(rDefault.stderr, /forbidden stub or DSP libraries under lib\//);

    const rNoHex = runCheck([...noHexBase, bad], { args: ["--no-hexagon"] });
    assert.notEqual(rNoHex.status, 0, `expected --no-hexagon failure when ${bad.name} is in lib/`);
    assert.match(rNoHex.stderr, /forbidden stub or DSP libraries under lib\//);
  }
});

test("fails with --no-hexagon when Hexagon files are still packaged", () => {
  for (const hexFile of [
    { name: "lib/arm64-v8a/libroar_hexagon.so", data: makeElf64() },
    { name: "assets/dsp/libggml-htp-v75.so", data: makeHexagonElf(164) },
  ]) {
    const base = defaultEntries().filter(
      (e) => !e.name.includes("libroar_hexagon.so") && !e.name.startsWith("assets/dsp/"),
    );
    const r = runCheck([...base, hexFile], { args: ["--no-hexagon"] });
    assert.notEqual(r.status, 0, `expected --no-hexagon failure when ${hexFile.name} is present`);
    assert.match(r.stderr, /still contains Hexagon files/);
  }
});

test("fails when APK exceeds MAX_MB", () => {
  const r = runCheck(defaultEntries(), { env: { MAX_MB: "0" } });
  assert.notEqual(r.status, 0);
  assert.match(r.stderr, /over 0 MB/);
});
