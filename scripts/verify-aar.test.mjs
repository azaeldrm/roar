// Tests scripts/verify-aar.sh with synthetic AARs containing real ELF64
// dynamic symbol/dynamic tables and ELF32 Hexagon DSP binaries (no Android SDK needed).
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { deflateRawSync } from "node:zlib";

const root = fileURLToPath(new URL("..", import.meta.url));
const verifyScript = join(root, "scripts", "verify-aar.sh");
const roarHeaderPath = join(root, "core", "include", "roar.h");

const CRC_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  CRC_TABLE[i] = c >>> 0;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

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
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt16LE(method, 8);
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(payload.length, 18);
    local.writeUInt32LE(raw.length, 22);
    local.writeUInt16LE(nameBuf.length, 26);
    locals.push(local, nameBuf, payload);

    const central = Buffer.alloc(46);
    central.writeUInt32LE(0x02014b50, 0);
    central.writeUInt16LE(20, 4);
    central.writeUInt16LE(20, 6);
    central.writeUInt16LE(method, 10);
    central.writeUInt32LE(crc, 16);
    central.writeUInt32LE(payload.length, 20);
    central.writeUInt32LE(raw.length, 24);
    central.writeUInt16LE(nameBuf.length, 28);
    central.writeUInt32LE(offset, 42);
    centrals.push(central, nameBuf);

    offset += local.length + nameBuf.length + payload.length;
  }
  const centralBuf = Buffer.concat(centrals);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(centralBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  return Buffer.concat([...locals, centralBuf, eocd]);
}

function align8(n) {
  return (n + 7) & ~7;
}

/**
 * Builds a minimal valid ELF64 little-endian shared object with real PT_LOAD,
 * PT_DYNAMIC, DT_HASH, SHT_DYNSYM, SHT_DYNAMIC, and SHT_STRTAB tables.
 * Set stripSections=true to emit e_shnum=0 (program-header-only ELF).
 */
function makeElf64({
  eMachine = 183,
  loadAligns = [16384],
  dtNeeded = ["liblog.so", "libc.so"],
  exportedSyms = ["JNI_OnLoad"],
  importedSyms = [],
  extraBytes = Buffer.alloc(0),
  stripSections = false,
} = {}) {
  const strParts = [Buffer.from([0])];
  const strOff = new Map();
  let strCursor = 1;
  const intern = (s) => {
    if (strOff.has(s)) return strOff.get(s);
    const b = Buffer.from(s + "\0", "utf8");
    strOff.set(s, strCursor);
    strParts.push(b);
    strCursor += b.length;
    return strOff.get(s);
  };
  for (const dep of dtNeeded) intern(dep);
  for (const sym of exportedSyms) intern(sym);
  for (const sym of importedSyms) intern(sym);
  const dynstrBuf = Buffer.concat(strParts);

  const symCount = 1 + exportedSyms.length + importedSyms.length;
  const dynsymBuf = Buffer.alloc(symCount * 24);
  exportedSyms.forEach((sym, idx) => {
    const off = (idx + 1) * 24;
    dynsymBuf.writeUInt32LE(intern(sym), off); // st_name
    dynsymBuf[off + 4] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
    dynsymBuf[off + 5] = 0; // STV_DEFAULT
    dynsymBuf.writeUInt16LE(1, off + 6); // st_shndx (defined)
    dynsymBuf.writeBigUInt64LE(0x1000n, off + 8);
    dynsymBuf.writeBigUInt64LE(4n, off + 16);
  });
  importedSyms.forEach((sym, idx) => {
    const off = (1 + exportedSyms.length + idx) * 24;
    dynsymBuf.writeUInt32LE(intern(sym), off); // st_name
    dynsymBuf[off + 4] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
    dynsymBuf[off + 5] = 0; // STV_DEFAULT
    dynsymBuf.writeUInt16LE(0, off + 6); // st_shndx = SHN_UNDEF (imported)
    dynsymBuf.writeBigUInt64LE(0n, off + 8);
    dynsymBuf.writeBigUInt64LE(0n, off + 16);
  });

  // SysV DT_HASH: nbucket=1, nchain=symCount, buckets[1], chains[symCount]
  const hashBuf = Buffer.alloc((2 + 1 + symCount) * 4);
  hashBuf.writeUInt32LE(1, 0);
  hashBuf.writeUInt32LE(symCount, 4);

  const phnum = loadAligns.length + 1; // PT_LOADs + PT_DYNAMIC
  const phoff = 64;
  const phentsize = 56;
  const dynstrOff = align8(phoff + phnum * phentsize);
  const dynsymOff = align8(dynstrOff + dynstrBuf.length);
  const hashOff = align8(dynsymOff + dynsymBuf.length);
  const dynOff = align8(hashOff + hashBuf.length);

  const dynEntries = [
    ...dtNeeded.map((dep) => [1n, BigInt(intern(dep))]), // DT_NEEDED
    [5n, BigInt(dynstrOff)], // DT_STRTAB
    [6n, BigInt(dynsymOff)], // DT_SYMTAB
    [10n, BigInt(dynstrBuf.length)], // DT_STRSZ
    [11n, 24n], // DT_SYMENT
    [4n, BigInt(hashOff)], // DT_HASH
    [0n, 0n], // DT_NULL
  ];
  const dynBuf = Buffer.alloc(dynEntries.length * 16);
  dynEntries.forEach(([tag, val], i) => {
    dynBuf.writeBigInt64LE(tag, i * 16);
    dynBuf.writeBigUInt64LE(val, i * 16 + 8);
  });

  const extraOff = align8(dynOff + dynBuf.length);
  const afterExtra = align8(extraOff + extraBytes.length);
  const shnum = stripSections ? 0 : 4;
  const shoff = stripSections ? 0 : afterExtra;
  const totalSize = stripSections ? afterExtra : shoff + shnum * 64;

  const buf = Buffer.alloc(totalSize);
  buf[0] = 0x7f;
  buf[1] = 0x45;
  buf[2] = 0x4c;
  buf[3] = 0x46;
  buf[4] = 2; // ELFCLASS64
  buf[5] = 1; // ELFDATA2LSB
  buf[6] = 1; // EV_CURRENT
  buf.writeUInt16LE(3, 16); // ET_DYN
  buf.writeUInt16LE(eMachine, 18);
  buf.writeUInt32LE(1, 20);
  buf.writeBigUInt64LE(BigInt(phoff), 32);
  buf.writeBigUInt64LE(BigInt(shoff), 40);
  buf.writeUInt16LE(64, 52);
  buf.writeUInt16LE(phentsize, 54);
  buf.writeUInt16LE(phnum, 56);
  buf.writeUInt16LE(64, 58);
  buf.writeUInt16LE(shnum, 60);

  loadAligns.forEach((align, i) => {
    const off = phoff + i * phentsize;
    buf.writeUInt32LE(1, off); // PT_LOAD
    buf.writeUInt32LE(5, off + 4); // PF_R | PF_X
    buf.writeBigUInt64LE(0n, off + 8); // p_offset
    buf.writeBigUInt64LE(0n, off + 16); // p_vaddr
    buf.writeBigUInt64LE(0n, off + 24); // p_paddr
    buf.writeBigUInt64LE(BigInt(totalSize), off + 32); // p_filesz
    buf.writeBigUInt64LE(BigInt(totalSize), off + 40); // p_memsz
    buf.writeBigUInt64LE(BigInt(align), off + 48); // p_align
  });

  // PT_DYNAMIC
  const ptDynOff = phoff + loadAligns.length * phentsize;
  buf.writeUInt32LE(2, ptDynOff);
  buf.writeUInt32LE(6, ptDynOff + 4);
  buf.writeBigUInt64LE(BigInt(dynOff), ptDynOff + 8);
  buf.writeBigUInt64LE(BigInt(dynOff), ptDynOff + 16);
  buf.writeBigUInt64LE(BigInt(dynOff), ptDynOff + 24);
  buf.writeBigUInt64LE(BigInt(dynBuf.length), ptDynOff + 32);
  buf.writeBigUInt64LE(BigInt(dynBuf.length), ptDynOff + 40);
  buf.writeBigUInt64LE(8n, ptDynOff + 48);

  dynstrBuf.copy(buf, dynstrOff);
  dynsymBuf.copy(buf, dynsymOff);
  hashBuf.copy(buf, hashOff);
  dynBuf.copy(buf, dynOff);
  extraBytes.copy(buf, extraOff);

  if (!stripSections) {
    const writeShdr = (idx, { type, offset, size, link = 0, entsize = 0 }) => {
      const o = shoff + idx * 64;
      buf.writeUInt32LE(type, o + 4);
      buf.writeBigUInt64LE(BigInt(offset), o + 24);
      buf.writeBigUInt64LE(BigInt(size), o + 32);
      buf.writeUInt32LE(link, o + 40);
      buf.writeBigUInt64LE(BigInt(entsize), o + 56);
    };
    writeShdr(0, { type: 0, offset: 0, size: 0 });
    writeShdr(1, { type: 3, offset: dynstrOff, size: dynstrBuf.length }); // SHT_STRTAB
    writeShdr(2, { type: 11, offset: dynsymOff, size: dynsymBuf.length, link: 1, entsize: 24 }); // SHT_DYNSYM
    writeShdr(3, { type: 6, offset: dynOff, size: dynBuf.length, link: 1, entsize: 16 }); // SHT_DYNAMIC
  }

  return buf;
}

function makeHexagonElf(eMachine = 164, extraBytes = Buffer.alloc(0)) {
  const hdr = Buffer.alloc(64);
  hdr[0] = 0x7f;
  hdr[1] = 0x45;
  hdr[2] = 0x4c;
  hdr[3] = 0x46;
  hdr[4] = 1; // ELFCLASS32
  hdr[5] = 1; // ELFDATA2LSB
  hdr[6] = 1;
  hdr.writeUInt16LE(3, 16); // ET_DYN
  hdr.writeUInt16LE(eMachine, 18);
  return Buffer.concat([hdr, extraBytes]);
}

function parseRoarHeaderFuncs() {
  let text = readFileSync(roarHeaderPath, "utf8");
  text = text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*/g, "");
  text = text.replace(/^[ \t]*#(?:[^\n\\]|\\.)*(?:\n|$)/gm, "\n");
  const funcs = new Set();
  for (const stmt of text.split(";")) {
    if (/\btypedef\b/.test(stmt)) continue;
    const m = /\b(roar_[A-Za-z0-9_]+)\s*\)?\s*\(/.exec(stmt.replace(/\{[^{}]*\}/g, ""));
    if (m) funcs.add(m[1]);
  }
  return [...funcs];
}

const ROAR_FUNCS = parseRoarHeaderFuncs();
const sha256Hex = (buf) => createHash("sha256").update(buf).digest("hex");

const VALID_MANIFEST = `<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android">
  <application>
    <uses-native-library android:name="libcdsprpc.so" android:required="false" />
  </application>
</manifest>
`;

const VALID_PROGUARD = `
-keepclasseswithmembernames class dev.azaeldrm.roar.Core { native <methods>; }
-keepclasseswithmembernames class dev.azaeldrm.roar.SpeechCpu { native <methods>; }
-keepclasseswithmembernames class dev.azaeldrm.roar.SpeechVulkan { native <methods>; }
-keepclasseswithmembernames class dev.azaeldrm.roar.SpeechHexagon { native <methods>; }
`;

function makeClassesJar(extra = []) {
  return makeZip([
    { name: "dev/azaeldrm/roar/Core.class", data: Buffer.from("CAFEBABE", "utf8") },
    { name: "META-INF/roar/LICENSE", data: "MIT License\n" },
    { name: "META-INF/roar/NOTICE", data: "Roar Third-Party Notices\n" },
    { name: "META-INF/roar/LICENSES.md", data: "# Licenses\n" },
    ...extra,
  ]);
}

function defaultAarEntries({ hexagon = true, stripSections = false } = {}) {
  const roarSyms = [...ROAR_FUNCS, "Java_dev_azaeldrm_roar_Core_abiVersion", "Java_dev_azaeldrm_roar_SpeechCpu_load"];
  const vulkanSyms = [
    ...ROAR_FUNCS,
    "Java_dev_azaeldrm_roar_SpeechVulkan_load",
    "Java_dev_azaeldrm_roar_SpeechVulkan_free",
  ];
  const hexSyms = [
    ...ROAR_FUNCS,
    "Java_dev_azaeldrm_roar_SpeechHexagon_load",
    "Java_dev_azaeldrm_roar_SpeechHexagon_free",
  ];
  // Include a legitimate Android /data/local/tmp/ string to verify it does not false-positive as /tmp/.
  const benignDevicePath = Buffer.from("\0/data/local/tmp/roar-dsp\0", "utf8");
  const dsp = makeHexagonElf(164, benignDevicePath);

  const entries = [
    { name: "AndroidManifest.xml", data: VALID_MANIFEST },
    { name: "proguard.txt", data: VALID_PROGUARD },
    { name: "classes.jar", data: makeClassesJar() },
    {
      name: "jni/arm64-v8a/libroar.so",
      data: makeElf64({ eMachine: 183, exportedSyms: roarSyms, extraBytes: benignDevicePath, stripSections }),
    },
    {
      name: "jni/arm64-v8a/libroar_vulkan.so",
      data: makeElf64({ eMachine: 183, dtNeeded: ["libvulkan.so", "liblog.so"], exportedSyms: vulkanSyms, stripSections }),
    },
    {
      name: "jni/x86_64/libroar.so",
      data: makeElf64({ eMachine: 62, exportedSyms: roarSyms, stripSections }),
    },
  ];

  if (hexagon) {
    entries.push(
      {
        name: "jni/arm64-v8a/libroar_hexagon.so",
        data: makeElf64({
          eMachine: 183,
          dtNeeded: ["libvulkan.so", "libcdsprpc.so", "liblog.so"],
          exportedSyms: hexSyms,
          stripSections,
        }),
      },
      { name: "assets/dsp/libggml-htp-v75.so", data: dsp },
      { name: "assets/dsp/libggml-htp-v75.so.sha256", data: `${sha256Hex(dsp)}\n` },
    );
  }
  return entries;
}

function runVerify(entries, { args = [] } = {}) {
  const dir = mkdtempSync(join(tmpdir(), "roar-verify-aar-test-"));
  const aar = join(dir, "roar-android-v0.1.0.aar");
  try {
    writeFileSync(aar, makeZip(entries));
    return spawnSync("bash", [verifyScript, ...args, aar], {
      cwd: root,
      encoding: "utf8",
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

test("passes on a valid default Hexagon AAR (and allows /data/local/tmp/)", () => {
  const r = runVerify(defaultAarEntries());
  assert.equal(r.status, 0, r.stderr);
  assert.match(r.stdout, /AAR verification PASSED/);
});

test("passes on a valid --no-hexagon AAR", () => {
  const r = runVerify(defaultAarEntries({ hexagon: false }), { args: ["--no-hexagon"] });
  assert.equal(r.status, 0, r.stderr);
  assert.match(r.stdout, /--no-hexagon mode verified/);
});

test("passes on ELF64 libraries with stripped section headers (program-header fallback)", () => {
  const r = runVerify(defaultAarEntries({ stripSections: true }));
  assert.equal(r.status, 0, r.stderr);
  assert.match(r.stdout, /AAR verification PASSED/);
});

test("--self-test passes on a synthetic default Hexagon AAR", () => {
  const r = runVerify(defaultAarEntries(), { args: ["--self-test"] });
  assert.equal(r.status, 0, `${r.stdout}\n${r.stderr}`);
  assert.match(r.stdout, /verify-aar\.sh --self-test PASSED/);
});

test("--self-test passes on a synthetic --no-hexagon AAR", () => {
  const r = runVerify(defaultAarEntries({ hexagon: false }), { args: ["--no-hexagon", "--self-test"] });
  assert.equal(r.status, 0, `${r.stdout}\n${r.stderr}`);
  assert.match(r.stdout, /verify-aar\.sh --self-test PASSED/);
});

test("collects multiple errors before exiting 1", () => {
  const entries = defaultAarEntries()
    .filter((e) => e.name !== "proguard.txt" && e.name !== "jni/x86_64/libroar.so")
    .map((e) =>
      e.name === "classes.jar"
        ? {
            ...e,
            data: makeZip([
              { name: "META-INF/roar/LICENSE", data: "MIT\n" },
              { name: "META-INF/roar/LICENSES.md", data: "# Licenses\n" },
            ]),
          }
        : e,
    );
  const r = runVerify(entries);
  assert.notEqual(r.status, 0);
  assert.match(r.stderr, /Missing proguard\.txt/);
  assert.match(r.stderr, /Missing required native library: jni\/x86_64\/libroar\.so/);
  assert.match(r.stderr, /Missing attribution file in classes\.jar: META-INF\/roar\/NOTICE/);
});

test("rejects forbidden proprietary/legacy entries in AAR and in classes.jar", () => {
  const badAarPaths = [
    "jni/arm64-v8a/libQnnHtp.so",
    "jni/arm64-v8a/libonnxruntime.so",
    "jni/arm64-v8a/libroar_npu.so",
    "assets/qaihub-model.bin",
    "jni/arm64-v8a/libSNPE.so",
    "jni/arm64-v8a/liblitert.so",
    "assets/notices/qnn-runtime-NOTICE.txt",
  ];
  for (const bad of badAarPaths) {
    const r = runVerify([...defaultAarEntries(), { name: bad, data: makeElf64() }]);
    assert.notEqual(r.status, 0, `expected failure for ${bad}`);
    assert.match(r.stderr, /Forbidden proprietary\/legacy entry in AAR/);
  }

  const badJarEntries = defaultAarEntries().map((e) =>
    e.name === "classes.jar"
      ? { ...e, data: makeClassesJar([{ name: "com/microsoft/onnxruntime/OrtSession.class", data: "x" }]) }
      : e,
  );
  const rJar = runVerify(badJarEntries);
  assert.notEqual(rJar.status, 0);
  assert.match(rJar.stderr, /Forbidden proprietary\/legacy entry in classes\.jar/);
});

test("rejects leaked driver stubs, DSP binaries, and libc++_shared.so under jni/", () => {
  for (const leaked of [
    "jni/arm64-v8a/libvulkan.so",
    "jni/arm64-v8a/libOpenCL.so",
    "jni/arm64-v8a/libcdsprpc.so",
    "jni/arm64-v8a/libggml-htp-v75.so",
    "jni/arm64-v8a/libc++_shared.so",
  ]) {
    const r = runVerify([...defaultAarEntries(), { name: leaked, data: makeElf64() }]);
    assert.notEqual(r.status, 0, `expected failure for ${leaked}`);
    assert.match(r.stderr, /Leaked driver stub or DSP\/STL library under jni\//);
  }
  const rVulkanAnywhere = runVerify([...defaultAarEntries(), { name: "assets/libvulkan.so", data: makeElf64() }]);
  assert.notEqual(rVulkanAnywhere.status, 0);
  assert.match(rVulkanAnywhere.stderr, /Leaked driver stub library in AAR: assets\/libvulkan\.so/);
});

test("rejects retired libroar_opencl.so under any ABI in default and --no-hexagon modes", () => {
  for (const leaked of [
    "jni/arm64-v8a/libroar_opencl.so",
    "jni/x86_64/libroar_opencl.so",
    "jni/armeabi-v7a/libroar_opencl.so",
    "assets/libroar_opencl.so",
  ]) {
    const rDefault = runVerify([...defaultAarEntries(), { name: leaked, data: makeElf64() }]);
    assert.notEqual(rDefault.status, 0, `expected failure for ${leaked}`);
    assert.match(rDefault.stderr, /Retired OpenCL library libroar_opencl\.so/);

    const rNoHex = runVerify([...defaultAarEntries({ hexagon: false }), { name: leaked, data: makeElf64() }], {
      args: ["--no-hexagon"],
    });
    assert.notEqual(rNoHex.status, 0, `expected --no-hexagon failure for ${leaked}`);
    assert.match(rNoHex.stderr, /Retired OpenCL library libroar_opencl\.so/);
  }
});

test("rejects unsupported ABIs, ELF32 binaries under jni/, and wrong e_machine", () => {
  const rAbi = runVerify([...defaultAarEntries(), { name: "jni/armeabi-v7a/libroar.so", data: makeElf64() }]);
  assert.notEqual(rAbi.status, 0);
  assert.match(rAbi.stderr, /Unsupported ABI/);

  const rElf32 = runVerify(
    defaultAarEntries().map((e) => (e.name === "jni/arm64-v8a/libroar_vulkan.so" ? { ...e, data: makeHexagonElf(40) } : e)),
  );
  assert.notEqual(rElf32.status, 0);
  assert.match(rElf32.stderr, /Forbidden ELF32 binary under jni\//);

  const rArch = runVerify(
    defaultAarEntries().map((e) => (e.name === "jni/x86_64/libroar.so" ? { ...e, data: makeElf64({ eMachine: 183 }) } : e)),
  );
  assert.notEqual(rArch.status, 0);
  assert.match(rArch.stderr, /expected ELF64 little-endian x86-64/);
});

test("rejects truncated/garbage ELF cleanly without Python traceback", () => {
  for (const garbage of [Buffer.from("not-an-elf"), Buffer.from([0x7f, 0x45, 0x4c, 0x46, 2, 1, 1, 0, 0, 0])]) {
    const entries = defaultAarEntries().map((e) => (e.name === "jni/x86_64/libroar.so" ? { ...e, data: garbage } : e));
    const r = runVerify(entries);
    assert.notEqual(r.status, 0);
    assert.doesNotMatch(r.stderr, /Traceback/);
    assert.match(r.stderr, /Invalid ELF binary under jni\//);
  }
});

test("rejects 4 KB PT_LOAD alignment, host-path DT_NEEDED, and libc++_shared.so DT_NEEDED", () => {
  const roarSyms = [...ROAR_FUNCS, "Java_dev_azaeldrm_roar_Core_abiVersion"];
  const rAlign = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "jni/arm64-v8a/libroar.so"
        ? { ...e, data: makeElf64({ eMachine: 183, loadAligns: [16384, 4096], exportedSyms: roarSyms }) }
        : e,
    ),
  );
  assert.notEqual(rAlign.status, 0);
  assert.match(rAlign.stderr, /alignment 4096, expected >= 16384/);

  const rHostPath = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "jni/arm64-v8a/libroar.so"
        ? { ...e, data: makeElf64({ eMachine: 183, dtNeeded: ["/usr/lib/libfoo.so"], exportedSyms: roarSyms }) }
        : e,
    ),
  );
  assert.notEqual(rHostPath.status, 0);
  assert.match(rHostPath.stderr, /DT_NEEDED contains host path/);

  const rLibcxx = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "jni/arm64-v8a/libroar.so"
        ? { ...e, data: makeElf64({ eMachine: 183, dtNeeded: ["libc++_shared.so"], exportedSyms: roarSyms }) }
        : e,
    ),
  );
  assert.notEqual(rLibcxx.status, 0);
  assert.match(rLibcxx.stderr, /depends on libc\+\+_shared\.so/);
});

test("rejects build-machine path leaks in native libraries and in DSP binary", () => {
  for (const leak of ["/srv/code/roar/x.cpp", "/home/alice/x.cpp", "/Users/bob/x.cpp", "/tmp/build/x.cpp", "/github/workspace/x.cpp"]) {
    const entries = defaultAarEntries().map((e) =>
      e.name === "jni/arm64-v8a/libroar.so" ? { ...e, data: Buffer.concat([e.data, Buffer.from(`\0${leak}\0`)]) } : e,
    );
    const r = runVerify(entries);
    assert.notEqual(r.status, 0, `expected path leak rejection for ${leak}`);
    assert.match(r.stderr, /build-machine path leak/);
  }

  const badDsp = makeHexagonElf(164, Buffer.from("\0/tmp/dsp-build/htp.c\0"));
  const dspEntries = defaultAarEntries().map((e) => {
    if (e.name === "assets/dsp/libggml-htp-v75.so") return { ...e, data: badDsp };
    if (e.name === "assets/dsp/libggml-htp-v75.so.sha256") return { ...e, data: `${sha256Hex(badDsp)}\n` };
    return e;
  });
  const rDsp = runVerify(dspEntries);
  assert.notEqual(rDsp.status, 0);
  assert.match(rDsp.stderr, /assets\/dsp\/libggml-htp-v75\.so: contains build-machine path leak/);
});

test("rejects DSP hash mismatch, wrong DSP arch, and Hexagon files in --no-hexagon mode", () => {
  const rHash = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "assets/dsp/libggml-htp-v75.so.sha256" ? { ...e, data: "a".repeat(64) + "\n" } : e,
    ),
  );
  assert.notEqual(rHash.status, 0);
  assert.match(rHash.stderr, /SHA-256 mismatch/);

  const badDsp = makeHexagonElf(183);
  const rArch = runVerify(
    defaultAarEntries().map((e) => {
      if (e.name === "assets/dsp/libggml-htp-v75.so") return { ...e, data: badDsp };
      if (e.name === "assets/dsp/libggml-htp-v75.so.sha256") return { ...e, data: `${sha256Hex(badDsp)}\n` };
      return e;
    }),
  );
  assert.notEqual(rArch.status, 0);
  assert.match(rArch.stderr, /expected ELF32 little-endian Hexagon/);

  const rNoHex = runVerify(defaultAarEntries({ hexagon: true }), { args: ["--no-hexagon"] });
  assert.notEqual(rNoHex.status, 0);
  assert.match(rNoHex.stderr, /--no-hexagon must not contain Hexagon file/);
});

test("rejects manifest, proguard, and attribution violations", () => {
  const rManifest = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "AndroidManifest.xml"
        ? { ...e, data: '<manifest xmlns:android="http://schemas.android.com/apk/res/android"><application /></manifest>' }
        : e,
    ),
  );
  assert.notEqual(rManifest.status, 0);
  assert.match(rManifest.stderr, /libcdsprpc\.so/);

  const rManifestOpencl = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "AndroidManifest.xml"
        ? {
            ...e,
            data: `<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android">
  <application>
    <uses-native-library android:name="libOpenCL.so" android:required="false" />
    <uses-native-library android:name="libcdsprpc.so" android:required="false" />
  </application>
</manifest>
`,
          }
        : e,
    ),
  );
  assert.notEqual(rManifestOpencl.status, 0);
  assert.match(rManifestOpencl.stderr, /must not declare retired.*libOpenCL\.so/);

  const rPg = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "proguard.txt" ? { ...e, data: "-keep class dev.azaeldrm.roar.Core { *; }\n" } : e,
    ),
  );
  assert.notEqual(rPg.status, 0);
  assert.match(rPg.stderr, /SpeechCpu/);
  assert.match(rPg.stderr, /SpeechVulkan/);
  assert.match(rPg.stderr, /SpeechHexagon/);

  const rPgStaleOpencl = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "proguard.txt"
        ? {
            ...e,
            data: `${VALID_PROGUARD}-keepclasseswithmembernames class dev.azaeldrm.roar.SpeechOpencl { native <methods>; }\n`,
          }
        : e,
    ),
  );
  assert.notEqual(rPgStaleOpencl.status, 0);
  assert.match(rPgStaleOpencl.stderr, /must not keep retired dev\.azaeldrm\.roar\.SpeechOpencl/);

  const rEmptyNotice = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "classes.jar"
        ? {
            ...e,
            data: makeZip([
              { name: "META-INF/roar/LICENSE", data: "MIT\n" },
              { name: "META-INF/roar/NOTICE", data: "   \n" },
              { name: "META-INF/roar/LICENSES.md", data: "# Licenses\n" },
            ]),
          }
        : e,
    ),
  );
  assert.notEqual(rEmptyNotice.status, 0);
  assert.match(rEmptyNotice.stderr, /Empty attribution file in classes\.jar: META-INF\/roar\/NOTICE/);
});

test("enforces exact export rules for libroar.so, libroar_vulkan.so, libroar_hexagon.so, and non-empty header", () => {
  // Missing one roar_* symbol from libroar.so, libroar_vulkan.so, and libroar_hexagon.so
  const missingSyms = [...ROAR_FUNCS.slice(1), "Java_dev_azaeldrm_roar_Core_abiVersion"];
  const rMissing = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "jni/arm64-v8a/libroar.so" ? { ...e, data: makeElf64({ eMachine: 183, exportedSyms: missingSyms }) } : e,
    ),
  );
  assert.notEqual(rMissing.status, 0);
  assert.match(rMissing.stderr, /missing exported roar_\* C ABI symbols/);

  const rMissingVk = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "jni/arm64-v8a/libroar_vulkan.so"
        ? { ...e, data: makeElf64({ eMachine: 183, dtNeeded: ["libvulkan.so", "liblog.so"], exportedSyms: missingSyms }) }
        : e,
    ),
  );
  assert.notEqual(rMissingVk.status, 0);
  assert.match(rMissingVk.stderr, /libroar_vulkan\.so: missing exported roar_\* C ABI symbols/);

  const rMissingHex = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "jni/arm64-v8a/libroar_hexagon.so"
        ? {
            ...e,
            data: makeElf64({
              eMachine: 183,
              dtNeeded: ["libvulkan.so", "libcdsprpc.so", "liblog.so"],
              exportedSyms: missingSyms,
            }),
          }
        : e,
    ),
  );
  assert.notEqual(rMissingHex.status, 0);
  assert.match(rMissingHex.stderr, /libroar_hexagon\.so: missing exported roar_\* C ABI symbols/);

  // Unexpected extra symbol in libroar.so, libroar_vulkan.so, and libroar_hexagon.so
  const extraSyms = [...ROAR_FUNCS, "Java_dev_azaeldrm_roar_Core_abiVersion", "ggml_internal_leak"];
  const rExtra = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "jni/arm64-v8a/libroar.so" ? { ...e, data: makeElf64({ eMachine: 183, exportedSyms: extraSyms }) } : e,
    ),
  );
  assert.notEqual(rExtra.status, 0);
  assert.match(rExtra.stderr, /exports unexpected dynamic symbols.*ggml_internal_leak/);

  const rExtraVk = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "jni/arm64-v8a/libroar_vulkan.so"
        ? { ...e, data: makeElf64({ eMachine: 183, dtNeeded: ["libvulkan.so", "liblog.so"], exportedSyms: extraSyms }) }
        : e,
    ),
  );
  assert.notEqual(rExtraVk.status, 0);
  assert.match(rExtraVk.stderr, /libroar_vulkan\.so: exports unexpected dynamic symbols.*ggml_internal_leak/);

  const rExtraHex = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "jni/arm64-v8a/libroar_hexagon.so"
        ? {
            ...e,
            data: makeElf64({
              eMachine: 183,
              dtNeeded: ["libvulkan.so", "libcdsprpc.so", "liblog.so"],
              exportedSyms: extraSyms,
            }),
          }
        : e,
    ),
  );
  assert.notEqual(rExtraHex.status, 0);
  assert.match(rExtraHex.stderr, /libroar_hexagon\.so: exports unexpected dynamic symbols.*ggml_internal_leak/);

  // Header with only comments and typedefs -> zero prototypes parsed is an error
  const dir = mkdtempSync(join(tmpdir(), "roar-empty-hdr-"));
  const emptyHdr = join(dir, "empty.h");
  try {
    writeFileSync(emptyHdr, "/* roar_fake_in_comment(void); */\ntypedef void (*roar_cb_fn)(void);\n");
    const rHdr = runVerify(defaultAarEntries(), { args: ["--header", emptyHdr] });
    assert.notEqual(rHdr.status, 0);
    assert.match(rHdr.stderr, /No roar_\* function prototypes parsed/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("rejects missing vulkan library, vulkan library in x86_64, wrong per-library DT_NEEDED, and forbidden imports", () => {
  // Missing libroar_vulkan.so
  const rMissingVk = runVerify(defaultAarEntries().filter((e) => e.name !== "jni/arm64-v8a/libroar_vulkan.so"));
  assert.notEqual(rMissingVk.status, 0);
  assert.match(rMissingVk.stderr, /Missing required native library: jni\/arm64-v8a\/libroar_vulkan\.so/);

  // libroar_vulkan.so packaged in x86_64
  const vkEntry = defaultAarEntries().find((e) => e.name === "jni/arm64-v8a/libroar_vulkan.so");
  const rVkX86 = runVerify([...defaultAarEntries(), { name: "jni/x86_64/libroar_vulkan.so", data: vkEntry.data }]);
  assert.notEqual(rVkX86.status, 0);
  assert.match(rVkX86.stderr, /Unexpected native library under jni\/x86_64\/: jni\/x86_64\/libroar_vulkan\.so/);

  // libroar_hexagon.so with disallowed libOpenCL.so
  const hexSyms = [...ROAR_FUNCS, "Java_dev_azaeldrm_roar_SpeechHexagon_load"];
  const rHexOpencl = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "jni/arm64-v8a/libroar_hexagon.so"
        ? {
            ...e,
            data: makeElf64({
              eMachine: 183,
              dtNeeded: ["libOpenCL.so", "libvulkan.so", "libcdsprpc.so", "liblog.so"],
              exportedSyms: hexSyms,
            }),
          }
        : e,
    ),
  );
  assert.notEqual(rHexOpencl.status, 0);
  assert.match(rHexOpencl.stderr, /libroar_hexagon\.so: disallowed DT_NEEDED entry: libOpenCL\.so/);

  // libroar_vulkan.so without required libvulkan.so
  const vkSyms = [...ROAR_FUNCS, "Java_dev_azaeldrm_roar_SpeechVulkan_load"];
  const rVkNoVulkan = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "jni/arm64-v8a/libroar_vulkan.so"
        ? { ...e, data: makeElf64({ eMachine: 183, dtNeeded: ["liblog.so", "libc.so"], exportedSyms: vkSyms }) }
        : e,
    ),
  );
  assert.notEqual(rVkNoVulkan.status, 0);
  assert.match(rVkNoVulkan.stderr, /libroar_vulkan\.so: missing required DT_NEEDED entry: libvulkan\.so/);

  // libroar.so with disallowed libvulkan.so
  const roarSyms = [...ROAR_FUNCS, "Java_dev_azaeldrm_roar_Core_abiVersion"];
  const rCpuVulkan = runVerify(
    defaultAarEntries().map((e) =>
      e.name === "jni/arm64-v8a/libroar.so"
        ? { ...e, data: makeElf64({ eMachine: 183, dtNeeded: ["libvulkan.so", "liblog.so"], exportedSyms: roarSyms }) }
        : e,
    ),
  );
  assert.notEqual(rCpuVulkan.status, 0);
  assert.match(rCpuVulkan.stderr, /libroar\.so: disallowed DT_NEEDED entry: libvulkan\.so/);

  // Forbidden imports (dlopen, fork, system) in native library (both normal and section-stripped ELFs)
  for (const sym of ["dlopen", "fork", "system"]) {
    const rImp = runVerify(
      defaultAarEntries().map((e) =>
        e.name === "jni/arm64-v8a/libroar_vulkan.so"
          ? {
              ...e,
              data: makeElf64({
                eMachine: 183,
                dtNeeded: ["libvulkan.so", "liblog.so"],
                exportedSyms: vkSyms,
                importedSyms: [sym],
              }),
            }
          : e,
      ),
    );
    assert.notEqual(rImp.status, 0, `expected forbidden import failure for ${sym}`);
    assert.match(rImp.stderr, new RegExp(`libroar_vulkan\\.so: imports forbidden symbol\\(s\\):.*${sym}`));
  }

  const rStrippedImp = runVerify(
    defaultAarEntries({ stripSections: true }).map((e) =>
      e.name === "jni/arm64-v8a/libroar_vulkan.so"
        ? {
            ...e,
            data: makeElf64({
              eMachine: 183,
              dtNeeded: ["libvulkan.so", "liblog.so"],
              exportedSyms: vkSyms,
              importedSyms: ["dlopen"],
              stripSections: true,
            }),
          }
        : e,
    ),
  );
  assert.notEqual(rStrippedImp.status, 0);
  assert.match(rStrippedImp.stderr, /libroar_vulkan\.so: imports forbidden symbol\(s\):.*dlopen/);
});
