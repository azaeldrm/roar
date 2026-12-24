// Tests scripts/package-release.sh (and build-aar.sh preflight checks) with
// synthetic verified AARs and Maven zips (no Android SDK or native rebuild required).
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { deflateRawSync } from "node:zlib";

const root = fileURLToPath(new URL("..", import.meta.url));
const packageScript = join(root, "scripts", "package-release.sh");
const buildAarScript = join(root, "scripts", "build-aar.sh");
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
  for (const { name, data } of entries) {
    const nameBuf = Buffer.from(name, "utf8");
    const raw = Buffer.isBuffer(data) ? data : Buffer.from(data, "utf8");
    const payload = deflateRawSync(raw);
    const crc = crc32(raw);

    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt16LE(8, 8);
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(payload.length, 18);
    local.writeUInt32LE(raw.length, 22);
    local.writeUInt16LE(nameBuf.length, 26);
    locals.push(local, nameBuf, payload);

    const central = Buffer.alloc(46);
    central.writeUInt32LE(0x02014b50, 0);
    central.writeUInt16LE(20, 4);
    central.writeUInt16LE(20, 6);
    central.writeUInt16LE(8, 10);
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

function makeElf64({ eMachine = 183, dtNeeded = ["liblog.so"], exportedSyms = ["JNI_OnLoad"] } = {}) {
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
  const dynstrBuf = Buffer.concat(strParts);

  const dynsymBuf = Buffer.alloc((1 + exportedSyms.length) * 24);
  exportedSyms.forEach((sym, idx) => {
    const off = (idx + 1) * 24;
    dynsymBuf.writeUInt32LE(intern(sym), off);
    dynsymBuf[off + 4] = (1 << 4) | 2;
    dynsymBuf.writeUInt16LE(1, off + 6);
    dynsymBuf.writeBigUInt64LE(0x1000n, off + 8);
    dynsymBuf.writeBigUInt64LE(4n, off + 16);
  });

  const phoff = 64;
  const phentsize = 56;
  const dynstrOff = align8(phoff + 2 * phentsize);
  const dynsymOff = align8(dynstrOff + dynstrBuf.length);
  const dynOff = align8(dynsymOff + dynsymBuf.length);
  const dynEntries = [...dtNeeded.map((dep) => [1n, BigInt(intern(dep))]), [0n, 0n]];
  const dynBuf = Buffer.alloc(dynEntries.length * 16);
  dynEntries.forEach(([tag, val], i) => {
    dynBuf.writeBigInt64LE(tag, i * 16);
    dynBuf.writeBigUInt64LE(val, i * 16 + 8);
  });

  const shoff = align8(dynOff + dynBuf.length);
  const totalSize = shoff + 4 * 64;
  const buf = Buffer.alloc(totalSize);
  buf[0] = 0x7f;
  buf[1] = 0x45;
  buf[2] = 0x4c;
  buf[3] = 0x46;
  buf[4] = 2;
  buf[5] = 1;
  buf[6] = 1;
  buf.writeUInt16LE(3, 16);
  buf.writeUInt16LE(eMachine, 18);
  buf.writeUInt32LE(1, 20);
  buf.writeBigUInt64LE(BigInt(phoff), 32);
  buf.writeBigUInt64LE(BigInt(shoff), 40);
  buf.writeUInt16LE(64, 52);
  buf.writeUInt16LE(phentsize, 54);
  buf.writeUInt16LE(2, 56);
  buf.writeUInt16LE(64, 58);
  buf.writeUInt16LE(4, 60);

  // PT_LOAD (16 KB aligned)
  buf.writeUInt32LE(1, phoff);
  buf.writeUInt32LE(5, phoff + 4);
  buf.writeBigUInt64LE(BigInt(totalSize), phoff + 32);
  buf.writeBigUInt64LE(BigInt(totalSize), phoff + 40);
  buf.writeBigUInt64LE(16384n, phoff + 48);

  // PT_DYNAMIC
  const ptDynOff = phoff + phentsize;
  buf.writeUInt32LE(2, ptDynOff);
  buf.writeBigUInt64LE(BigInt(dynOff), ptDynOff + 8);
  buf.writeBigUInt64LE(BigInt(dynBuf.length), ptDynOff + 32);
  buf.writeBigUInt64LE(8n, ptDynOff + 48);

  dynstrBuf.copy(buf, dynstrOff);
  dynsymBuf.copy(buf, dynsymOff);
  dynBuf.copy(buf, dynOff);

  const writeShdr = (idx, { type, offset, size, link = 0, entsize = 0 }) => {
    const o = shoff + idx * 64;
    buf.writeUInt32LE(type, o + 4);
    buf.writeBigUInt64LE(BigInt(offset), o + 24);
    buf.writeBigUInt64LE(BigInt(size), o + 32);
    buf.writeUInt32LE(link, o + 40);
    buf.writeBigUInt64LE(BigInt(entsize), o + 56);
  };
  writeShdr(0, { type: 0, offset: 0, size: 0 });
  writeShdr(1, { type: 3, offset: dynstrOff, size: dynstrBuf.length });
  writeShdr(2, { type: 11, offset: dynsymOff, size: dynsymBuf.length, link: 1, entsize: 24 });
  writeShdr(3, { type: 6, offset: dynOff, size: dynBuf.length, link: 1, entsize: 16 });
  return buf;
}

function makeHexagonElf() {
  const buf = Buffer.alloc(64);
  buf[0] = 0x7f;
  buf[1] = 0x45;
  buf[2] = 0x4c;
  buf[3] = 0x46;
  buf[4] = 1;
  buf[5] = 1;
  buf[6] = 1;
  buf.writeUInt16LE(3, 16);
  buf.writeUInt16LE(164, 18);
  return buf;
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

function makeSyntheticAar({ valid = true, includeOpencl = false } = {}) {
  const roarSyms = [...ROAR_FUNCS, "Java_dev_azaeldrm_roar_Core_abiVersion"];
  const dsp = makeHexagonElf();
  const entries = [
    {
      name: "AndroidManifest.xml",
      data: `<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android">
  <application>
    <uses-native-library android:name="libcdsprpc.so" android:required="false" />
  </application>
</manifest>
`,
    },
    {
      name: "classes.jar",
      data: makeZip([
        { name: "dev/azaeldrm/roar/Core.class", data: "class" },
        { name: "META-INF/roar/LICENSE", data: "MIT\n" },
        { name: "META-INF/roar/NOTICE", data: "Notice\n" },
        { name: "META-INF/roar/LICENSES.md", data: "# Licenses\n" },
      ]),
    },
    { name: "jni/arm64-v8a/libroar.so", data: makeElf64({ eMachine: 183, exportedSyms: roarSyms }) },
    {
      name: "jni/arm64-v8a/libroar_vulkan.so",
      data: makeElf64({
        eMachine: 183,
        dtNeeded: ["libvulkan.so", "liblog.so"],
        exportedSyms: [...ROAR_FUNCS, "Java_dev_azaeldrm_roar_SpeechVulkan_load"],
      }),
    },
    {
      name: "jni/arm64-v8a/libroar_hexagon.so",
      data: makeElf64({
        eMachine: 183,
        dtNeeded: ["libvulkan.so", "libcdsprpc.so", "liblog.so"],
        exportedSyms: [...ROAR_FUNCS, "Java_dev_azaeldrm_roar_SpeechHexagon_load"],
      }),
    },
    { name: "jni/x86_64/libroar.so", data: makeElf64({ eMachine: 62, exportedSyms: roarSyms }) },
    { name: "assets/dsp/libggml-htp-v75.so", data: dsp },
    { name: "assets/dsp/libggml-htp-v75.so.sha256", data: `${sha256Hex(dsp)}\n` },
  ];
  if (includeOpencl) {
    entries.push({
      name: "jni/arm64-v8a/libroar_opencl.so",
      data: makeElf64({ eMachine: 183, exportedSyms: roarSyms }),
    });
  }
  if (valid) {
    entries.push({
      name: "proguard.txt",
      data: [
        "-keepclasseswithmembernames class dev.azaeldrm.roar.Core { native <methods>; }",
        "-keepclasseswithmembernames class dev.azaeldrm.roar.SpeechCpu { native <methods>; }",
        "-keepclasseswithmembernames class dev.azaeldrm.roar.SpeechVulkan { native <methods>; }",
        "-keepclasseswithmembernames class dev.azaeldrm.roar.SpeechHexagon { native <methods>; }",
      ].join("\n") + "\n",
    });
  }
  return { aarBuf: makeZip(entries), dspBuf: dsp };
}

function makeMavenZip(aarBuf, strippedVer, { includePom = true, extraEntries = [] } = {}) {
  const base = `dev/azaeldrm/roar/roar-android/${strippedVer}`;
  const entries = [{ name: `${base}/roar-android-${strippedVer}.aar`, data: aarBuf }];
  if (includePom) {
    entries.push({
      name: `${base}/roar-android-${strippedVer}.pom`,
      data: `<project><groupId>dev.azaeldrm.roar</groupId><artifactId>roar-android</artifactId><version>${strippedVer}</version></project>\n`,
    });
  }
  entries.push(...extraEntries);
  return makeZip(entries);
}

function listTarEntries(tarGzPath) {
  const out = execFileSync("python3", [
    "-c",
    `
import json, sys, tarfile
with tarfile.open(sys.argv[1], "r:gz") as tf:
    data = [{"name": m.name, "isfile": m.isfile(), "mode": m.mode} for m in tf.getmembers()]
print(json.dumps(data))
`,
    tarGzPath,
  ], { encoding: "utf8" });
  return JSON.parse(out);
}

function readTarMember(tarGzPath, memberName) {
  return execFileSync("python3", [
    "-c",
    `
import sys, tarfile
with tarfile.open(sys.argv[1], "r:gz") as tf:
    sys.stdout.buffer.write(tf.extractfile(sys.argv[2]).read())
`,
    tarGzPath,
    memberName,
  ]);
}

test("packages all 5 release artifacts with verified layout, checksums, README-native.txt, and preserves user files", () => {
  const dir = mkdtempSync(join(tmpdir(), "roar-pkg-test-"));
  try {
    const version = "v0.1.0";
    const stripped = "0.1.0";
    const { aarBuf, dspBuf } = makeSyntheticAar();
    const aarPath = join(dir, "in.aar");
    const mavenPath = join(dir, "in-maven.zip");
    const outDir = join(dir, "out");
    writeFileSync(aarPath, aarBuf);
    writeFileSync(mavenPath, makeMavenZip(aarBuf, stripped));

    // Pre-populate --out with a user file that must survive untouched.
    const keepFile = join(outDir, "keep-me.txt");
    execFileSync("mkdir", ["-p", outDir]);
    writeFileSync(keepFile, "user-content\n");

    const distIndex = join(root, "dist", "index.js");
    const distMtimeBefore = existsSync(distIndex) ? statSync(distIndex).mtimeMs : null;

    const r = spawnSync("bash", [packageScript, "--version", version, "--aar", aarPath, "--maven-zip", mavenPath, "--out", outDir], {
      cwd: root,
      encoding: "utf8",
      env: { ...process.env, SOURCE_DATE_EPOCH: "1700000000" },
    });
    assert.equal(r.status, 0, `${r.stdout}\n${r.stderr}`);

    // Unrelated user file in --out untouched; git tree dist/ untouched.
    assert.equal(readFileSync(keepFile, "utf8"), "user-content\n");
    const distMtimeAfter = existsSync(distIndex) ? statSync(distIndex).mtimeMs : null;
    assert.equal(distMtimeAfter, distMtimeBefore, "package-release.sh must not touch checkout dist/");

    // All 5 outputs exist.
    const expectedFiles = [
      `roar-android-${version}.aar`,
      `roar-android-${version}-maven.zip`,
      `roar-native-android-${version}.tar.gz`,
      `roar-${version}.tgz`,
      "SHA256SUMS.txt",
    ];
    for (const f of expectedFiles) {
      assert.ok(existsSync(join(outDir, f)), `missing output ${f}`);
    }

    // Check SHA256SUMS.txt matches all 4 artifacts.
    const sums = readFileSync(join(outDir, "SHA256SUMS.txt"), "utf8").trim().split("\n");
    assert.equal(sums.length, 4);
    for (const line of sums) {
      const [hex, fname] = line.trim().split(/\s+/);
      const actual = sha256Hex(readFileSync(join(outDir, fname)));
      assert.equal(hex, actual, `checksum mismatch for ${fname}`);
    }

    // Inspect native tarball layout (entries at archive root, no single top-level folder).
    const nativeTgz = join(outDir, `roar-native-android-${version}.tar.gz`);
    const nativeFiles = listTarEntries(nativeTgz).filter((e) => e.isfile).map((e) => e.name).sort();
    assert.deepEqual(nativeFiles, [
      "LICENSE",
      "LICENSES.md",
      "NOTICE",
      "README-native.txt",
      "dsp/libggml-htp-v75.so",
      "dsp/libggml-htp-v75.so.sha256",
      "include/roar.h",
      "lib/arm64-v8a/libroar.so",
      "lib/arm64-v8a/libroar_hexagon.so",
      "lib/arm64-v8a/libroar_vulkan.so",
      "lib/x86_64/libroar.so",
    ]);
    assert.deepEqual(readTarMember(nativeTgz, "dsp/libggml-htp-v75.so"), dspBuf);

    const readmeNative = readTarMember(nativeTgz, "README-native.txt").toString("utf8");
    assert.match(readmeNative, /IMPORTED/);
    assert.match(readmeNative, /minSdk 31/);
    assert.match(readmeNative, /libroar\.so/);
    assert.match(readmeNative, /libroar_vulkan\.so/);
    assert.match(readmeNative, /libroar_hexagon\.so/);
    assert.doesNotMatch(readmeNative, /libroar_opencl|SpeechOpencl/);
    assert.match(readmeNative, /EXACTLY ONE/);
    assert.match(readmeNative, /ROAR_BACKEND_VULKAN/);
    assert.match(readmeNative, /ROAR_BACKEND_HEXAGON/);
    assert.match(readmeNative, /pipeline_cache_dir/);
    assert.match(readmeNative, /dsp_lib_dir/);
    assert.match(readmeNative, /-ProarPrebuiltDir/);
    assert.match(readmeNative, /LICENSES\.md/);

    // Inspect npm tarball layout, version, prebuilt files, permissions, and absence of tests/build output.
    const npmTgz = join(outDir, `roar-${version}.tgz`);
    const npmEntries = listTarEntries(npmTgz);
    const npmFileSet = new Set(npmEntries.filter((e) => e.isfile).map((e) => e.name));
    assert.ok(npmFileSet.has("package/dist/index.js"));
    assert.ok(npmFileSet.has("package/dist/index.d.ts"));
    assert.ok(npmFileSet.has("package/android-core/prebuilt/lib/arm64-v8a/libroar.so"));
    assert.ok(npmFileSet.has("package/android-core/prebuilt/lib/arm64-v8a/libroar_vulkan.so"));
    assert.ok(!npmFileSet.has("package/android-core/prebuilt/lib/arm64-v8a/libroar_opencl.so"));
    assert.ok(npmFileSet.has("package/android-core/prebuilt/lib/arm64-v8a/libroar_hexagon.so"));
    assert.ok(npmFileSet.has("package/android-core/prebuilt/lib/x86_64/libroar.so"));
    assert.ok(npmFileSet.has("package/android-core/prebuilt/dsp/libggml-htp-v75.so"));
    assert.ok(npmFileSet.has("package/android-core/prebuilt/dsp/libggml-htp-v75.so.sha256"));
    assert.deepEqual(readTarMember(npmTgz, "package/android-core/prebuilt/dsp/libggml-htp-v75.so"), dspBuf);

    const stagedPkg = JSON.parse(readTarMember(npmTgz, "package/package.json").toString("utf8"));
    assert.equal(stagedPkg.version, stripped);

    const gradlewEntry = npmEntries.find((e) => e.name === "package/android-core/gradlew");
    if (gradlewEntry) {
      assert.ok((gradlewEntry.mode & 0o111) !== 0, "gradlew must remain executable if present in npm tarball");
    }
    const packagedScripts = npmEntries.filter((e) => e.name.startsWith("package/scripts/") && e.name.endsWith(".sh"));
    assert.ok(packagedScripts.length >= 2, "expected executable shell scripts in npm tarball");
    for (const e of packagedScripts) {
      assert.ok((e.mode & 0o111) !== 0, `${e.name} must remain executable in npm tarball`);
    }
    for (const e of npmEntries) {
      assert.doesNotMatch(e.name, /\.test\.(?:ts|js|mjs)$/);
      assert.doesNotMatch(e.name, /^package\/(?:\.local|node_modules|jvm|bench)\//);
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("running package-release.sh twice produces byte-identical tar.gz and tgz", () => {
  const dir = mkdtempSync(join(tmpdir(), "roar-pkg-det-"));
  try {
    const version = "0.2.0-rc.1";
    const { aarBuf } = makeSyntheticAar();
    const aarPath = join(dir, "in.aar");
    const mavenPath = join(dir, "in-maven.zip");
    const out1 = join(dir, "out1");
    const out2 = join(dir, "out2");
    writeFileSync(aarPath, aarBuf);
    writeFileSync(mavenPath, makeMavenZip(aarBuf, version));

    const env = { ...process.env, SOURCE_DATE_EPOCH: "1700000123" };
    const r1 = spawnSync("bash", [packageScript, "--version", version, "--aar", aarPath, "--maven-zip", mavenPath, "--out", out1], {
      cwd: root,
      encoding: "utf8",
      env,
    });
    assert.equal(r1.status, 0, r1.stderr);

    const r2 = spawnSync("bash", [packageScript, "--version", version, "--aar", aarPath, "--maven-zip", mavenPath, "--out", out2], {
      cwd: root,
      encoding: "utf8",
      env,
    });
    assert.equal(r2.status, 0, r2.stderr);

    assert.deepEqual(
      readFileSync(join(out1, `roar-native-android-${version}.tar.gz`)),
      readFileSync(join(out2, `roar-native-android-${version}.tar.gz`)),
      "native tar.gz must be byte-identical across runs",
    );
    assert.deepEqual(
      readFileSync(join(out1, `roar-${version}.tgz`)),
      readFileSync(join(out2, `roar-${version}.tgz`)),
      "npm tgz must be byte-identical across runs",
    );
    assert.equal(
      readFileSync(join(out1, "SHA256SUMS.txt"), "utf8"),
      readFileSync(join(out2, "SHA256SUMS.txt"), "utf8"),
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("rejects invalid --version strings", () => {
  const dir = mkdtempSync(join(tmpdir(), "roar-pkg-badver-"));
  try {
    const { aarBuf } = makeSyntheticAar();
    const aarPath = join(dir, "in.aar");
    const mavenPath = join(dir, "in-maven.zip");
    writeFileSync(aarPath, aarBuf);
    writeFileSync(mavenPath, makeMavenZip(aarBuf, "0.1.0"));

    for (const badVer of ["not-semver", "vv0.1.0", "v0.1", "01.0.0", "../0.1.0"]) {
      const r = spawnSync(
        "bash",
        [packageScript, "--version", badVer, "--aar", aarPath, "--maven-zip", mavenPath, "--out", join(dir, "out")],
        { cwd: root, encoding: "utf8" },
      );
      assert.notEqual(r.status, 0, `expected failure for version ${badVer}`);
      assert.match(r.stderr, /Invalid --version/);
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("rejects mismatched Maven zip (wrong version dir, modified AAR bytes, or missing POM)", () => {
  const dir = mkdtempSync(join(tmpdir(), "roar-pkg-maven-"));
  try {
    const { aarBuf } = makeSyntheticAar();
    const aarPath = join(dir, "in.aar");
    writeFileSync(aarPath, aarBuf);

    // Wrong version dir inside maven zip
    const wrongVerZip = join(dir, "wrong-ver.zip");
    writeFileSync(wrongVerZip, makeMavenZip(aarBuf, "0.2.0"));
    const rWrongVer = spawnSync(
      "bash",
      [packageScript, "--version", "v0.1.0", "--aar", aarPath, "--maven-zip", wrongVerZip, "--out", join(dir, "out1")],
      { cwd: root, encoding: "utf8" },
    );
    assert.notEqual(rWrongVer.status, 0);
    assert.match(rWrongVer.stderr, /Maven zip missing expected AAR entry/);

    // AAR inside maven zip differs from --aar
    const tamperedAar = Buffer.concat([aarBuf, Buffer.from("extra")]);
    const diffAarZip = join(dir, "diff-aar.zip");
    writeFileSync(diffAarZip, makeMavenZip(tamperedAar, "0.1.0"));
    const rDiff = spawnSync(
      "bash",
      [packageScript, "--version", "v0.1.0", "--aar", aarPath, "--maven-zip", diffAarZip, "--out", join(dir, "out2")],
      { cwd: root, encoding: "utf8" },
    );
    assert.notEqual(rDiff.status, 0);
    assert.match(rDiff.stderr, /not byte-identical to --aar/);

    // Missing POM inside maven zip
    const noPomZip = join(dir, "no-pom.zip");
    writeFileSync(noPomZip, makeMavenZip(aarBuf, "0.1.0", { includePom: false }));
    const rNoPom = spawnSync(
      "bash",
      [packageScript, "--version", "v0.1.0", "--aar", aarPath, "--maven-zip", noPomZip, "--out", join(dir, "out3")],
      { cwd: root, encoding: "utf8" },
    );
    assert.notEqual(rNoPom.status, 0);
    assert.match(rNoPom.stderr, /Maven zip missing expected POM entry/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("fails on invalid AAR unless --no-verify is passed", () => {
  const dir = mkdtempSync(join(tmpdir(), "roar-pkg-noverify-"));
  try {
    const { aarBuf } = makeSyntheticAar({ valid: false }); // missing proguard.txt
    const aarPath = join(dir, "in.aar");
    const mavenPath = join(dir, "in-maven.zip");
    writeFileSync(aarPath, aarBuf);
    writeFileSync(mavenPath, makeMavenZip(aarBuf, "0.1.0"));

    const rFail = spawnSync(
      "bash",
      [packageScript, "--version", "v0.1.0", "--aar", aarPath, "--maven-zip", mavenPath, "--out", join(dir, "out-fail")],
      { cwd: root, encoding: "utf8" },
    );
    assert.notEqual(rFail.status, 0);
    assert.match(rFail.stderr, /Missing proguard\.txt/);

    const rSkip = spawnSync(
      "bash",
      [packageScript, "--version", "v0.1.0", "--aar", aarPath, "--maven-zip", mavenPath, "--out", join(dir, "out-skip"), "--no-verify"],
      { cwd: root, encoding: "utf8" },
    );
    assert.equal(rSkip.status, 0, rSkip.stderr);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("rejects AAR containing retired libroar_opencl.so", () => {
  const dir = mkdtempSync(join(tmpdir(), "roar-pkg-opencl-"));
  try {
    const { aarBuf } = makeSyntheticAar({ includeOpencl: true });
    const aarPath = join(dir, "in.aar");
    const mavenPath = join(dir, "in-maven.zip");
    writeFileSync(aarPath, aarBuf);
    writeFileSync(mavenPath, makeMavenZip(aarBuf, "0.1.0"));

    const r = spawnSync(
      "bash",
      [packageScript, "--version", "v0.1.0", "--aar", aarPath, "--maven-zip", mavenPath, "--out", join(dir, "out")],
      { cwd: root, encoding: "utf8" },
    );
    assert.notEqual(r.status, 0);
    assert.match(r.stderr, /libroar_opencl\.so/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("build-aar.sh rejects bad version and fails fast before Gradle when LLVM is missing", () => {
  const dir = mkdtempSync(join(tmpdir(), "roar-build-aar-preflight-"));
  try {
    const rBadVer = spawnSync("bash", [buildAarScript, "--version", "bad", "--out", join(dir, "out")], {
      cwd: root,
      encoding: "utf8",
    });
    assert.notEqual(rBadVer.status, 0);
    assert.match(rBadVer.stderr, /Invalid --version/);

    const fakeSdk = join(dir, "sdk");
    execFileSync("mkdir", ["-p", fakeSdk]);
    const rNoLlvm = spawnSync("bash", [buildAarScript, "--version", "v0.1.0", "--out", join(dir, "out")], {
      cwd: root,
      encoding: "utf8",
      env: {
        ...process.env,
        ANDROID_HOME: fakeSdk,
        ROAR_HEXAGON_TOOLCHAIN: join(dir, "nonexistent-llvm"),
      },
    });
    assert.notEqual(rNoLlvm.status, 0);
    assert.match(rNoLlvm.stderr, /Hexagon LLVM toolchain not found/);
    assert.doesNotMatch(rNoLlvm.stdout, /Building Roar Android release AAR/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
