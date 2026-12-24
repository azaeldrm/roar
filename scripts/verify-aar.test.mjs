// Tests scripts/verify-aar.sh with synthetic AARs containing real ELF64
// dynamic symbol/dynamic tables and ELF32 Hexagon DSP binaries (no Android SDK needed).
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { makeElf64, makeHexagonElf, makeZip, parseRoarHeaderFuncs } from "./lib/test-artifacts.mjs";

const root = fileURLToPath(new URL("..", import.meta.url));
const verifyScript = join(root, "scripts", "verify-aar.sh");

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
