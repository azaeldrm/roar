// Repository invariants for Roar: generated catalog freshness, zero proprietary QNN/ORT/AI-Hub references,
// single-source-of-truth pins (core/models.json), doc/notice agreement, core & android-core isolation,
// connector headers and versions, no prebuilt binaries under core/ or android-core/, tracked-file hygiene, and npm packlist verification.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { generateOutputs } from "./gen-catalog.mjs";

const root = fileURLToPath(new URL("..", import.meta.url));
const windows = process.platform === "win32";
const read = (p) => readFileSync(join(root, p), "utf8");
const readCatalog = () => JSON.parse(read("core/models.json"));

function listRepoFiles() {
  return execFileSync("git", ["ls-files", "--cached", "--others", "--exclude-standard", "-z"], {
    cwd: root,
    encoding: "utf8",
    maxBuffer: 1 << 26,
  })
    .split("\0")
    .filter((f) => f && existsSync(join(root, f)));
}

function listTrackedFiles() {
  return execFileSync("git", ["ls-files", "-z"], {
    cwd: root,
    encoding: "utf8",
    maxBuffer: 1 << 26,
  })
    .split("\0")
    .filter((f) => f && existsSync(join(root, f)));
}

test("nothing private or generated is tracked in git", () => {
  const tracked = execFileSync("git", ["ls-files", "-z"], { cwd: root, encoding: "utf8", maxBuffer: 1 << 26 })
    .split("\0")
    .filter(Boolean);
  const never = [
    [/\.(jks|keystore|p12)$/, "signing keys"],
    [/(^|\/)\.env(\.(?!example$)[^/]*)?$/, "secrets"],
    [/(^|\/)\.local\//, "local scratch files"],
    [/^(?:android|android-core)\/(?:build|\.cxx|\.gradle|\.kotlin)\//, "generated Android build output"],
    [/^core\/build\//, "generated core C++ build output"],
    [/^jvm\/(?:build|\.gradle|\.kotlin)\//, "generated JVM build output"],
    [/^dist\//, "generated TypeScript build output"],
    [/^bindings\/(?:.*\/)?(?:build|target|\.dart_tool|\.blood|\.gradle|\.kotlin|\.cxx|ephemeral)\//, "generated connector build output"],
  ];
  const found = tracked.flatMap((f) => never.filter(([p]) => p.test(f)).map(([, why]) => `${f} (${why})`));
  assert.deepEqual(found, []);
});

test("generated catalog files are current with core/models.json", () => {
  execFileSync(process.execPath, [join(root, "scripts/gen-catalog.mjs"), "--check"], {
    cwd: root,
    encoding: "utf8",
    stdio: "pipe",
  });
});

test("no repo file mentions QNN, ONNX Runtime, roar_npu, or Qualcomm AI Hub", () => {
  const allowlist = new Set([
    "scripts/release-apk-check.sh",
    "scripts/release-apk-check.test.mjs",
    "scripts/verify-aar.sh",
    "scripts/verify-aar.test.mjs",
    "scripts/package-release.sh",
    "scripts/package-release.test.mjs",
    "scripts/repo-policy.test.mjs",
  ]);
  const forbidden = [
    [/\bqnn\b/i, "QNN"],
    [/libQnn/i, "libQnn"],
    [/onnxruntime/i, "onnxruntime"],
    [/onnx\s+runtime/i, "ONNX Runtime"],
    [/roar_npu/i, "roar_npu"],
    [/qnn-runtime/i, "qnn-runtime"],
    [/com\.microsoft\.onnxruntime/i, "ONNX Runtime Maven URL/coordinate"],
    [/com\.qualcomm\.qti/i, "Qualcomm Maven coordinate"],
    [/qaihub|aihub\.qualcomm|\baihub\b|qualcomm\s+ai\s+hub/i, "Qualcomm AI Hub"],
  ];
  const violations = [];
  for (const rel of listRepoFiles()) {
    if (allowlist.has(rel) || rel.endsWith(".jar")) continue;
    const buf = readFileSync(join(root, rel));
    if (buf.includes(0)) continue;
    const text = buf.toString("utf8");
    for (const [re, label] of forbidden) {
      const m = re.exec(text);
      if (m) {
        violations.push(`${rel}: forbidden ${label} reference ("${m[0]}")`);
        break;
      }
    }
  }
  assert.deepEqual(
    violations,
    [],
    `Forbidden proprietary/legacy references found:\n${violations.join("\n")}`,
  );
});

test("no tracked source outside the allowlist mentions retired OpenCL identifiers", () => {
  // Allowlist: release/packaging verification scripts & tests that actively reject
  // retired OpenCL artifacts, this policy test, and README.md upgrade notes.
  const allowlist = new Set([
    "scripts/release-apk-check.sh",
    "scripts/release-apk-check.test.mjs",
    "scripts/verify-aar.sh",
    "scripts/verify-aar.test.mjs",
    "scripts/package-release.sh",
    "scripts/package-release.test.mjs",
    "scripts/repo-policy.test.mjs",
    "README.md",
  ]);
  const forbidden = [
    [/libroar_opencl/i, "libroar_opencl"],
    [/SpeechOpencl/i, "SpeechOpencl"],
    [/ROAR_OPENCL/i, "ROAR_OPENCL"],
    [/GGML_OPENCL/i, "GGML_OPENCL"],
  ];
  const violations = [];
  for (const rel of listTrackedFiles()) {
    if (allowlist.has(rel) || rel.endsWith(".jar")) continue;
    const buf = readFileSync(join(root, rel));
    if (buf.includes(0)) continue;
    const text = buf.toString("utf8");
    for (const [re, label] of forbidden) {
      const m = re.exec(text);
      if (m) {
        violations.push(`${rel}: retired ${label} reference ("${m[0]}")`);
        break;
      }
    }
  }
  assert.deepEqual(
    violations,
    [],
    `Retired OpenCL references found in tracked files:\n${violations.join("\n")}`,
  );
});

test("only core/models.json, generated files, docs, notices, and release-apk-check.sh spell pinned hashes or sizes", () => {
  const catalog = readCatalog();
  const allowed = new Set([
    "core/models.json",
    ...Object.keys(generateOutputs(catalog)),
    "README.md",
    "AGENTS.md",
    "NOTICE",
    "LICENSES.md",
    "LICENSE",
    "scripts/release-apk-check.sh",
  ]);

  const modelCommits = catalog.files
    .map((f) => f.url.match(/huggingface\.co\/[^/]+\/[^/]+\/resolve\/([0-9a-f]{40})\//i)?.[1])
    .filter(Boolean);

  const hashes = new Set([
    catalog.engine.sha256,
    catalog.engine.commit,
    catalog.vulkanHeaders.sha256,
    catalog.vulkanHeaders.commit,
    catalog.spirvHeaders.sha256,
    catalog.spirvHeaders.commit,
    catalog.llamaCpp.sha256,
    catalog.llamaCpp.commit,
    catalog.fastrpc.sha256,
    catalog.fastrpc.commit,
    catalog.hexagonToolchain.commit,
    ...modelCommits,
    ...catalog.files.map((f) => f.sha256),
  ]);

  const repoSlug = (url) => url.match(/github\.com\/([^/]+\/[^/]+)/i)?.[1];
  const vulkanPinLiterals = [
    catalog.vulkanHeaders.url,
    catalog.spirvHeaders.url,
    catalog.vulkanHeaders.tag,
    catalog.spirvHeaders.tag,
    repoSlug(catalog.vulkanHeaders.url),
    repoSlug(catalog.spirvHeaders.url),
  ].filter(Boolean);

  const sizeMatchers = catalog.files
    .map((f) => f.size)
    .filter((n) => n >= 1000)
    .map((n) => ({
      size: n,
      re: new RegExp(`(?<![0-9_'])${String(n).split("").join("[_']?")}(?![0-9_'])`),
    }));

  const violations = [];
  for (const rel of listRepoFiles()) {
    if (allowed.has(rel)) continue;
    if (rel === "package-lock.json" || rel.endsWith(".jar")) continue;
    const buf = readFileSync(join(root, rel));
    if (buf.includes(0)) continue; // binary
    const text = buf.toString("utf8");
    const lower = text.toLowerCase();

    for (const h of hashes) {
      if (lower.includes(h.toLowerCase())) {
        violations.push(`${rel}: contains pinned hash ${h.slice(0, 12)}...`);
        break;
      }
    }
    for (const pin of vulkanPinLiterals) {
      if (lower.includes(pin.toLowerCase())) {
        violations.push(`${rel}: contains Vulkan/SPIRV pin URL or version ("${pin}") outside core/models.json`);
        break;
      }
    }
    for (const { size, re } of sizeMatchers) {
      if (re.test(text)) {
        violations.push(`${rel}: contains pinned size ${size}`);
        break;
      }
    }
  }

  assert.deepEqual(violations, [], `Hardcoded pins found outside core/models.json:\n${violations.join("\n")}`);
});

test("NOTICE, LICENSES.md, and README.md agree with core/models.json", () => {
  const catalog = readCatalog();
  const licenses = read("LICENSES.md");
  const notice = read("NOTICE");
  const readme = read("README.md");

  for (const [label, commit] of [
    ["engine", catalog.engine.commit],
    ["vulkanHeaders", catalog.vulkanHeaders.commit],
    ["spirvHeaders", catalog.spirvHeaders.commit],
    ["llamaCpp", catalog.llamaCpp.commit],
    ["fastrpc", catalog.fastrpc.commit],
    ["hexagonToolchain", catalog.hexagonToolchain.commit],
  ]) {
    assert.ok(notice.includes(commit), `NOTICE must state ${label} commit ${commit}`);
  }
  assert.ok(notice.includes(catalog.vulkanHeaders.tag), `NOTICE must state vulkanHeaders tag ${catalog.vulkanHeaders.tag}`);
  assert.ok(notice.includes(catalog.spirvHeaders.tag), `NOTICE must state spirvHeaders tag ${catalog.spirvHeaders.tag}`);
  for (const f of catalog.files) {
    assert.ok(notice.includes(f.sha256), `NOTICE must state ${f.id} SHA-256`);
    assert.ok(notice.includes(String(f.size)), `NOTICE must state ${f.id} byte size`);
    assert.ok(!licenses.includes(f.sha256), `LICENSES.md must not duplicate ${f.id} SHA-256 (keep pins in NOTICE)`);
    assert.ok(!licenses.includes(String(f.size)), `LICENSES.md must not duplicate ${f.id} byte size (keep pins in NOTICE)`);
    assert.ok(readme.includes(f.id), `README.md must document model ${f.id}`);
    const mirrorMatch = f.url.match(/huggingface\.co\/([^/]+\/[^/]+)\/resolve\/([0-9a-f]{40})\//i);
    if (mirrorMatch) {
      const [, mirrorRepo, mirrorCommit] = mirrorMatch;
      assert.ok(notice.includes(mirrorRepo), `NOTICE must name model mirror repo ${mirrorRepo}`);
      assert.ok(notice.includes(mirrorCommit), `NOTICE must state model mirror commit ${mirrorCommit}`);
      assert.ok(licenses.includes(mirrorRepo), `LICENSES.md must name model mirror repo ${mirrorRepo}`);
      assert.ok(licenses.includes(mirrorCommit), `LICENSES.md must state model mirror commit ${mirrorCommit}`);
      assert.ok(readme.includes(mirrorRepo), `README.md must name model mirror repo ${mirrorRepo}`);
      assert.ok(readme.includes(mirrorCommit), `README.md must state model mirror commit ${mirrorCommit}`);
    }
  }
  for (const upstreamRepo of [
    "handy-computer/whisper-large-v3-turbo-gguf",
    "handy-computer/whisper-small-gguf",
    "handy-computer/cohere-transcribe-2.0-nano-gguf",
    "handy-computer/cohere-transcribe-2.0-gguf",
  ]) {
    assert.ok(notice.includes(upstreamRepo), `NOTICE must retain upstream origin ${upstreamRepo}`);
    assert.ok(licenses.includes(upstreamRepo), `LICENSES.md must retain upstream origin ${upstreamRepo}`);
  }
  assert.ok(readme.includes("handy-computer"), "README.md must retain handy-computer upstream provenance");
  const whisperSmallNotice = notice.match(/Whisper small,[\s\S]*?(?=\n\n  Cohere|\n*$)/)?.[0] ?? "";
  assert.match(whisperSmallNotice, /Apache License 2\.0/, "NOTICE must attribute Whisper small as Apache License 2.0");
  assert.doesNotMatch(whisperSmallNotice, /\bMIT\b/, "NOTICE must not attribute Whisper small as MIT");

  assert.ok(notice.includes("XNNPACK"), "NOTICE must include Google XNNPACK attribution");
  assert.ok(licenses.includes(catalog.vulkanHeaders.commit), "LICENSES.md must state vulkanHeaders commit");
  assert.ok(licenses.includes(catalog.spirvHeaders.commit), "LICENSES.md must state spirvHeaders commit");
  assert.ok(licenses.includes("Vulkan-Headers"), "LICENSES.md must include Vulkan-Headers license");
  assert.ok(licenses.includes("SPIRV-Headers"), "LICENSES.md must include SPIRV-Headers license");
  assert.ok(licenses.includes(catalog.llamaCpp.commit), "LICENSES.md must state llamaCpp commit");
  assert.ok(licenses.includes(catalog.fastrpc.commit), "LICENSES.md must state fastrpc commit");
  assert.ok(licenses.includes(catalog.hexagonToolchain.commit), "LICENSES.md must state hexagonToolchain commit");
  assert.ok(licenses.includes("hexagon-mlir"), "LICENSES.md must include hexagon-mlir attribution/license");
  assert.ok(licenses.includes("oxstack/oxe"), "LICENSES.md must include oxstack/oxe license");
  assert.ok(licenses.includes("XNNPACK"), "LICENSES.md must include Google XNNPACK license");
  assert.ok(licenses.includes("compiler-rt"), "LICENSES.md must retain LLVM compiler-rt license note");

  const licenseSections = licenses.split(/^## /m).slice(1);
  let mitBsdCount = 0;
  for (const section of licenseSections) {
    const heading = section.split("\n", 1)[0].trim();
    if (/\b(?:MIT|BSD)\b|Permission is hereby granted|Redistribution and use in source and binary forms/i.test(section)) {
      mitBsdCount++;
      assert.match(section, /\bCopyright\b/, `LICENSES.md section "${heading}" (MIT/BSD) must include a Copyright notice`);
    }
  }
  assert.ok(mitBsdCount > 0, "expected MIT/BSD sections in LICENSES.md");

  assert.ok(readme.includes("scripts/build-hexagon-toolchain.sh"), "README.md must document scripts/build-hexagon-toolchain.sh");
  assert.ok(readme.includes("roarHexagon"), "README.md must document the roarHexagon opt-out property");
  assert.ok(readme.includes("libroar_vulkan.so"), "README.md must document libroar_vulkan.so in the three-library layout");
  assert.ok(readme.includes("Vulkan-Headers"), "README.md must mention pinned Vulkan-Headers");
  assert.ok(readme.includes("SPIRV-Headers"), "README.md must mention pinned SPIRV-Headers");
});

test("Android C++ registers no static destructors", () => {
  const cmake = read("core/cmake/transcribe.cmake");
  const flag = "-fno-c++-static-destructors";
  assert.ok(/if\(ANDROID\)\s*string\(APPEND ROAR_CXX_FLAGS "[^"]*-fno-c\+\+-static-destructors"\)/.test(cmake), `transcribe.cpp and ggml must build with ${flag}`);
  assert.match(cmake, /set\(cxx_flags "[^"]*\$\{ROAR_CXX_FLAGS\}[^"]*"\)/, "ROAR_CXX_FLAGS must reach transcribe.cpp's build");
  assert.match(cmake, /target_compile_options\(\$\{NAME\} PRIVATE[^)]*-fno-c\+\+-static-destructors/, `the JNI libraries must build with ${flag}`);
  assert.ok(read("core/CMakeLists.txt").includes(flag), `roar_audio must build with ${flag}`);
});

test("C++ builds strip absolute build-machine paths via -ffile-prefix-map", () => {
  const cmake = read("core/cmake/transcribe.cmake");
  assert.match(cmake, /-ffile-prefix-map=\$\{ROAR_ROOT\}=roar/, "transcribe.cmake must map ROAR_ROOT");
  assert.match(cmake, /-ffile-prefix-map=\$\{CMAKE_BINARY_DIR\}=\./, "transcribe.cmake must map CMAKE_BINARY_DIR");
  assert.match(cmake, /set\(ROAR_HIDDEN_FLAGS "[^"]*\$\{_roar_prefix_map_str\}"\)/, "ROAR_HIDDEN_FLAGS must carry prefix maps into transcribe.cpp/ggml");
  assert.match(cmake, /target_compile_options\(\$\{NAME\} PRIVATE[^)]*\$\{ROAR_PREFIX_MAP_FLAGS\}/, "JNI libraries must carry prefix maps");
  assert.match(read("core/CMakeLists.txt"), /-ffile-prefix-map=/, "roar_audio must carry prefix maps");
  assert.match(read("core/cmake/host.cmake"), /\$\{ROAR_PREFIX_MAP_FLAGS\}/, "host libraries must carry prefix maps");
});

test("core/ does not include jni.h, android/, or expo", () => {
  const coreFiles = listRepoFiles().filter((f) => f.startsWith("core/") && !f.startsWith("core/build/"));
  assert.ok(coreFiles.length > 0, "expected files under core/");
  const violations = [];
  for (const rel of coreFiles) {
    const text = read(rel);
    if (/#\s*include\s*[<"](?:jni\.h|android\/|[^">]*\bexpo\b)/i.test(text)) {
      violations.push(`${rel}: forbidden #include (jni.h, android/, or expo)`);
    }
    // Test sentences may say any word.
    if (!rel.startsWith("core/tests/") && /\bexpo\b/i.test(text)) {
      violations.push(`${rel}: mentions expo`);
    }
  }
  assert.deepEqual(violations, []);
});

test("core/ and android-core/ never reference bindings/", () => {
  const files = listRepoFiles().filter((f) => /^(?:core|android-core)\//.test(f) && !f.endsWith(".jar"));
  assert.ok(files.length > 0, "expected files under core/ and android-core/");
  assert.deepEqual(files.filter((f) => /\bbindings[\\/]/.test(read(f))), []);
});

test("connector copies of roar.h match core/include/roar.h byte for byte", () => {
  const header = readFileSync(join(root, "core/include/roar.h"));
  for (const copy of ["bindings/go/roar.h", "bindings/flutter/roar_dart/src/roar.h"]) {
    assert.ok(header.equals(readFileSync(join(root, copy))), `${copy} differs: copy core/include/roar.h over it`);
  }
});

test("connector copies of hints-golden.json are identical", () => {
  const [first, ...rest] = [
    "bindings/go/testdata/hints-golden.json",
    "bindings/rust/roar/tests/data/hints-golden.json",
    "bindings/flutter/roar_dart/test/fixtures/hints-golden.json",
    "bindings/blood/testdata/hints-golden.json",
  ];
  for (const copy of rest) assert.ok(read(first) === read(copy), `${copy} differs from ${first}`);
});

test("connector versions match package.json", () => {
  const { version } = JSON.parse(read("package.json"));
  const yaml = /^version:\s*(\S+)/m;
  const blood = /^\s*version:\s*"([^"]+)"/m;
  const stated = [
    ["bindings/rust/Cargo.toml", /^\[workspace\.package\]\s*\nversion\s*=\s*"([^"]+)"/m],
    ["bindings/rust/roar/Cargo.toml", /^roar-sys\s*=\s*\{[^}\n]*\bversion\s*=\s*"([^"]+)"/m],
    ["bindings/flutter/roar_dart/pubspec.yaml", yaml],
    ["bindings/flutter/roar_flutter/pubspec.yaml", yaml],
    ["bindings/flutter/roar_flutter/example/pubspec.yaml", yaml],
    ["bindings/blood/package.blood", blood],
    ["bindings/blood/example/package.blood", blood],
    ["bindings/go/errors.go", /^\s*Version\s*=\s*"([^"]+)"/m],
    ["bindings/go/README.md", /^Version:\s*`([^`]+)`/m],
  ];
  for (const [file, re] of stated) assert.equal(read(file).match(re)?.[1], version, `${file} must state version ${version}`);
  // Both crates take their own version from the workspace.
  for (const crate of ["roar-sys", "roar"]) {
    const file = `bindings/rust/${crate}/Cargo.toml`;
    assert.match(read(file), /^version\.workspace\s*=\s*true$/m, `${file} must inherit the workspace version`);
  }
});

test("core/hexagon/ ships no binaries and mentions no Qualcomm Hexagon SDK headers or proprietary notices", () => {
  const hexFiles = listRepoFiles().filter((f) => f.startsWith("core/hexagon/"));
  assert.ok(hexFiles.length > 0, "expected files under core/hexagon/");
  const binaryExt = /\.(?:so|a|o|bin|elf|dll|exe|jar|zip|tgz|gz|xz)$/i;
  const forbiddenText = [
    [/\bHEXAGON_SDK_ROOT\b|\bHEXAGON_TOOLS_ROOT\b|\bQDSP6_RELEASE_DIR\b/, "Qualcomm Hexagon SDK environment variable"],
    [/\bhexagon[-_]sdk\b/i, "Qualcomm Hexagon SDK path/reference"],
    [/\bhtp-ops-lib\b/i, "htp-ops-lib reference"],
    [/Qualcomm Technologies[^\n]*Proprietary|QUALCOMM[^\n]*CONFIDENTIAL|Proprietary and Confidential/i, "Qualcomm proprietary notice"],
    [
      /#\s*include\s*[<"](?:HAP_vtcm_mgr|HAP_debug|HAP_fs|HAP_platform|domain|AEEstd|verify|remote64|fastrpc_apps_user|qurt_types|qurt_sem|qurt_mutex|qurt_signal|qurt_error|qurt_alloc|qurt_anysignal|q6protos|hexagon_standalone)\.h[">]/,
      "Qualcomm Hexagon SDK header include",
    ],
  ];
  const violations = [];
  for (const rel of hexFiles) {
    if (binaryExt.test(rel)) {
      violations.push(`${rel}: binary file extension not allowed under core/hexagon/`);
      continue;
    }
    const buf = readFileSync(join(root, rel));
    if (buf.includes(0)) {
      violations.push(`${rel}: contains NUL byte (binary file not allowed under core/hexagon/)`);
      continue;
    }
    const text = buf.toString("utf8");
    for (const [re, why] of forbiddenText) {
      if (re.test(text)) {
        violations.push(`${rel}: ${why}`);
      }
    }
    if (!rel.startsWith("core/hexagon/dsp/include/") && /#\s*include\s*[<"](?:HAP_[^">]+|qurt[^">]*)\.h[">]/.test(text)) {
      violations.push(`${rel}: includes HAP/QuRT header outside clean-room core/hexagon/dsp/include/`);
    }
  }
  assert.deepEqual(violations, []);
});

test("no file under core/ or android-core/ is a prebuilt binary other than gradle-wrapper.jar", () => {
  const allowedBinaries = new Set(["android-core/gradle/wrapper/gradle-wrapper.jar"]);
  const binaryExt = /\.(?:so|a|o|bin|elf|dll|exe|dylib|jar|aar|zip|tgz|gz|xz|apk|dex|class|wasm)$/i;
  const violations = [];
  for (const rel of listRepoFiles()) {
    if (!rel.startsWith("core/") && !rel.startsWith("android-core/")) continue;
    if (allowedBinaries.has(rel)) continue;
    if (binaryExt.test(rel)) {
      violations.push(`${rel}: prebuilt binary extension not allowed`);
      continue;
    }
    const buf = readFileSync(join(root, rel));
    if (buf.includes(0)) {
      violations.push(`${rel}: contains NUL byte (binary file not allowed)`);
    }
  }
  assert.deepEqual(violations, []);
});

test("android-core/ does not mention expo or react", () => {
  const files = listRepoFiles().filter(
    (f) => f.startsWith("android-core/") && !/^android-core\/(?:build|\.cxx|\.gradle|\.kotlin|src\/test)\//.test(f),
  );
  assert.ok(files.length > 0, "expected files under android-core/");
  const violations = [];
  for (const rel of files) {
    if (rel.endsWith(".jar")) continue;
    const buf = readFileSync(join(root, rel));
    if (buf.includes(0)) continue;
    const text = buf.toString("utf8");
    const m = /\b(?:expo|react)\b/i.exec(text);
    if (m) violations.push(`${rel}: mentions "${m[0]}"`);
  }
  assert.deepEqual(violations, []);
});

test("package.json exports, scripts, Expo plugin, and release-apk-check.sh satisfy consumer invariants", () => {
  const pkg = JSON.parse(read("package.json"));
  assert.equal(pkg.exports["./app.plugin.js"], "./app.plugin.js", "Expo config plugin resolution requires ./app.plugin.js in exports");
  assert.equal(pkg.exports["./package.json"], "./package.json", "Expo tooling requires ./package.json in exports");
  assert.equal(pkg.exports["./plugin"], "./app.plugin.js");
  assert.ok(pkg.files.includes("dist"), "compiled dist/ must be published");
  assert.ok(pkg.files.includes("scripts/build-hexagon-toolchain.sh"), "build-hexagon-toolchain.sh must be included in published files");
  assert.ok(pkg.files.includes("scripts/release-apk-check.sh"), "release-apk-check.sh must be included in published files");
  assert.ok(pkg.scripts["test:jvm"].includes("--no-daemon"), "test:jvm must pass --no-daemon so Gradle daemons do not linger");
  assert.ok(existsSync(join(root, "dist/index.js")) && existsSync(join(root, "dist/index.d.ts")), "dist/ build outputs must exist (run npm run build)");

  const plugin = read("plugin/with-roar.js");
  assert.ok(plugin.includes('"expo.useLegacyPackaging", "true"'), "plugin/with-roar.js must enable expo.useLegacyPackaging=true");
  assert.ok(plugin.includes('"roarHexagon"'), "plugin/with-roar.js must support roarHexagon opt-out");

  const apkCheck = read("scripts/release-apk-check.sh");
  assert.match(apkCheck, /\$2 == "Stored"/, "release-apk-check.sh must reject uncompressed native libraries");
  assert.ok(apkCheck.includes("lib/arm64-v8a/libroar.so"), "release-apk-check.sh must require libroar.so");
  assert.ok(apkCheck.includes("lib/arm64-v8a/libroar_vulkan.so"), "release-apk-check.sh must require libroar_vulkan.so");
  assert.ok(!apkCheck.includes("lib/arm64-v8a/libroar_opencl.so"), "release-apk-check.sh must not require retired libroar_opencl.so");
  assert.ok(apkCheck.includes("libroar_opencl"), "release-apk-check.sh must reject retired libroar_opencl.so");
  assert.ok(apkCheck.includes("lib/arm64-v8a/libroar_hexagon.so"), "release-apk-check.sh must require libroar_hexagon.so");
  assert.ok(apkCheck.includes("libvulkan.so"), "release-apk-check.sh must forbid packaging libvulkan.so");
  assert.ok(apkCheck.includes("assets/dsp/libggml-htp-v75.so"), "release-apk-check.sh must require assets/dsp/libggml-htp-v75.so");
  assert.ok(apkCheck.includes("--no-hexagon"), "release-apk-check.sh must support --no-hexagon");

  const nativeGradle = read("android-core/gradle/roar-native.gradle");
  for (const lib of ["libroar.so", "libroar_vulkan.so", "libroar_hexagon.so"]) {
    assert.ok(nativeGradle.includes(lib), `roar-native.gradle must include ${lib} in the three-library layout`);
  }
  assert.ok(!nativeGradle.includes("libroar_opencl.so"), "roar-native.gradle must not include retired libroar_opencl.so");
  assert.ok(nativeGradle.includes("ROAR_VULKAN_HEADERS_LOCAL"), "roar-native.gradle must forward ROAR_VULKAN_HEADERS_LOCAL");
  assert.ok(nativeGradle.includes("ROAR_SPIRV_HEADERS_LOCAL"), "roar-native.gradle must forward ROAR_SPIRV_HEADERS_LOCAL");

  const coreTest = read("scripts/core-test.mjs");
  assert.match(
    coreTest,
    /run\(ctest,\s*\[[^\]]*"--no-tests=error"[^\]]*\]/,
    "scripts/core-test.mjs must pass --no-tests=error to ctest so 0-test runs fail loudly",
  );
});

test("npm pack list includes every file a consumer build needs and no build, test, or scratch output", () => {
  const npmCache = mkdtempSync(join(tmpdir(), "roar-npm-cache-"));
  let raw;
  try {
    raw = execFileSync(windows ? "npm.cmd" : "npm", ["pack", "--dry-run", "--json", "--ignore-scripts"], {
      cwd: root,
      encoding: "utf8",
      shell: windows,
      maxBuffer: 1 << 24,
      env: { ...process.env, npm_config_cache: npmCache },
    });
  } finally {
    rmSync(npmCache, { recursive: true, force: true });
  }
  const parsed = JSON.parse(raw);
  const entry = Array.isArray(parsed) ? parsed[0] : parsed && typeof parsed === "object" ? Object.values(parsed)[0] : null;
  assert.ok(entry && Array.isArray(entry.files), "expected npm pack --json output");
  const paths = entry.files.map((f) => f.path);
  const packed = new Set(paths);

  const requiredExact = [
    "core/CMakeLists.txt",
    "core/models.json",
    "core/include/roar.h",
    "core/src/generated/catalog.inc",
    "core/cmake/transcribe.cmake",
    "core/cmake/check-imports.cmake",
    "core/cmake/prepare-hexagon-src.cmake",
    "core/patches/transcribe-decoder-device.patch",
    "core/patches/transcribe-whisper-hexagon.patch",
    "core/patches/transcribe-whisper-fallback.patch",
    "core/patches/ggml-vulkan-mobile.patch",
    "core/patches/ggml-vulkan-mali.patch",
    "core/patches/ggml-vulkan-adreno.patch",
    "core/patches/ggml-hexagon-host.patch",
    "core/patches/ggml-hexagon-dsp.patch",
    "core/hexagon/README.md",
    "core/hexagon/host/htp-drv.cpp",
    "core/hexagon/dsp/CMakeLists.txt",
    "core/hexagon/htp/hmx-utils.h",
    "core/hexagon/iface/htp_iface.h",
    "android-core/build.gradle",
    "android-core/gradle/roar-native.gradle",
    "android-core/consumer-rules.pro",
    "android-core/src/main/AndroidManifest.xml",
    "android-core/src/main/cpp/CMakeLists.txt",
    "android-core/src/main/java/dev/azaeldrm/roar/Catalog.kt",
    "android/build.gradle",
    "android/src/main/java/dev/azaeldrm/roar/RoarVoiceModule.kt",
    "dist/index.js",
    "dist/index.d.ts",
    "dist/catalog.js",
    "dist/testing/mock.js",
    "app.plugin.js",
    "plugin/with-roar.js",
    "expo-module.config.json",
    "scripts/build-hexagon-toolchain.sh",
    "scripts/release-apk-check.sh",
    "LICENSE",
    "LICENSES.md",
    "NOTICE",
    "README.md",
  ];
  const missing = requiredExact.filter((p) => !packed.has(p));
  assert.deepEqual(missing, [], `npm pack is missing required consumer build files:\n${missing.join("\n")}`);

  assert.ok(paths.some((p) => /^core\/src\/.*\.cpp$/.test(p)), "npm pack must include core/src C++ sources");
  assert.ok(paths.some((p) => /^core\/patches\/.*\.patch$/.test(p)), "npm pack must include core/patches");
  assert.ok(
    read("core/cmake/transcribe.cmake").includes("transcribe-whisper-fallback.patch"),
    "core/cmake/transcribe.cmake must apply transcribe-whisper-fallback.patch",
  );
  assert.ok(
    read("core/cmake/transcribe.cmake").includes("ggml-vulkan-mobile.patch"),
    "core/cmake/transcribe.cmake must apply ggml-vulkan-mobile.patch",
  );
  assert.ok(
    read("core/cmake/transcribe.cmake").includes("ggml-vulkan-mali.patch"),
    "core/cmake/transcribe.cmake must apply ggml-vulkan-mali.patch",
  );
  assert.ok(
    read("core/cmake/transcribe.cmake").includes("ggml-vulkan-adreno.patch"),
    "core/cmake/transcribe.cmake must apply ggml-vulkan-adreno.patch",
  );
  assert.ok(paths.some((p) => /^android-core\/src\/main\/cpp\/.*\.cpp$/.test(p)), "npm pack must include android-core JNI C++ sources");
  assert.ok(paths.some((p) => /^android-core\/src\/main\/java\/.*\.kt$/.test(p)), "npm pack must include android-core Kotlin sources");

  const forbidden = [
    [/(^|\/)(?:build|\.cxx|\.gradle|\.kotlin|\.local)\//, "build or scratch output"],
    [/^core\/tests\//, "C++ test files"],
    [/^(?:android|android-core)\/src\/test\//, "Kotlin test files"],
    [/^jvm\//, "JVM test harness"],
    [/^site\//, "website assets"],
    [/^bench\//, "benchmark harness"],
    [/^bindings\//, "language connectors"],
    [/^scripts\/(?:build-aar|verify-aar|package-release|consumer-smoke)\.sh$/, "release-only script"],
    [/\.test\.(?:ts|js|mjs)$/, "JS/TS test files"],
    [/\.(?:jks|keystore|p12)$|(^|\/)\.env(\.(?!example$)[^/]*)?$/, "private/local file"],
  ];
  const unwanted = paths.flatMap((p) => forbidden.filter(([re]) => re.test(p)).map(([, why]) => `${p} (${why})`));
  assert.deepEqual(unwanted, [], `npm pack includes unwanted files:\n${unwanted.join("\n")}`);
});

test("no prebuilt/ directory or native binary is tracked anywhere in git (gradle-wrapper jars and static site media excepted)", () => {
  const allowedBinaries = new Set([
    "android-core/gradle/wrapper/gradle-wrapper.jar",
    "jvm/gradle/wrapper/gradle-wrapper.jar",
    "site/card.png",
  ]);
  const allowedWebAssets = /^site\/fonts\/[^/]+\.woff2$/;
  const binaryExt = /\.(?:so|a|o|bin|elf|dll|exe|dylib|jar|aar|zip|tgz|gz|xz|apk|dex|class|wasm)$/i;
  const violations = [];
  for (const rel of listRepoFiles()) {
    if (/(^|\/)prebuilt\//.test(rel)) {
      violations.push(`${rel}: tracked file under prebuilt/`);
      continue;
    }
    if (allowedBinaries.has(rel) || allowedWebAssets.test(rel)) continue;
    if (binaryExt.test(rel)) {
      violations.push(`${rel}: binary file extension not allowed in git`);
      continue;
    }
    if (readFileSync(join(root, rel)).includes(0)) {
      violations.push(`${rel}: contains NUL byte (binary file not allowed in git)`);
    }
  }
  assert.deepEqual(violations, []);
});

test("no Gradle file hardcodes the package version", () => {
  const tracked = execFileSync("git", ["ls-files", "-z"], { cwd: root, encoding: "utf8", maxBuffer: 1 << 26 })
    .split("\0")
    .filter((f) => /\.(?:gradle|gradle\.kts)$/.test(f) && existsSync(join(root, f)));
  assert.ok(tracked.length > 0, "expected tracked Gradle files");
  const violations = [];
  for (const rel of tracked) {
    const text = read(rel);
    // Match top-level `version '1.2.3'` or any `version = '1.2.3'`, without flagging CMake's `version "3.22.1"`.
    if (/^version\s*(?:=|\s)\s*['"]v?\d+\.\d+\.\d+[^'"]*['"]|^\s*version\s*=\s*['"]v?\d+\.\d+\.\d+[^'"]*['"]/m.test(text)) {
      violations.push(`${rel}: hardcodes version (read from package.json / -ProarVersion instead)`);
    }
  }
  assert.deepEqual(violations, []);
});

test("release.yml uses only actions/* and --no-daemon, and no script or workflow calls gradlew --stop", () => {
  const releaseYml = ".github/workflows/release.yml";
  assert.ok(existsSync(join(root, releaseYml)), `${releaseYml} must exist`);
  const releaseText = read(releaseYml);
  const badActions = [];
  for (const m of releaseText.matchAll(/^\s*(?:-\s*)?uses:\s*([^\s#]+)/gm)) {
    if (!m[1].startsWith("actions/")) badActions.push(m[1]);
  }
  assert.deepEqual(badActions, [], `${releaseYml} may only use actions/* (found: ${badActions.join(", ")})`);

  const files = listRepoFiles().filter(
    (f) => (f.startsWith("scripts/") || f.startsWith(".github/workflows/")) && f !== "scripts/repo-policy.test.mjs",
  );
  const violations = [];
  for (const rel of files) {
    const raw = read(rel);
    const lines = raw.replace(/\\\r?\n/g, " ").split("\n");
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (/^\s*(?:#|\/\/)/.test(line)) continue;
      if (/\bgradlew(?:\.bat)?\b[^\n]*--stop\b|\b--stop\b[^\n]*\bgradlew(?:\.bat)?\b/.test(line)) {
        violations.push(`${rel}:${i + 1}: must never call gradlew --stop`);
      }
      if (
        (rel.endsWith(".sh") || rel.endsWith(".yml") || rel.endsWith(".yaml")) &&
        /(?:^|[\s"'&|;])(?:\.\/)?gradlew(?:\.bat)?\s+/.test(line) &&
        !line.includes("--no-daemon")
      ) {
        const arr = /\$\{?([A-Za-z_][A-Za-z0-9_]*)\[@\]/.exec(line);
        const arrHasNoDaemon =
          arr && new RegExp(`\\b${arr[1]}\\+?=\\([^)]*--no-daemon`).test(raw);
        if (!arrHasNoDaemon) {
          violations.push(`${rel}:${i + 1}: gradlew invocation must pass --no-daemon`);
        }
      }
    }
  }
  assert.deepEqual(violations, []);
});

test("no repo file contains private home paths or personal email addresses", () => {
  const pathAllow = new Set([
    "scripts/repo-policy.test.mjs",
    "scripts/verify-aar.sh",
    "scripts/verify-aar.test.mjs",
    "scripts/package-release.sh",
    "scripts/package-release.test.mjs",
  ]);
  const emailAllow = new Set(["LICENSES.md", "scripts/repo-policy.test.mjs"]);

  const absPathRe = /\/srv\/|\/home\/[A-Za-z0-9._-]+|\/Users\/[A-Za-z0-9._-]+/;
  const emailRe = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g;

  const violations = [];
  for (const rel of listRepoFiles()) {
    if (rel === "package-lock.json" || rel.endsWith(".jar")) continue;
    const buf = readFileSync(join(root, rel));
    if (buf.includes(0)) continue;
    const text = buf.toString("utf8");

    if (!pathAllow.has(rel)) {
      const m = absPathRe.exec(text);
      if (m) violations.push(`${rel}: private absolute path ("${m[0]}")`);
    }
    if (!emailAllow.has(rel)) {
      const withoutUrls = text.replace(/https?:\/\/[^\s"'`<>)]+/g, "");
      for (const m of withoutUrls.matchAll(emailRe)) {
        if (!/^(?:noreply@)|@users\.noreply\.github\.com$/i.test(m[0])) {
          violations.push(`${rel}: email address ("${m[0]}")`);
          break;
        }
      }
    }
  }
  assert.deepEqual(violations, []);
});
