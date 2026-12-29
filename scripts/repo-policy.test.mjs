// Repository invariants for Roar. General hygiene (agent files, private data, binaries, copies, single homes, ignore
// files, Gradle daemons, layers) lives in scripts/policy/hygiene.mjs; the checks tied to Roar's catalog, notices, release
// scripts, and npm package are below.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { generateOutputs } from "./gen-catalog.mjs";
import * as hygiene from "./policy/hygiene.mjs";
import { Repo, root } from "./policy/repo.mjs";

const windows = process.platform === "win32";
const read = (p) => readFileSync(join(root, p), "utf8");
const readCatalog = () => JSON.parse(read("core/models.json"));

const repo = new Repo();
const listRepoFiles = () => repo.files();
const listTrackedFiles = () => repo.tracked();

for (const [rule, check] of [
  ["agents read AGENTS.md only, and git holds no symlink", hygiene.agentFiles],
  ["nothing private or generated is tracked in git", hygiene.privateOrGenerated],
  ["no file contains private home paths or personal email addresses", hygiene.privatePathsAndEmails],
  ["no prebuilt or other native binary is in git (Gradle wrapper jars and site media excepted)", hygiene.binariesInGit],
  ["copies that packages must ship are byte-identical", hygiene.identicalCopies],
  ["shared helpers have one home", hygiene.singleHomes],
  [".gitignore covers build output only, and .ignore hides search noise only", hygiene.ignoreFiles],
  ["Gradle runs with --no-daemon and nothing calls gradlew --stop", hygiene.gradleDaemons],
  ["core/, engine/, and android-core/ stay free of the layers above them", hygiene.layers],
  ["engine/ calls dlopen() only with allowlisted sonames and RTLD_NOW | RTLD_LOCAL", hygiene.allowlistedDlopen],
]) {
  test(rule, () => assert.deepEqual(check(repo), []));
}

test("generated catalog files are current with core/models.json", () => {
  execFileSync(process.execPath, [join(root, "scripts/gen-catalog.mjs"), "--check"], {
    cwd: root,
    encoding: "utf8",
    stdio: "pipe",
  });
});

test("no repo file mentions QNN, ONNX Runtime, roar_npu, or Qualcomm AI Hub", () => {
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
    if (hygiene.namesBannedThings(rel) || rel.endsWith(".jar")) continue;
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
  const forbidden = [
    [/libroar_opencl/i, "libroar_opencl"],
    [/SpeechOpencl/i, "SpeechOpencl"],
    [/ROAR_OPENCL/i, "ROAR_OPENCL"],
    [/GGML_OPENCL/i, "GGML_OPENCL"],
  ];
  const violations = [];
  for (const rel of listTrackedFiles()) {
    if (hygiene.namesBannedThings(rel) || rel === "README.md" || rel.endsWith(".jar")) continue; // README: upgrade notes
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
    catalog.fastrpc.sha256,
    catalog.fastrpc.commit,
    catalog.hexagonToolchain.commit,
    ...modelCommits,
    ...catalog.files.map((f) => f.sha256),
  ]);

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
    ["fastrpc", catalog.fastrpc.commit],
    ["hexagonToolchain", catalog.hexagonToolchain.commit],
  ]) {
    assert.ok(notice.includes(commit), `NOTICE must state ${label} commit ${commit}`);
  }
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
    "handy-computer/parakeet-ultra-gguf",
    "handy-computer/parakeet-tdt_ctc-110m-gguf",
  ]) {
    assert.ok(notice.includes(upstreamRepo), `NOTICE must retain upstream origin ${upstreamRepo}`);
    assert.ok(licenses.includes(upstreamRepo), `LICENSES.md must retain upstream origin ${upstreamRepo}`);
  }
  assert.ok(readme.includes("handy-computer"), "README.md must retain handy-computer upstream provenance");
  const whisperSmallNotice = notice.match(/Whisper small,[\s\S]*?(?=\n\n  Cohere|\n*$)/)?.[0] ?? "";
  assert.match(whisperSmallNotice, /Apache License 2\.0/, "NOTICE must attribute Whisper small as Apache License 2.0");
  assert.doesNotMatch(whisperSmallNotice, /\bMIT\b/, "NOTICE must not attribute Whisper small as MIT");

  const parakeetNotice = notice.match(/Parakeet Ultra,[\s\S]*$/)?.[0] ?? "";
  for (const author of ["by Moondream", "by NVIDIA", "https://creativecommons.org/licenses/by/4.0/"]) {
    assert.ok(parakeetNotice.includes(author), `NOTICE must credit the Parakeet models: ${author}`);
  }
  assert.ok(licenses.includes("Creative Commons Attribution 4.0 International Public License"), "LICENSES.md must include the CC-BY-4.0 text");

  assert.ok(notice.includes("XNNPACK"), "NOTICE must include Google XNNPACK attribution");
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
  assert.ok(readme.includes("libroar.so"), "README.md must document unified libroar.so");
  assert.ok(readme.includes("libroar_dsp_skel_v"), "README.md must document libroar_dsp_skel_v{73,75,79}.so");
});

test("Rust engine uses panic=abort with zero external dependencies", () => {
  const cargoWorkspace = read("engine/Cargo.toml");
  assert.match(
    cargoWorkspace,
    /\[profile\.release\][\s\S]*?\bpanic\s*=\s*"abort"/,
    'engine/Cargo.toml [profile.release] must set panic = "abort"',
  );

  const crateManifests = listRepoFiles().filter((f) => /^engine\/crates\/[^/]+\/Cargo\.toml$/.test(f));
  assert.ok(crateManifests.length >= 5, "expected engine crate Cargo.toml manifests");
  const badDeps = [];
  for (const rel of crateManifests) {
    const text = read(rel);
    const depsBlock = text.match(/\[dependencies\]([\s\S]*?)(?=\n\[|$)/)?.[1] ?? "";
    for (const rawLine of depsBlock.split("\n")) {
      const line = rawLine.trim();
      if (!line || line.startsWith("#")) continue;
      if (!/\bpath\s*=\s*"\.\.\//.test(line)) {
        badDeps.push(`${rel}: external dependency "${line}"`);
      }
    }
  }
  assert.deepEqual(badDeps, []);
});

test("Rust and DSP builds strip absolute build-machine paths", () => {
  const nativeGradle = read("android-core/gradle/roar-native.gradle");
  assert.match(nativeGradle, /--remap-path-prefix=/, "roar-native.gradle must pass --remap-path-prefix to rustc");
  const dspBuild = read("engine/dsp/roar_dsp/build_dsp.sh");
  assert.match(dspBuild, /-ffile-prefix-map=/, "build_dsp.sh must pass -ffile-prefix-map= to Hexagon clang");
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

test("engine/dsp/roar_dsp/ and engine/crates/roar-hexagon/ ship no binaries and mention no Qualcomm Hexagon SDK headers or proprietary notices", () => {
  const hexFiles = listRepoFiles().filter(
    (f) => f.startsWith("engine/dsp/roar_dsp/") || f.startsWith("engine/crates/roar-hexagon/"),
  );
  assert.ok(hexFiles.length > 0, "expected files under engine/dsp/roar_dsp/ and engine/crates/roar-hexagon/");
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
      violations.push(`${rel}: binary file extension not allowed`);
      continue;
    }
    const buf = readFileSync(join(root, rel));
    if (buf.includes(0)) {
      violations.push(`${rel}: contains NUL byte (binary file not allowed)`);
      continue;
    }
    const text = buf.toString("utf8");
    for (const [re, why] of forbiddenText) {
      if (re.test(text)) {
        violations.push(`${rel}: ${why}`);
      }
    }
    if (!rel.startsWith("engine/dsp/roar_dsp/include/")) {
      for (const m of text.matchAll(/#\s*include\s*[<"]((HAP_[^">]+|qurt[^">]*)\.h)[">]/g)) {
        const hdr = m[1];
        if (!rel.startsWith("engine/dsp/roar_dsp/") || !existsSync(join(root, "engine/dsp/roar_dsp/include", hdr))) {
          violations.push(`${rel}: includes HAP/QuRT header ${hdr} not found in clean-room engine/dsp/roar_dsp/include/`);
        }
      }
    }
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
  assert.ok(!apkCheck.includes('has_entry "lib/arm64-v8a/libroar_vulkan.so"'), "release-apk-check.sh must not require retired libroar_vulkan.so");
  assert.ok(!apkCheck.includes('has_entry "lib/arm64-v8a/libroar_hexagon.so"'), "release-apk-check.sh must not require retired libroar_hexagon.so");
  assert.ok(apkCheck.includes("libroar_opencl"), "release-apk-check.sh must reject retired libroar_opencl.so");
  assert.ok(apkCheck.includes("libroar_vulkan"), "release-apk-check.sh must reject retired libroar_vulkan.so");
  assert.ok(apkCheck.includes("libroar_hexagon"), "release-apk-check.sh must reject retired libroar_hexagon.so");
  assert.ok(apkCheck.includes("libggml-htp"), "release-apk-check.sh must reject retired libggml-htp*.so");
  assert.ok(apkCheck.includes("libvulkan.so"), "release-apk-check.sh must forbid packaging libvulkan.so");
  assert.ok(apkCheck.includes("assets/dsp/libroar_dsp_skel_"), "release-apk-check.sh must require assets/dsp/libroar_dsp_skel_v{73,75,79}.so");
  assert.ok(apkCheck.includes("--no-hexagon"), "release-apk-check.sh must support --no-hexagon");

  const nativeGradle = read("android-core/gradle/roar-native.gradle");
  assert.ok(nativeGradle.includes("libroar.so"), "roar-native.gradle must build/stage unified libroar.so");
  for (const legacy of ["libroar_opencl.so", "libroar_vulkan.so", "libroar_hexagon.so", "libggml-htp"]) {
    assert.ok(!nativeGradle.includes(legacy), `roar-native.gradle must not include retired ${legacy}`);
  }
  assert.ok(nativeGradle.includes("libroar_dsp_skel_"), "roar-native.gradle must stage libroar_dsp_skel_v{73,75,79}.so");
  assert.match(nativeGradle, /"v73".*"v75".*"v79"/, "roar-native.gradle must target v73, v75, and v79 DSP skeletons");

  const coreTest = read("scripts/core-test.mjs");
  assert.match(coreTest, /"test"/, "scripts/core-test.mjs must run cargo test");
  assert.match(coreTest, /"clippy"/, "scripts/core-test.mjs must run cargo clippy");
  assert.match(coreTest, /"warnings"/, "scripts/core-test.mjs must pass -D warnings to clippy");
  assert.doesNotMatch(coreTest, /\b(?:cmake|ctest)\b/i, "scripts/core-test.mjs must not invoke CMake/CTest");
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
    "core/models.json",
    "core/include/roar.h",
    "engine/Cargo.toml",
    "engine/Cargo.lock",
    "engine/crates/roar-abi/Cargo.toml",
    "engine/crates/roar-core/Cargo.toml",
    "engine/crates/roar-cpu/Cargo.toml",
    "engine/crates/roar-vulkan/Cargo.toml",
    "engine/crates/roar-hexagon/Cargo.toml",
    "engine/dsp/roar_dsp/build_dsp.sh",
    "android-core/build.gradle",
    "android-core/gradle/roar-native.gradle",
    "android-core/consumer-rules.pro",
    "android-core/src/main/AndroidManifest.xml",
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

  assert.ok(paths.some((p) => /^engine\/crates\/roar-abi\/src\/.*\.rs$/.test(p)), "npm pack must include Rust engine sources");
  assert.ok(paths.some((p) => /^android-core\/src\/main\/java\/.*\.kt$/.test(p)), "npm pack must include android-core Kotlin sources");

  const forbidden = [
    [/(^|\/)(?:build|\.cxx|\.gradle|\.kotlin|\.local)\//, "build or scratch output"],
    [/^engine\/target\//, "Rust build output"],
    [/^core\/patches\//, "retired C++ patches"],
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

test("release.yml uses only actions/*", () => {
  const releaseYml = ".github/workflows/release.yml";
  assert.ok(existsSync(join(root, releaseYml)), `${releaseYml} must exist`);
  const releaseText = read(releaseYml);
  const badActions = [];
  for (const m of releaseText.matchAll(/^\s*(?:-\s*)?uses:\s*([^\s#]+)/gm)) {
    if (!m[1].startsWith("actions/")) badActions.push(m[1]);
  }
  assert.deepEqual(badActions, [], `${releaseYml} may only use actions/* (found: ${badActions.join(", ")})`);
});

