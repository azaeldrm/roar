import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const repoRoot = fileURLToPath(new URL("..", import.meta.url));
const appPlugin = require("../app.plugin.js");
const { applyGradleProperties, validateArchitectures, validateHexagon } = require("./with-roar.js");

const prop = (list, key) => list.find((p) => p.type === "property" && p.key === key)?.value;

test("app.plugin.js exports the plugin function and package.json exposes it", () => {
  assert.equal(typeof appPlugin, "function");
  const pkg = require("../package.json");
  assert.equal(pkg.exports["./app.plugin.js"], "./app.plugin.js");
  assert.equal(pkg.exports["./package.json"], "./package.json");
  assert.equal(pkg.exports["./plugin"], "./app.plugin.js");
});

test("enables useLegacyPackaging, raises minSdkVersion >= 31, and sets arm64-v8a,x86_64 by default", () => {
  const out = applyGradleProperties([
    { type: "property", key: "expo.useLegacyPackaging", value: "false" },
    { type: "property", key: "android.minSdkVersion", value: "24" },
    { type: "property", key: "org.gradle.jvmargs", value: "-Xmx2g" },
  ]);
  assert.equal(prop(out, "expo.useLegacyPackaging"), "true");
  assert.equal(prop(out, "android.minSdkVersion"), "31");
  assert.equal(prop(out, "reactNativeArchitectures"), "arm64-v8a,x86_64");
  assert.equal(prop(out, "org.gradle.jvmargs"), "-Xmx2g");
  assert.equal(prop(out, "roarHexagon"), undefined);

  // Preserves higher minSdkVersion if already set
  const higher = applyGradleProperties([{ type: "property", key: "android.minSdkVersion", value: "34" }]);
  assert.equal(prop(higher, "android.minSdkVersion"), "34");
});

test("supports custom arm64-only architectures, preserves existing, and rejects empty or unsupported ABIs", () => {
  const armOnly = applyGradleProperties([], { architectures: ["arm64-v8a"] });
  assert.equal(prop(armOnly, "reactNativeArchitectures"), "arm64-v8a");

  const preserved = applyGradleProperties(
    [{ type: "property", key: "reactNativeArchitectures", value: "arm64-v8a" }],
    { preserveArchitectures: true },
  );
  assert.equal(prop(preserved, "reactNativeArchitectures"), "arm64-v8a");

  assert.throws(() => validateArchitectures([]), /non-empty array/);
  assert.throws(() => applyGradleProperties([], { architectures: [] }), /non-empty array/);
  assert.throws(() => applyGradleProperties([], { architectures: ["armeabi-v7a"] }), /unsupported Android architectures/);
});

test("writes armArch and hexagon=false, and clears stale properties when omitted or re-enabled", () => {
  const first = applyGradleProperties([], {
    armArch: " armv8.2-a+dotprod+fp16 ",
    hexagon: false,
  });
  assert.equal(prop(first, "roarArmArch"), "armv8.2-a+dotprod+fp16");
  assert.equal(prop(first, "roarHexagon"), "false");

  // Re-prebuilding without options (or with null options) removes stale properties
  const cleared = applyGradleProperties(first, null);
  assert.equal(prop(cleared, "roarArmArch"), undefined);
  assert.equal(prop(cleared, "roarHexagon"), undefined);

  const reenabled = applyGradleProperties(first, { armArch: "   ", hexagon: true });
  assert.equal(prop(reenabled, "roarArmArch"), undefined);
  assert.equal(prop(reenabled, "roarHexagon"), undefined);

  assert.equal(validateHexagon(undefined), true);
  assert.equal(validateHexagon(true), true);
  assert.equal(validateHexagon(false), false);
  assert.throws(() => applyGradleProperties([], { hexagon: "false" }), /hexagon must be a boolean/);
});

test("resolves expo/config-plugins and @expo/config-plugins from a consumer project when roar is symlinked", () => {
  const dir = mkdtempSync(join(tmpdir(), "roar-plugin-symlink-"));
  const origCwd = process.cwd();
  try {
    // 1. Resolve expo/config-plugins from config._internal.projectRoot even when roar is symlinked from outside.
    const appA = join(dir, "app-expo");
    mkdirSync(join(appA, "node_modules", "expo"), { recursive: true });
    symlinkSync(repoRoot, join(appA, "node_modules", "roar"), "dir");
    writeFileSync(
      join(appA, "node_modules", "expo", "package.json"),
      JSON.stringify({ name: "expo", exports: { "./config-plugins": "./config-plugins.js" } }),
    );
    writeFileSync(
      join(appA, "node_modules", "expo", "config-plugins.js"),
      `exports.withGradleProperties = (config, mod) => {
        const next = mod({ ...config, modResults: [...(config.modResults || [])] });
        return { ...next, _resolvedFrom: "expo/config-plugins" };
      };`,
    );

    const linkedPluginA = createRequire(join(appA, "package.json"))("roar/app.plugin.js");
    const resA = linkedPluginA(
      { _internal: { projectRoot: appA }, modResults: [] },
      { hexagon: false, architectures: ["arm64-v8a"] },
    );
    assert.equal(resA._resolvedFrom, "expo/config-plugins");
    assert.equal(prop(resA.modResults, "expo.useLegacyPackaging"), "true");
    assert.equal(prop(resA.modResults, "android.minSdkVersion"), "31");
    assert.equal(prop(resA.modResults, "reactNativeArchitectures"), "arm64-v8a");
    assert.equal(prop(resA.modResults, "roarHexagon"), "false");

    // 2. Fall back to @expo/config-plugins via process.cwd() when _internal.projectRoot is absent.
    const appB = join(dir, "app-scoped");
    mkdirSync(join(appB, "node_modules", "@expo", "config-plugins"), { recursive: true });
    symlinkSync(repoRoot, join(appB, "node_modules", "roar"), "dir");
    writeFileSync(
      join(appB, "node_modules", "@expo", "config-plugins", "package.json"),
      JSON.stringify({ name: "@expo/config-plugins", main: "index.js" }),
    );
    writeFileSync(
      join(appB, "node_modules", "@expo", "config-plugins", "index.js"),
      `exports.withGradleProperties = (config, mod) => {
        const next = mod({ ...config, modResults: [...(config.modResults || [])] });
        return { ...next, _resolvedFrom: "@expo/config-plugins" };
      };`,
    );

    process.chdir(appB);
    const linkedPluginB = createRequire(join(appB, "package.json"))("roar/app.plugin.js");
    const resB = linkedPluginB({ modResults: [] });
    assert.equal(resB._resolvedFrom, "@expo/config-plugins");
    assert.equal(prop(resB.modResults, "expo.useLegacyPackaging"), "true");
    assert.equal(prop(resB.modResults, "roarHexagon"), undefined);
  } finally {
    process.chdir(origCwd);
    rmSync(dir, { recursive: true, force: true });
  }
});
