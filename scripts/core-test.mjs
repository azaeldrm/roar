#!/usr/bin/env node
// Configures, builds, and runs Roar's host C++ core tests (and host JNI library for JVM Kotlin tests) in core/build/check.
import { spawnSync } from "node:child_process";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { availableParallelism, homedir } from "node:os";
import { delimiter, dirname, isAbsolute, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const windows = process.platform === "win32";
const exe = (name) => (windows ? `${name}.exe` : name);

function parseCmakeVersion(bin) {
  const res = spawnSync(bin, ["--version"], { encoding: "utf8" });
  if (res.error || res.status !== 0) return null;
  const m = /cmake version (\d+)\.(\d+)(?:\.(\d+))?/i.exec(res.stdout ?? "");
  if (!m) return null;
  return [Number(m[1]), Number(m[2]), Number(m[3] ?? 0)];
}

function isSupportedVersion(v) {
  return v !== null && (v[0] > 3 || (v[0] === 3 && v[1] >= 22));
}

function compareDesc(a, b) {
  const pa = a.split(".").map((n) => Number.parseInt(n, 10) || 0);
  const pb = b.split(".").map((n) => Number.parseInt(n, 10) || 0);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const diff = (pb[i] ?? 0) - (pa[i] ?? 0);
    if (diff !== 0) return diff;
  }
  return b.localeCompare(a);
}

function findCmake() {
  const candidates = [exe("cmake")];
  const sdks = [process.env.ANDROID_HOME, process.env.ANDROID_SDK_ROOT, join(homedir(), "Android", "Sdk")].filter(Boolean);
  const seenSdks = new Set();
  for (const sdk of sdks) {
    if (seenSdks.has(sdk)) continue;
    seenSdks.add(sdk);
    const cmakeRoot = join(sdk, "cmake");
    if (!existsSync(cmakeRoot)) continue;
    const versions = readdirSync(cmakeRoot).sort(compareDesc);
    for (const v of versions) {
      const bin = join(cmakeRoot, v, "bin", exe("cmake"));
      if (existsSync(bin)) candidates.push(bin);
    }
  }

  for (const bin of candidates) {
    if (isSupportedVersion(parseCmakeVersion(bin))) return bin;
  }
  return null;
}

function hasProgram(bin) {
  const res = spawnSync(bin, ["--version"], { stdio: "ignore" });
  return !res.error && res.status === 0;
}

function run(cmd, args, env) {
  const res = spawnSync(cmd, args, { cwd: root, env, stdio: "inherit" });
  if (res.error) {
    console.error(res.error.message);
    process.exit(1);
  }
  if (res.status !== 0) process.exit(res.status ?? 1);
}

const cmake = findCmake();
if (!cmake) {
  console.error("Could not find CMake 3.22+ on PATH, in $ANDROID_HOME/cmake, or in ~/Android/Sdk/cmake.");
  process.exit(1);
}

const binDir = isAbsolute(cmake) ? dirname(cmake) : null;
const env = { ...process.env };
if (binDir) {
  env.PATH = env.PATH ? `${binDir}${delimiter}${env.PATH}` : binDir;
}

const sibling = (name) => (binDir && existsSync(join(binDir, exe(name))) ? join(binDir, exe(name)) : exe(name));
const ctest = sibling("ctest");
const ninja = sibling("ninja");

const buildDir = join(root, "core", "build", "check");
const cacheFile = join(buildDir, "CMakeCache.txt");
const useNinja =
  hasProgram(ninja) &&
  (!existsSync(cacheFile) || readFileSync(cacheFile, "utf8").includes("CMAKE_GENERATOR:INTERNAL=Ninja"));

const configureArgs = ["-S", join(root, "core"), "-B", buildDir];
if (useNinja) configureArgs.push("-G", "Ninja");
configureArgs.push("-DROAR_BUILD_JVM=ON");

run(cmake, configureArgs, env);
run(cmake, ["--build", buildDir, "--parallel", String(availableParallelism())], env);
run(ctest, ["--test-dir", buildDir, "--output-on-failure", "--no-tests=error"], env);
