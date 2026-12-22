// Full verification gate for Roar (local & CI): model catalog freshness, TypeScript build (dist/), typecheck,
// TS unit tests, Expo plugin tests, APK check / toolchain / AAR verify / release package script tests,
// Kotlin<->TS<->Mock contract tests, repository pin/packaging policy tests, core C++ tests (including host JNI build),
// and Kotlin JVM tests.
import { spawnSync } from "node:child_process";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const windows = process.platform === "win32";
const npmCmd = windows ? "npm.cmd" : "npm";
const gradleCmd = windows ? "gradlew.bat" : "./gradlew";
const jniLibName =
  process.platform === "darwin"
    ? "libroar_core_jni.dylib"
    : windows
      ? "roar_core_jni.dll"
      : "libroar_core_jni.so";
const coreJniLib = join(root, "core", "build", "check", jniLibName);

const steps = [
  { name: "model catalog", cmd: process.execPath, args: ["scripts/gen-catalog.mjs", "--check"] },
  { name: "build (TS -> dist)", cmd: npmCmd, args: ["run", "build"] },
  { name: "typecheck (TS)", cmd: npmCmd, args: ["run", "typecheck"] },
  { name: "unit tests (TS)", cmd: npmCmd, args: ["run", "test:ts"] },
  { name: "Expo plugin tests", cmd: npmCmd, args: ["run", "test:plugin"] },
  { name: "release APK check tests", cmd: npmCmd, args: ["run", "test:apk-check"] },
  { name: "Hexagon toolchain script tests", cmd: npmCmd, args: ["run", "test:toolchain"] },
  { name: "AAR verification tests", cmd: npmCmd, args: ["run", "test:verify-aar"] },
  { name: "release packaging tests", cmd: npmCmd, args: ["run", "test:package-release"] },
  { name: "native contract tests", cmd: npmCmd, args: ["run", "test:contract"] },
  { name: "repo policy tests", cmd: npmCmd, args: ["run", "test:policy"] },
  { name: "core C++ tests", cmd: process.execPath, args: ["scripts/core-test.mjs"] },
  {
    name: "Kotlin JVM tests",
    cmd: gradleCmd,
    args: ["test", "--console=plain", "--no-daemon", `-Droar.core.library=${coreJniLib}`],
    cwd: join(root, "jvm"),
  },
];

const failed = [];
for (const s of steps) {
  console.log(`\n━━ ${s.name} ━━`);
  const r = spawnSync(s.cmd, s.args, { cwd: s.cwd ?? root, stdio: "inherit", shell: windows && s.cmd !== process.execPath });
  if (r.error) console.error(r.error.message);
  if (r.status !== 0) failed.push(s.name);
}
console.log(failed.length ? `\nCheck failed: ${failed.join(", ")} (of ${steps.length} steps).` : `\nCheck passed: all ${steps.length} steps.`);
process.exit(failed.length ? 1 : 0);
