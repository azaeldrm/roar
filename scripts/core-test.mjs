#!/usr/bin/env node
// Builds Roar's host Rust core libraries (release JNI lib for jvm/ tests + debug cdylib for ABI tests),
// runs workspace unit/integration tests, and checks clippy with -D warnings.
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { delimiter, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const manifestPath = join(root, "engine", "Cargo.toml");
const windows = process.platform === "win32";
const cargoExe = windows ? "cargo.exe" : "cargo";

const env = { ...process.env };
function hasProgram(bin) {
  const res = spawnSync(bin, ["--version"], { env, stdio: "ignore" });
  return !res.error && res.status === 0;
}

if (!hasProgram(cargoExe)) {
  const cargoBin = join(homedir(), ".cargo", "bin");
  if (existsSync(join(cargoBin, cargoExe))) {
    env.PATH = env.PATH ? `${cargoBin}${delimiter}${env.PATH}` : cargoBin;
  }
}

if (!hasProgram(cargoExe)) {
  console.error("Could not find cargo on PATH or in ~/.cargo/bin. Install Rust via https://rustup.rs/.");
  process.exit(1);
}

function run(cmd, args) {
  const res = spawnSync(cmd, args, { cwd: root, env, stdio: "inherit" });
  if (res.error) {
    console.error(res.error.message);
    process.exit(1);
  }
  if (res.status !== 0) process.exit(res.status ?? 1);
}

// 1. Build host release libroar.so with JNI exports for Kotlin jvm/ tests.
run(cargoExe, ["build", "--manifest-path", manifestPath, "-p", "roar-abi", "--release", "--lib", "--features", "jni"]);

// 2. Build debug libroar.so with jni,vulkan,hexagon so ABI/export tests inspect the fresh cdylib.
run(cargoExe, ["build", "--manifest-path", manifestPath, "-p", "roar-abi", "--lib", "--features", "jni,vulkan,hexagon"]);

// 3. Run Rust workspace tests (skipping #[ignore] hardware/model tests).
run(cargoExe, [
  "test",
  "--manifest-path",
  manifestPath,
  "--workspace",
  "--features",
  "roar-abi/jni,roar-abi/vulkan,roar-abi/hexagon",
]);

// 4. Lint all targets strictly with clippy.
run(cargoExe, [
  "clippy",
  "--manifest-path",
  manifestPath,
  "--workspace",
  "--all-targets",
  "--features",
  "roar-abi/jni,roar-abi/vulkan,roar-abi/hexagon",
  "--",
  "-D",
  "warnings",
]);
