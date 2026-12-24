// Tamper tests: each hygiene check must reject a repository with one broken rule, and must name the offending file.
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import * as hygiene from "./hygiene.mjs";
import { ignored, Repo } from "./repo.mjs";

const real = new Repo();
const edited = (path, change) => ({ [path]: change(real.read(path)) });
const append = (path, text) => edited(path, (old) => old + text);

const cases = [
  // [check, what is broken, overlay, expected violation]
  ["agentFiles", "CLAUDE.md", { "CLAUDE.md": "x" }, /^CLAUDE\.md: use AGENTS\.md/],
  ["agentFiles", "nested GEMINI.md", { "core/GEMINI.md": "x" }, /^core\/GEMINI\.md: use AGENTS\.md/],
  ["agentFiles", "CLAUDE.local.md", { "bindings/claude.local.md": "x" }, /^bindings\/claude\.local\.md/],
  ["agentFiles", "missing AGENTS.md", { "AGENTS.md": null }, /^AGENTS\.md: missing/],

  ["privateOrGenerated", "keystore", { "android/release.keystore": "x" }, /release\.keystore \(signing keys\)/],
  ["privateOrGenerated", ".env", { ".env.production": "x" }, /\.env\.production \(secrets\)/],
  ["privateOrGenerated", "scratch file", { ".local/notes.txt": "x" }, /local scratch files/],
  ["privateOrGenerated", "core build output", { "core/build/a.txt": "x" }, /generated core C\+\+ build output/],
  ["privateOrGenerated", "connector build output", { "bindings/rust/target/a.txt": "x" }, /generated connector build output/],

  ["privatePathsAndEmails", "Linux home path", append("src/hints.ts", "// /home/alice/roar\n"), /^src\/hints\.ts: .*\/home\/alice/],
  ["privatePathsAndEmails", "macOS home path", { "docs/a.md": "see /Users/alice/x" }, /^docs\/a\.md: .*\/Users\/alice/],
  ["privatePathsAndEmails", "server path", { "docs/a.md": "see /srv/code/x" }, /^docs\/a\.md: private absolute path/],
  ["privatePathsAndEmails", "email", append("README.md", "\nalice@example.org\n"), /^README\.md: email address \("alice@example\.org"\)/],

  ["binariesInGit", "native library", { "android-core/src/main/x.so": "x" }, /x\.so: binary file extension/],
  ["binariesInGit", "prebuilt folder", { "android-core/prebuilt/a.txt": "x" }, /tracked file under prebuilt/],
  ["binariesInGit", "NUL byte", { "core/blob.dat": Buffer.from([1, 0, 2]) }, /^core\/blob\.dat: contains NUL byte/],

  ["identicalCopies", "roar.h copy", append("bindings/go/roar.h", "\n"), /^bindings\/go\/roar\.h: differs from core\/include\/roar\.h/],
  ["identicalCopies", "original roar.h", append("core/include/roar.h", "\n"), /^bindings\/flutter\/roar_dart\/src\/roar\.h: differs/],
  ["identicalCopies", "hints golden data", append("bindings/blood/testdata/hints-golden.json", " "), /^bindings\/blood\/testdata\/hints-golden\.json/],
  ["identicalCopies", "ABI layout data", { "bindings/rust/roar-sys/tests/data/layout-lp64.json": null }, /layout-lp64\.json: differs/],
  ["identicalCopies", "licence text", append("bindings/go/LICENSE", "x"), /^bindings\/go\/LICENSE: differs from LICENSE/],
  ["identicalCopies", "Gradle wrapper", append("jvm/gradlew", "\n"), /^jvm\/gradlew: differs from android-core\/gradlew/],

  ["singleHomes", "copied shell helper", append("scripts/build-aar.sh", "\nsha256_write() {\n  :\n}\n"), /^scripts\/build-aar\.sh: "sha256_write\(\)" belongs in scripts\/lib\/cli\.sh/],
  ["singleHomes", "copied test builder", append("scripts/verify-aar.test.mjs", "\nfunction makeZip() {}\n"), /belongs in scripts\/lib\/test-artifacts\.mjs/],
  ["singleHomes", "copied fake API struct", append("core/tests/engine_unit.cpp", "\nstruct RunPlan {};\n"), /belongs in core\/tests\/fake_transcribe\.h/],
  ["singleHomes", "home removed", { "scripts/lib/cli.sh": "" }, /^scripts\/lib\/cli\.sh: no longer defines/],
  ["singleHomes", "unlisted source", { "core/src/extra.cpp": "" }, /^core\/src\/extra\.cpp: not listed/],
  ["singleHomes", "missing source", { "core/src/log.cpp": null }, /lists missing core\/src\/log\.cpp/],
  ["singleHomes", "second source list", append("core/cmake/host.cmake", "\nadd_library(x src/engine_run.cpp)\n"), /^core\/cmake\/host\.cmake: lists src\/engine_run\.cpp itself/],
  ["singleHomes", "second source list on Android", append("android-core/src/main/cpp/CMakeLists.txt", "\nadd_library(x ${ROAR_CORE_DIR}/src/log.cpp)\n"), /CMakeLists\.txt: lists src\/log\.cpp itself/],

  ["ignoreFiles", "source file ignored", append(".gitignore", "\nhints.ts\n"), /^\.gitignore: matches the source file src\/hints\.ts/],
  ["ignoreFiles", "nested .gitignore hides a source", append("bindings/go/.gitignore", "\nstore.go\n"), /^bindings\/go\/\.gitignore: matches the source file bindings\/go\/store\.go/],
  ["ignoreFiles", "build output not covered", edited(".gitignore", (t) => t.replace("node_modules/\n", "")), /does not cover node_modules\//],
  ["ignoreFiles", "nested build output not covered", { "bindings/rust/.gitignore": "" }, /does not cover bindings\/rust\/target\//],
  ["ignoreFiles", "missing .ignore", { ".ignore": null }, /^\.ignore: missing/],
  ["ignoreFiles", ".ignore hides code", append(".ignore", "\n*.kt\n"), /^\.ignore: hides android-core\/.*\.kt from search/],

  ["gradleDaemons", "--stop in a script", append("scripts/build-aar.sh", "\n./gradlew --stop\n"), /^scripts\/build-aar\.sh:\d+: must never call gradlew --stop/],
  ["gradleDaemons", "--stop over two lines", { "scripts/x.sh": "./gradlew \\\n  --stop\n" }, /^scripts\/x\.sh:1: must never call gradlew --stop/],
  ["gradleDaemons", "--stop in a workflow", append(".github/workflows/check.yml", "\n      - run: cd jvm && ./gradlew --stop\n"), /check\.yml:\d+: must never call/],
  ["gradleDaemons", "--stop in package.json", edited("package.json", (t) => t.replace("./gradlew test", "./gradlew --stop && ./gradlew test")), /^package\.json:\d+: must never call/],
  ["gradleDaemons", "--stop in a connector script", { "bindings/go/run.sh": "gradlew --stop\n" }, /^bindings\/go\/run\.sh:1: must never call/],
  ["gradleDaemons", "missing --no-daemon", { "scripts/x.sh": "./gradlew assembleRelease\n" }, /^scripts\/x\.sh:1: gradlew invocation must pass --no-daemon/],

  ["layers", "JNI in core", append("core/src/log.cpp", "\n#include <jni.h>\n"), /^core\/src\/log\.cpp: forbidden #include/],
  ["layers", "Expo in core", append("core/src/log.cpp", "\n// for Expo\n"), /^core\/src\/log\.cpp: mentions expo/],
  ["layers", "React in android-core", append("android-core/src/main/java/dev/azaeldrm/roar/Wav.kt", "\n// React\n"), /Wav\.kt: mentions "React"/],
  ["layers", "bindings/ in core", append("core/CMakeLists.txt", "\n# see bindings/go\n"), /^core\/CMakeLists\.txt: references bindings\//],
];

for (const [check, what, overlay, expected] of cases) {
  test(`${check} rejects: ${what}`, () => {
    const found = hygiene[check](new Repo(overlay));
    assert.ok(found.some((v) => expected.test(v)), `expected ${expected}, got:\n${found.join("\n") || "(nothing)"}`);
  });
}

test("every hygiene check has a tamper test", () => {
  const checks = Object.keys(hygiene).filter((name) => name !== "namesBannedThings");
  assert.deepEqual(checks.filter((name) => !cases.some(([check]) => check === name)), []);
});

test("agentFiles rejects symlinks, dangling ones too", () => {
  const dir = mkdtempSync(join(tmpdir(), "roar-symlink-"));
  try {
    mkdirSync(join(dir, "sub"));
    symlinkSync("missing", join(dir, "sub/link"));
    class LinkRepo extends Repo {
      files() {
        return ["AGENTS.md", "sub/link"];
      }
      isSymlink(path) {
        return path === "sub/link" && super.isSymlink(path, dir);
      }
    }
    assert.deepEqual(hygiene.agentFiles(new LinkRepo()), ["sub/link: symlink"]);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("gradleDaemons accepts comments and argument arrays that hold --no-daemon", () => {
  const ok = { "scripts/x.sh": '# never ./gradlew --stop\nargs=(--no-daemon)\n./gradlew "${args[@]}"\n' };
  assert.deepEqual(hygiene.gradleDaemons(new Repo(ok)), []);
});

test("ignored() returns exactly the matching paths", () => {
  assert.deepEqual(ignored("a/\n*.log\n", ["a/x", "b/x", "c.log"]), ["a/x", "c.log"]);
  assert.deepEqual(ignored("a/\n", ["b/x"]), []);
});
