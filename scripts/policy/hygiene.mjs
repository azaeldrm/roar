// Repository hygiene checks. Each takes a Repo and returns its violations; scripts/repo-policy.test.mjs runs them on the
// real repository and scripts/policy/hygiene.test.mjs proves that each one catches a violation.
import { ignored } from "./repo.mjs";

/** The release checks and the policy checks must name the things they reject. */
export const namesBannedThings = (rel) =>
  /^scripts\/(?:(?:release-apk-check|verify-aar|package-release)(?:\.sh|\.test\.mjs|\/.+)|repo-policy\.test\.mjs|policy\/.+)$/.test(rel);

export function agentFiles(repo) {
  const bad = repo
    .files()
    .filter((f) => /(^|\/)(?:claude(?:\.local)?|gemini)\.md$/i.test(f))
    .map((f) => `${f}: use AGENTS.md instead`);
  if (repo.read("AGENTS.md") === null) bad.push("AGENTS.md: missing");
  return bad.concat(repo.files().filter((f) => repo.isSymlink(f)).map((f) => `${f}: symlink`));
}

export function privateOrGenerated(repo) {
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
  return repo.tracked().flatMap((f) => never.filter(([re]) => re.test(f)).map(([, why]) => `${f} (${why})`));
}

export function privatePathsAndEmails(repo) {
  const absPathRe = /\/srv\/|\/home\/[A-Za-z0-9._-]+|\/Users\/[A-Za-z0-9._-]+/;
  const emailRe = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g;
  const violations = [];
  for (const rel of repo.files()) {
    if (rel === "package-lock.json") continue;
    const text = repo.text(rel);
    if (text === null) continue;
    if (!namesBannedThings(rel)) {
      const m = absPathRe.exec(text);
      if (m) violations.push(`${rel}: private absolute path ("${m[0]}")`);
    }
    if (rel === "LICENSES.md" || /^scripts\/(?:repo-policy\.test\.mjs|policy\/)/.test(rel)) continue;
    for (const m of text.replace(/https?:\/\/[^\s"'`<>)]+/g, "").matchAll(emailRe)) {
      if (!/^(?:noreply@)|@users\.noreply\.github\.com$/i.test(m[0])) {
        violations.push(`${rel}: email address ("${m[0]}")`);
        break;
      }
    }
  }
  return violations;
}

export function binariesInGit(repo) {
  const allowed =
    /^(?:(?:android-core|jvm)\/gradle\/wrapper\/gradle-wrapper\.jar|site\/card\.png|site\/fonts\/[^/]+\.woff2)$/;
  const binaryExt = /\.(?:so|a|o|bin|elf|dll|exe|dylib|jar|aar|zip|tgz|gz|xz|apk|dex|class|wasm)$/i;
  const violations = [];
  for (const rel of repo.files()) {
    if (/(^|\/)prebuilt\//.test(rel)) violations.push(`${rel}: tracked file under prebuilt/`);
    else if (allowed.test(rel)) continue;
    else if (binaryExt.test(rel)) violations.push(`${rel}: binary file extension not allowed in git`);
    else if (repo.bytes(rel)?.includes(0)) violations.push(`${rel}: contains NUL byte (binary file not allowed in git)`);
  }
  return violations;
}

// Copies that must exist because each package ships or tests on its own. The first path is the original.
const COPIES = [
  ["core/include/roar.h", "bindings/go/roar.h", "bindings/flutter/roar_dart/src/roar.h"],
  [
    "bindings/go/testdata/hints-golden.json",
    "bindings/rust/roar/tests/data/hints-golden.json",
    "bindings/flutter/roar_dart/test/fixtures/hints-golden.json",
    "bindings/blood/testdata/hints-golden.json",
  ],
  [
    "bindings/go/testdata/layout-lp64.json",
    "bindings/rust/roar-sys/tests/data/layout-lp64.json",
    "bindings/flutter/roar_dart/test/fixtures/layout-lp64.json",
    "bindings/blood/testdata/layout-lp64.json",
  ],
  ["LICENSE", "bindings/go/LICENSE", "bindings/flutter/roar_dart/LICENSE", "bindings/flutter/roar_flutter/LICENSE"],
  ["android-core/gradlew", "jvm/gradlew"],
  ["android-core/gradlew.bat", "jvm/gradlew.bat"],
  ["android-core/gradle/wrapper/gradle-wrapper.jar", "jvm/gradle/wrapper/gradle-wrapper.jar"],
];

export function identicalCopies(repo) {
  const bad = [];
  for (const [original, ...copies] of COPIES) {
    const want = repo.bytes(original);
    if (want === null) bad.push(`${original}: missing`);
    else for (const copy of copies) if (!repo.bytes(copy)?.equals(want)) bad.push(`${copy}: differs from ${original}`);
  }
  return bad;
}

// Helpers that used to be copied between files, and the one file that may define them now.
const HOMES = [
  ["scripts/lib/cli.sh", /^\s*(?:function\s+)?(?:require_opt_arg|sha256_write|sha256_check)\s*\(\)/m, /^scripts\/.*\.sh$/],
  [
    "scripts/lib/test-artifacts.mjs",
    /\bfunction\s+(?:crc32|makeZip|makeElf64|makeHexagonElf|parseRoarHeaderFuncs)\b/,
    /^scripts\/.*\.mjs$/,
  ],
  ["core/tests/fake_transcribe.h", /\bstruct\s+(?:DeviceSpec|LoadCall|RunCall|RunPlan)\s*\{/, /^core\/tests\/.*\.(?:cpp|h)$/],
];
const SOURCE_LIST = "core/cmake/sources.cmake";

export function singleHomes(repo) {
  const bad = [];
  for (const [home, definition, where] of HOMES) {
    if (!definition.test(repo.read(home) ?? "")) bad.push(`${home}: no longer defines its shared helpers`);
    for (const rel of repo.files()) {
      const m = rel !== home && where.test(rel) && definition.exec(repo.read(rel));
      if (m) bad.push(`${rel}: "${m[0].trim()}" belongs in ${home}`);
    }
  }
  const listed = new Set([...(repo.read(SOURCE_LIST) ?? "").matchAll(/\$\{_roar_src_dir\}\/([^"\s]+)/g)].map((m) => m[1]));
  const sources = repo.files().filter((f) => /^core\/src\/.*\.cpp$/.test(f)).map((f) => f.slice("core/src/".length));
  for (const f of sources) if (!listed.has(f)) bad.push(`core/src/${f}: not listed in ${SOURCE_LIST}`);
  for (const f of listed) if (!sources.includes(f)) bad.push(`${SOURCE_LIST}: lists missing core/src/${f}`);
  for (const rel of repo.files()) {
    if (rel === SOURCE_LIST || !/^(?:core|android-core)\/.*(?:CMakeLists\.txt|\.cmake)$/.test(rel)) continue;
    for (const f of sources) {
      if (new RegExp(`(?:^|[\\s"/])src/${f.replace(/\./g, "\\.")}(?=[\\s")])`, "m").test(repo.read(rel))) {
        bad.push(`${rel}: lists src/${f} itself; use the variables from ${SOURCE_LIST}`);
      }
    }
  }
  return bad;
}

const BUILD_OUTPUT = [
  "node_modules/x", "dist/x", "coverage/x", ".local/x", "core/build/x", "android-core/prebuilt/x",
  ...["android", "android-core", "jvm"].flatMap((d) => ["build", ".gradle", ".kotlin", ".cxx"].map((o) => `${d}/${o}/x`)),
  "scripts/verify-aar/__pycache__/x", "bindings/rust/target/x", "bindings/blood/.blood/x",
  "bindings/flutter/roar_dart/.dart_tool/x", "bindings/flutter/roar_flutter/.dart_tool/x", "bindings/flutter/roar_flutter/build/x",
];
const SEARCH_NOISE =
  /^(?:src\/ordinary-words\.ts|package-lock\.json|bindings\/flutter\/roar_flutter\/example\/pubspec\.lock|(?:.*\/)?hints-golden\.json|site\/fonts\/.*)$/;

export function ignoreFiles(repo) {
  const bad = [];
  const covered = new Set();
  const files = repo.files();
  for (const file of files.filter((f) => /(^|\/)\.gitignore$/.test(f))) {
    const dir = file.slice(0, -".gitignore".length);
    const under = (paths) => paths.filter((p) => p.startsWith(dir)).map((p) => p.slice(dir.length));
    const patterns = repo.bytes(file);
    for (const p of ignored(patterns, under(files))) bad.push(`${file}: matches the source file ${dir}${p}`);
    for (const p of ignored(patterns, under(BUILD_OUTPUT))) covered.add(dir + p);
  }
  for (const p of BUILD_OUTPUT) if (!covered.has(p)) bad.push(`.gitignore: does not cover ${p.slice(0, -1)}`);
  const ignore = repo.bytes(".ignore");
  if (ignore === null) bad.push(".ignore: missing");
  else for (const p of ignored(ignore, files)) if (!SEARCH_NOISE.test(p)) bad.push(`.ignore: hides ${p} from search`);
  return bad;
}

/** Scripts, workflows, and Gradle files run Gradle with --no-daemon and never stop other projects' daemons. */
export function gradleDaemons(repo) {
  const violations = [];
  for (const rel of repo.files()) {
    if (rel.startsWith("scripts/policy/") || rel === "scripts/repo-policy.test.mjs") continue;
    const inScripts = /^(?:scripts|\.github)\//.test(rel);
    if (rel.endsWith(".md") || !(inScripts || /\.(?:sh|bash|ya?ml|gradle|kts|m?js|json)$/.test(rel))) continue;
    const raw = repo.text(rel);
    if (raw === null || !raw.includes("gradlew")) continue;
    raw.replace(/\\\r?\n/g, " ").split("\n").forEach((line, i) => {
      if (/^\s*(?:#|\/\/)/.test(line)) return;
      if (/\bgradlew(?:\.bat)?\b[^\n]*--stop\b|\b--stop\b[^\n]*\bgradlew(?:\.bat)?\b/.test(line)) {
        violations.push(`${rel}:${i + 1}: must never call gradlew --stop`);
      }
      if (
        /\.(?:sh|ya?ml)$/.test(rel) &&
        /(?:^|[\s"'&|;])(?:\.\/)?gradlew(?:\.bat)?\s+/.test(line) &&
        !line.includes("--no-daemon")
      ) {
        const arr = /\$\{?([A-Za-z_][A-Za-z0-9_]*)\[@\]/.exec(line);
        if (!(arr && new RegExp(`\\b${arr[1]}\\+?=\\([^)]*--no-daemon`).test(raw))) {
          violations.push(`${rel}:${i + 1}: gradlew invocation must pass --no-daemon`);
        }
      }
    });
  }
  return violations;
}

/** core/ knows no JNI, Android, or Expo; android-core/ knows no Expo or React; neither knows bindings/. */
export function layers(repo) {
  const violations = [];
  for (const rel of repo.files()) {
    if (!/^(?:core|android-core)\//.test(rel) || rel.endsWith(".jar")) continue;
    const text = repo.read(rel);
    if (/\bbindings[\\/]/.test(text)) violations.push(`${rel}: references bindings/`);
    if (rel.startsWith("core/")) {
      if (/#\s*include\s*[<"](?:jni\.h|android\/|[^">]*\bexpo\b)/i.test(text)) {
        violations.push(`${rel}: forbidden #include (jni.h, android/, or expo)`);
      }
      // Test sentences may say any word.
      if (!rel.startsWith("core/tests/") && /\bexpo\b/i.test(text)) violations.push(`${rel}: mentions expo`);
    } else if (!rel.startsWith("android-core/src/test/")) {
      const m = /\b(?:expo|react)\b/i.exec(text);
      if (m) violations.push(`${rel}: mentions "${m[0]}"`);
    }
  }
  return violations;
}
