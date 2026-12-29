// Tests scripts/build-hexagon-toolchain.sh stamp and header verification using a temporary destination
// and fake git/cmake/ninja binaries on PATH (no network access, no real LLVM build).
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const script = join(root, "scripts", "build-hexagon-toolchain.sh");
const catalog = JSON.parse(readFileSync(join(root, "core", "models.json"), "utf8"));
const LLVM_COMMIT = catalog.hexagonToolchain.commit;

const TOOLS = ["clang", "ld.lld", "llvm-mc", "llvm-readelf", "llvm-objdump", "llvm-nm", "llvm-ar"];
const HEADERS = ["hexagon_types.h", "hvx_hexagon_protos.h", "hmx_hexagon_protos.h"];

function writeExec(filePath, content) {
  writeFileSync(filePath, content, "utf8");
  chmodSync(filePath, 0o755);
}

function populateTools(buildDir, { includeHeaders = HEADERS } = {}) {
  const binDir = join(buildDir, "bin");
  const resDir = join(buildDir, "lib", "clang", "20");
  const incDir = join(resDir, "include");
  mkdirSync(binDir, { recursive: true });
  mkdirSync(incDir, { recursive: true });

  for (const tool of TOOLS) {
    if (tool === "clang") {
      writeExec(
        join(binDir, tool),
        `#!/usr/bin/env bash
if [ "\${1:-}" = "-print-resource-dir" ]; then
  echo "${resDir}"
  exit 0
fi
exit 0
`,
      );
    } else {
      writeExec(join(binDir, tool), "#!/usr/bin/env bash\nexit 0\n");
    }
  }
  for (const h of includeHeaders) {
    writeFileSync(join(incDir, h), "/* stub */\n", "utf8");
  }
}

function makeFixture({ stamp = null, srcGit = false, tools = false, includeHeaders = HEADERS } = {}) {
  const work = mkdtempSync(join(tmpdir(), "roar-hexagon-tc-test-"));
  const dest = join(work, "dest");
  const fakeBin = join(work, "fakebin");
  const logFile = join(work, "calls.log");
  const srcDir = join(dest, "src");
  const buildDir = join(dest, "build");
  const stampFile = join(buildDir, ".roar-llvm-commit");

  mkdirSync(fakeBin, { recursive: true });
  mkdirSync(dest, { recursive: true });

  if (srcGit) {
    mkdirSync(join(srcDir, ".git"), { recursive: true });
  }
  if (tools) {
    populateTools(buildDir, { includeHeaders });
  }
  if (stamp !== null) {
    mkdirSync(buildDir, { recursive: true });
    writeFileSync(stampFile, `${stamp}\n`, "utf8");
  }

  writeExec(
    join(fakeBin, "git"),
    `#!/usr/bin/env bash
echo "git $*" >> "${logFile}"
for arg in "$@"; do
  if [ "$arg" = "rev-parse" ]; then
    echo "\${FAKE_GIT_HEAD:-}"
    exit 0
  fi
done
if [[ "$*" == *" init "* ]]; then
  mkdir -p "${srcDir}/.git"
fi
exit 0
`,
  );

  writeExec(
    join(fakeBin, "cmake"),
    `#!/usr/bin/env bash
if [ "\${1:-}" = "--version" ]; then
  echo "cmake version 3.31.6"
  exit 0
fi
stamp_state="absent"
[ -f "${stampFile}" ] && stamp_state="present"
echo "cmake stamp=$stamp_state" >> "${logFile}"
if [ "\${FAKE_CMAKE_FAIL:-0}" = "1" ]; then
  exit 1
fi
exit 0
`,
  );

  writeExec(
    join(fakeBin, "ninja"),
    `#!/usr/bin/env bash
stamp_state="absent"
[ -f "${stampFile}" ] && stamp_state="present"
echo "ninja stamp=$stamp_state" >> "${logFile}"
if [ "\${FAKE_NINJA_FAIL:-0}" = "1" ]; then
  exit 1
fi
mkdir -p "${buildDir}/bin" "${buildDir}/lib/clang/20/include"
for t in ${TOOLS.join(" ")}; do
  if [ "$t" = "clang" ]; then
    cat > "${buildDir}/bin/$t" <<'CLANG'
#!/usr/bin/env bash
if [ "\${1:-}" = "-print-resource-dir" ]; then
  echo "${buildDir}/lib/clang/20"
  exit 0
fi
exit 0
CLANG
  else
    printf '#!/usr/bin/env bash\nexit 0\n' > "${buildDir}/bin/$t"
  fi
  chmod +x "${buildDir}/bin/$t"
done
if [ "\${FAKE_SKIP_HEADERS:-0}" != "1" ]; then
  for h in ${HEADERS.join(" ")}; do
    printf '/* stub */\n' > "${buildDir}/lib/clang/20/include/$h"
  done
fi
exit 0
`,
  );

  const run = (extraEnv = {}) =>
    spawnSync("bash", [script, dest], {
      cwd: root,
      encoding: "utf8",
      env: {
        ...process.env,
        PATH: `${fakeBin}${delimiter}${process.env.PATH ?? ""}`,
        FAKE_GIT_HEAD: LLVM_COMMIT,
        ...extraEnv,
      },
    });

  const readLog = () => (existsSync(logFile) ? readFileSync(logFile, "utf8") : "");
  const cleanup = () => rmSync(work, { recursive: true, force: true });

  return { dest, buildDir, stampFile, run, readLog, cleanup };
}

test("unstamped build with src at pinned commit still rebuilds and writes stamp", () => {
  const fx = makeFixture({ stamp: null, srcGit: true, tools: true, includeHeaders: HEADERS });
  try {
    const r = fx.run();
    assert.equal(r.status, 0, r.stderr);
    const log = fx.readLog();
    assert.match(log, /^cmake stamp=absent$/m, "unstamped build must invoke cmake rather than trusting src HEAD");
    assert.match(log, /^ninja stamp=absent$/m, "unstamped build must invoke ninja");
    assert.equal(readFileSync(fx.stampFile, "utf8").trim(), LLVM_COMMIT);
  } finally {
    fx.cleanup();
  }
});

test("stamped build missing required Hexagon headers triggers rebuild and fails if headers stay missing", () => {
  const fx = makeFixture({ stamp: LLVM_COMMIT, srcGit: true, tools: true, includeHeaders: [] });
  try {
    const rFail = fx.run({ FAKE_SKIP_HEADERS: "1" });
    assert.notEqual(rFail.status, 0, "must fail when required Hexagon headers are absent after build");
    assert.match(fx.readLog(), /^ninja stamp=absent$/m, "must not short-circuit when Hexagon headers are missing");
    assert.equal(existsSync(fx.stampFile), false, "failed build must not leave a completion stamp");

    const rPass = fx.run();
    assert.equal(rPass.status, 0, rPass.stderr);
    assert.equal(readFileSync(fx.stampFile, "utf8").trim(), LLVM_COMMIT);
  } finally {
    fx.cleanup();
  }
});

test("stale stamp is removed before rebuild so a failed rebuild leaves no stamp", () => {
  const fx = makeFixture({ stamp: "0000000000000000000000000000000000000000", srcGit: true, tools: true });
  try {
    const r = fx.run({ FAKE_NINJA_FAIL: "1" });
    assert.notEqual(r.status, 0, "expected failure when ninja fails");
    const log = fx.readLog();
    assert.match(log, /^cmake stamp=absent$/m, "stamp must be deleted before cmake runs");
    assert.match(log, /^ninja stamp=absent$/m, "stamp must be deleted before ninja runs");
    assert.equal(existsSync(fx.stampFile), false, "failed rebuild must not leave stale stamp behind");
  } finally {
    fx.cleanup();
  }
});

test("fully stamped build with all tools and Hexagon headers short-circuits cleanly", () => {
  const fx = makeFixture({ stamp: LLVM_COMMIT, srcGit: true, tools: true, includeHeaders: HEADERS });
  try {
    const r = fx.run({ FAKE_CMAKE_FAIL: "1", FAKE_NINJA_FAIL: "1" });
    assert.equal(r.status, 0, r.stderr);
    assert.match(r.stdout, /Hexagon LLVM toolchain ready/);
    assert.equal(fx.readLog(), "", "ready build must not invoke git, cmake, or ninja");
  } finally {
    fx.cleanup();
  }
});
