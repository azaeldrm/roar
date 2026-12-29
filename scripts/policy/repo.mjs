// The repository as the policy checks see it. An overlay replaces, adds (string or Buffer), or removes (null) files in
// memory, so the tamper tests can break a rule without touching the disk.
import { execFileSync } from "node:child_process";
import { existsSync, lstatSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { devNull, tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

export const root = fileURLToPath(new URL("../..", import.meta.url));

export class Repo {
  #listed = new Map();

  constructor(overlay = {}) {
    this.overlay = new Map(Object.entries(overlay));
  }

  #list(...args) {
    const key = args.join(" ");
    if (!this.#listed.has(key)) {
      const out = execFileSync("git", ["ls-files", ...args, "-z"], { cwd: root, encoding: "utf8", maxBuffer: 1 << 26 });
      // lstat, so a dangling symlink still counts as a file.
      const names = new Set(out.split("\0").filter((f) => f && lstatSync(join(root, f), { throwIfNoEntry: false })));
      for (const [path, data] of this.overlay) data === null ? names.delete(path) : names.add(path);
      this.#listed.set(key, [...names].sort());
    }
    return this.#listed.get(key);
  }

  /** Tracked files plus new files that git would add. */
  files() {
    return this.#list("--cached", "--others", "--exclude-standard");
  }

  tracked() {
    return this.#list();
  }

  /** File bytes, or null when the file does not exist. */
  bytes(path) {
    if (this.overlay.has(path)) {
      const data = this.overlay.get(path);
      return data === null ? null : Buffer.from(data);
    }
    return existsSync(join(root, path)) ? readFileSync(join(root, path)) : null;
  }

  read(path) {
    return this.bytes(path)?.toString("utf8") ?? null;
  }

  /** Text of a file, or null for a missing or binary one. */
  text(path) {
    const buf = this.bytes(path);
    return buf === null || buf.includes(0) ? null : buf.toString("utf8");
  }

  isSymlink(path, base = root) {
    return !this.overlay.has(path) && lstatSync(join(base, path)).isSymbolicLink();
  }
}

/** The paths that a .gitignore-style pattern file matches. */
export function ignored(patterns, paths) {
  const dir = mkdtempSync(join(tmpdir(), "roar-policy-"));
  try {
    execFileSync("git", ["init", "-q", dir], { stdio: "ignore" });
    writeFileSync(join(dir, ".gitignore"), patterns);
    return execFileSync("git", ["-c", `core.excludesFile=${devNull}`, "check-ignore", "--no-index", "-z", "--stdin"], {
      cwd: dir,
      input: paths.join("\0"),
      encoding: "utf8",
      maxBuffer: 1 << 26,
    })
      .split("\0")
      .filter(Boolean);
  } catch (err) {
    if (err.status === 1) return []; // nothing matched
    throw err;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}
