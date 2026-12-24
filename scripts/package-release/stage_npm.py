"""Copies the repository into the npm staging folder and sets its version. Arguments: <repo root> <stage dir> <version>."""

import json
import os
import shutil
import subprocess
import sys

root_dir, stage_dir, stripped_ver = sys.argv[1], sys.argv[2], sys.argv[3]

raw = subprocess.check_output(
    ["git", "-C", root_dir, "ls-files", "-co", "--exclude-standard", "-z"]
)
skip_prefixes = (
    "dist/",
    "android-core/prebuilt/",
    "android-core/build/",
    "android-core/.cxx/",
    "android-core/.gradle/",
    "android-core/.kotlin/",
    "android/build/",
    "android/.cxx/",
    "android/.gradle/",
    "android/.kotlin/",
    "core/build/",
    "jvm/build/",
    ".local/",
    "node_modules/",
)

for entry in raw.split(b"\x00"):
    if not entry:
        continue
    rel = entry.decode("utf-8")
    if rel in ("dist", "android-core/prebuilt", ".local", "node_modules") or rel.startswith(skip_prefixes):
        continue
    src = os.path.join(root_dir, rel)
    if not os.path.isfile(src) or os.path.islink(src):
        continue
    dst = os.path.join(stage_dir, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)

pkg_path = os.path.join(stage_dir, "package.json")
with open(pkg_path, "r", encoding="utf-8") as f:
    pkg = json.load(f)
pkg["version"] = stripped_ver
with open(pkg_path, "w", encoding="utf-8") as f:
    json.dump(pkg, f, indent=2)
    f.write("\n")
