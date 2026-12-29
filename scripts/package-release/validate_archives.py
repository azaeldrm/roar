"""Re-reads and validates both packed archives. Arguments: <native tgz> <npm tgz> <native stage dir> <version>."""

import hashlib
import json
import os
import re
import struct
import sys
import tarfile

native_tgz, npm_tgz, native_stage, stripped_ver = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
errors: list[str] = []

FORBIDDEN_PATTERNS = [
    re.compile(r"(^|/)[^/]*qnn[^/]*$", re.IGNORECASE),
    re.compile(r"onnxruntime", re.IGNORECASE),
    re.compile(r"roar_npu", re.IGNORECASE),
    re.compile(r"qaihub|aihub\.qualcomm|qualcomm[-_ ]?ai[-_ ]?hub", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*snpe[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*litert[^/]*$", re.IGNORECASE),
    re.compile(r"hexagon[-_]?sdk", re.IGNORECASE),
    re.compile(r"(^|/)libvulkan\.so$", re.IGNORECASE),
    re.compile(r"(^|/)libOpenCL\.so$", re.IGNORECASE),
    re.compile(r"(^|/)libroar_opencl\.so$", re.IGNORECASE),
    re.compile(r"(^|/)libroar_vulkan\.so$", re.IGNORECASE),
    re.compile(r"(^|/)libroar_hexagon\.so$", re.IGNORECASE),
    re.compile(r"(^|/)libggml-htp[^/]*\.so$", re.IGNORECASE),
    re.compile(r"(^|/)lib(?:cdsp|adsp|mdsp|sdsp)rpc[^/]*\.so$", re.IGNORECASE),
    re.compile(r"(^|/)libc\+\+_shared\.so$", re.IGNORECASE),
]

DSP_SKELS = (
    "libroar_dsp_skel_v73.so",
    "libroar_dsp_skel_v75.so",
    "libroar_dsp_skel_v79.so",
)

BUILD_PATH_RE = re.compile(
    rb"(/(?:srv|home|Users|github/workspace)/[^\x00-\x1f\"'\s<>]{0,120}|(?<![A-Za-z0-9._/-])/tmp/[^\x00-\x1f\"'\s<>]{0,120})"
)


def check_elf64_align(label: str, data: bytes, exp_machine: int):
    if len(data) < 64 or data[:4] != b"\x7fELF":
        errors.append(f"{label}: not a valid ELF64 binary")
        return
    ei_class, ei_data = data[4], data[5]
    if ei_class != 2 or ei_data != 1:
        errors.append(f"{label}: expected ELF64 little-endian, got class={ei_class}, data={ei_data}")
        return
    e_machine = struct.unpack_from("<H", data, 18)[0]
    if e_machine != exp_machine:
        errors.append(f"{label}: expected e_machine={exp_machine}, got {e_machine}")
        return
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    if e_phentsize < 56 or e_phnum == 0 or e_phoff + e_phnum * e_phentsize > len(data):
        errors.append(f"{label}: invalid or truncated program headers")
        return
    loads = 0
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        if struct.unpack_from("<I", data, off)[0] == 1:
            loads += 1
            p_align = struct.unpack_from("<Q", data, off + 48)[0]
            if p_align < 16384:
                errors.append(f"{label}: PT_LOAD {i} alignment {p_align} < 16384")
    if loads == 0:
        errors.append(f"{label}: has no PT_LOAD segments")


def check_elf32_hex(label: str, data: bytes):
    if len(data) < 52 or data[:4] != b"\x7fELF":
        errors.append(f"{label}: not a valid ELF32 binary")
        return
    ei_class, ei_data = data[4], data[5]
    e_machine = struct.unpack_from("<H", data, 18)[0]
    if ei_class != 1 or ei_data != 1 or e_machine != 164:
        errors.append(f"{label}: expected ELF32 little-endian Hexagon (164), got class={ei_class}, data={ei_data}, machine={e_machine}")


def check_no_build_paths(label: str, data: bytes):
    m = BUILD_PATH_RE.search(data)
    if m:
        errors.append(f"{label}: contains build-machine path leak: {m.group(1).decode('utf-8', errors='replace')}")


# Validate native tarball.
expected_native_files = {
    "lib/arm64-v8a/libroar.so",
    "lib/x86_64/libroar.so",
    *(f"dsp/{s}" for s in DSP_SKELS),
    *(f"dsp/{s}.sha256" for s in DSP_SKELS),
    "include/roar.h",
    "LICENSE",
    "NOTICE",
    "LICENSES.md",
    "README-native.txt",
}

native_files: dict[str, bytes] = {}
with tarfile.open(native_tgz, "r:gz") as tf:
    for m in tf.getmembers():
        if m.name.startswith("./") or m.name.startswith("/"):
            errors.append(f"native tarball entry has disallowed prefix: {m.name}")
        for pat in FORBIDDEN_PATTERNS:
            if pat.search(m.name):
                errors.append(f"native tarball contains forbidden entry: {m.name}")
                break
        if m.isfile():
            fobj = tf.extractfile(m)
            native_files[m.name] = fobj.read() if fobj is not None else b""
        elif not m.isdir():
            errors.append(f"native tarball has non-regular entry: {m.name}")

missing_native = sorted(expected_native_files - set(native_files))
extra_native = sorted(set(native_files) - expected_native_files)
if missing_native:
    errors.append(f"native tarball missing files: {missing_native}")
if extra_native:
    errors.append(f"native tarball has unexpected files: {extra_native}")

if not missing_native:
    for lib, mach in (
        ("lib/arm64-v8a/libroar.so", 183),
        ("lib/x86_64/libroar.so", 62),
    ):
        check_elf64_align(f"native:{lib}", native_files[lib], mach)
        check_no_build_paths(f"native:{lib}", native_files[lib])
    for skel in DSP_SKELS:
        dsp_rel = f"dsp/{skel}"
        sha_rel = f"dsp/{skel}.sha256"
        dsp_bytes = native_files[dsp_rel]
        check_elf32_hex(f"native:{dsp_rel}", dsp_bytes)
        check_no_build_paths(f"native:{dsp_rel}", dsp_bytes)
        sha_parts = native_files[sha_rel].decode("utf-8", errors="replace").strip().split()
        want_sha = sha_parts[0].lower() if sha_parts else ""
        got_sha = hashlib.sha256(dsp_bytes).hexdigest()
        if not re.fullmatch(r"[0-9a-f]{64}", want_sha) or got_sha != want_sha:
            errors.append(f"native tarball DSP SHA-256 mismatch for {dsp_rel}: got {got_sha}, expected {want_sha!r}")
    check_no_build_paths("native:README-native.txt", native_files["README-native.txt"])
    print(f"  OK: native tarball validated ({len(native_files)} files, 16 KB aligned, DSP hashes verified)")

# Validate npm tarball.
npm_members: dict[str, tarfile.TarInfo] = {}
npm_files: dict[str, bytes] = {}
unwanted_npm = [
    (re.compile(r"^package/(?:node_modules|\.local)/"), "node_modules or .local"),
    (re.compile(r"^package/(?:.*\/)?(?:build|\.cxx|\.gradle|\.kotlin)/"), "build output"),
    (re.compile(r"^package/core/tests/"), "C++ tests"),
    (re.compile(r"^package/(?:android|android-core)/src/test/"), "Kotlin tests"),
    (re.compile(r"^package/(?:jvm|bench)/"), "jvm/bench harness"),
    (re.compile(r"\.test\.(?:ts|js|mjs)$"), "JS/TS test file"),
]

with tarfile.open(npm_tgz, "r:gz") as tf:
    for m in tf.getmembers():
        npm_members[m.name] = m
        for pat in FORBIDDEN_PATTERNS:
            if pat.search(m.name):
                errors.append(f"npm tarball contains forbidden entry: {m.name}")
                break
        for pat, why in unwanted_npm:
            if pat.search(m.name):
                errors.append(f"npm tarball contains unwanted {why}: {m.name}")
                break
        if m.isfile():
            fobj = tf.extractfile(m)
            npm_files[m.name] = fobj.read() if fobj is not None else b""

required_npm = [
    "package/package.json",
    "package/dist/index.js",
    "package/dist/index.d.ts",
    "package/app.plugin.js",
    "package/plugin/with-roar.js",
    "package/expo-module.config.json",
    "package/android/build.gradle",
    "package/android-core/build.gradle",
    "package/scripts/build-hexagon-toolchain.sh",
    "package/scripts/release-apk-check.sh",
    "package/LICENSE",
    "package/NOTICE",
    "package/LICENSES.md",
    "package/README.md",
]
for req in required_npm:
    if req not in npm_files:
        errors.append(f"npm tarball missing required file: {req}")

if "package/package.json" in npm_files:
    pkg = json.loads(npm_files["package/package.json"].decode("utf-8"))
    if pkg.get("version") != stripped_ver:
        errors.append(f"npm tarball package.json version is {pkg.get('version')!r}, expected {stripped_ver!r}")

# Check prebuilt files in npm tarball match the AAR's extracted files byte-for-byte.
prebuilt_rels = [
    "lib/arm64-v8a/libroar.so",
    "lib/x86_64/libroar.so",
    *(f"dsp/{s}" for s in DSP_SKELS),
    *(f"dsp/{s}.sha256" for s in DSP_SKELS),
]
for rel in prebuilt_rels:
    entry = f"package/android-core/prebuilt/{rel}"
    if entry not in npm_files:
        errors.append(f"npm tarball missing prebuilt file: {entry}")
    else:
        with open(os.path.join(native_stage, rel), "rb") as f:
            expected_bytes = f.read()
        if npm_files[entry] != expected_bytes:
            errors.append(f"npm tarball {entry} does not match AAR-extracted bytes")

# Verify executable bits preserved on gradlew and packaged scripts/*.sh.
exec_targets = ["package/android-core/gradlew"] + [
    n for n in npm_members if n.startswith("package/scripts/") and n.endswith(".sh")
]
for target in exec_targets:
    m = npm_members.get(target)
    if m is not None and (m.mode & 0o111) == 0:
        errors.append(f"npm tarball lost executable bit on {target} (mode={oct(m.mode)})")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)

print(f"  OK: npm tarball validated ({len(npm_files)} files, version={stripped_ver}, prebuilt libs verified, exec bits intact)")
