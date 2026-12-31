"""Checks one AAR; run through scripts/verify-aar.sh. Arguments: <aar> <roar.h> <hexagon: 1|0>."""

import hashlib
import io
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

from elf import ElfError, parse_elf64_details, parse_elf_ident

aar_path = sys.argv[1]
header_path = sys.argv[2]
hexagon_enabled = sys.argv[3] == "1"
errors: list[str] = []


FORBIDDEN_ENTRY_PATTERNS = [
    re.compile(r"(^|/)[^/]*qnn[^/]*$", re.IGNORECASE),
    re.compile(r"onnxruntime", re.IGNORECASE),
    re.compile(r"roar_npu", re.IGNORECASE),
    re.compile(r"qaihub|aihub\.qualcomm|qualcomm[-_ ]?ai[-_ ]?hub", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*snpe[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*litert[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*qaic[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*hmx[^/]*$", re.IGNORECASE),
    re.compile(r"hexagon[-_]?sdk", re.IGNORECASE),
    re.compile(r"qualcomm", re.IGNORECASE),
    re.compile(r"(^|/)libhtp[^/]*\.so$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*notice[^/]*(qualcomm|qnn|snpe|qti|onnxruntime)", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*(qualcomm|qnn|snpe|qti|onnxruntime)[^/]*notice", re.IGNORECASE),
]

LEAKED_JNI_PATTERNS = [
    re.compile(r"^jni/[^/]+/libvulkan\.so$", re.IGNORECASE),
    re.compile(r"^jni/[^/]+/libOpenCL\.so$", re.IGNORECASE),
    re.compile(r"^jni/[^/]+/lib(?:cdsp|adsp|mdsp|sdsp)rpc[^/]*\.so$", re.IGNORECASE),
    re.compile(r"^jni/[^/]+/libggml-htp[^/]*\.so$", re.IGNORECASE),
    re.compile(r"^jni/[^/]+/libc\+\+_shared\.so$", re.IGNORECASE),
]

LEAKED_STUB_ANYWHERE_PATTERNS = [
    re.compile(r"(^|/)libvulkan\.so$", re.IGNORECASE),
    re.compile(r"(^|/)libOpenCL\.so$", re.IGNORECASE),
    re.compile(r"(^|/)lib(?:cdsp|adsp|mdsp|sdsp)rpc[^/]*\.so$", re.IGNORECASE),
]

RETIRED_OPENCL_PATTERN = re.compile(r"(^|/)libroar_opencl\.so$", re.IGNORECASE)
RETIRED_LEGACY_PATTERN = re.compile(
    r"(^|/)(?:libroar_vulkan\.so|libroar_hexagon\.so|libggml-htp[^/]*\.so)$",
    re.IGNORECASE,
)

# dlopen is allowed ONLY for hardcoded sonames verified by scripts/policy/hygiene.mjs (allowlistedDlopen).
FORBIDDEN_IMPORTS = {"fork", "execlp", "execve", "prctl", "system"}

BASE_DT_NEEDED = {"libandroid.so", "liblog.so", "libm.so", "libdl.so", "libc.so"}
DT_NEEDED_RULES = {
    "jni/arm64-v8a/libroar.so": (BASE_DT_NEEDED, set()),
    "jni/x86_64/libroar.so": (BASE_DT_NEEDED, set()),
}

DSP_SKELS = (
    "libroar_dsp_skel_v73.so",
    "libroar_dsp_skel_v75.so",
    "libroar_dsp_skel_v79.so",
)

# /tmp/ counts only at a path start: /data/local/tmp/ is a real device path. The others count anywhere (e.g. -I/home/x).
BUILD_PATH_RE = re.compile(
    rb"(/(?:srv|home|Users|github/workspace)/[^\x00-\x1f\"'\s<>]{0,120}|(?<![A-Za-z0-9._/-])/tmp/[^\x00-\x1f\"'\s<>]{0,120})"
)

JNI_SYM_RE = re.compile(r"^(?:Java_[A-Za-z0-9_]+|JNI_OnLoad|JNI_OnUnload)$")


def parse_header_roar_functions(path: str) -> set[str]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//.*", "", text)
    text = re.sub(r"^[ \t]*#(?:[^\n\\]|\\.)*(?:\n|$)", "\n", text, flags=re.MULTILINE)
    text = re.sub(r'\bextern\s+"C"\s*\{', "", text)
    funcs: set[str] = set()
    for stmt in text.split(";"):
        if re.search(r"\btypedef\b", stmt):
            continue
        cleaned = re.sub(r"\{[^{}]*\}", "", stmt)
        m = re.search(r"\b(roar_[A-Za-z0-9_]+)\s*\)?\s*\(", cleaned)
        if m:
            funcs.add(m.group(1))
    return funcs


def find_build_path_leaks(data: bytes) -> list[str]:
    hits = []
    seen = set()
    for m in BUILD_PATH_RE.finditer(data):
        s = m.group(1).decode("utf-8", errors="replace")
        if s not in seen:
            seen.add(s)
            hits.append(s)
            if len(hits) >= 5:
                break
    return hits


print(f"=== Verifying AAR: {aar_path} ===")

try:
    zf = zipfile.ZipFile(aar_path, "r")
except (zipfile.BadZipFile, OSError) as exc:
    print(f"ERROR: Invalid ZIP/AAR archive {aar_path}: {exc}", file=sys.stderr)
    sys.exit(1)

with zf:
    names = zf.namelist()
    name_set = set(names)

    # Read classes.jar entry names upfront so Check 1 and Check 10 both inspect it cleanly.
    classes_jar_names: list[str] | None = None
    classes_jar_zf: zipfile.ZipFile | None = None
    if "classes.jar" in name_set:
        try:
            classes_jar_bytes = zf.read("classes.jar")
            classes_jar_zf = zipfile.ZipFile(io.BytesIO(classes_jar_bytes), "r")
            classes_jar_names = classes_jar_zf.namelist()
        except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
            errors.append(f"classes.jar is not a valid ZIP/JAR archive: {exc}")

    # 1. Zero forbidden proprietary/legacy entries in AAR and classes.jar.
    forbidden_hits = []
    for n in names:
        for pat in FORBIDDEN_ENTRY_PATTERNS:
            if pat.search(n):
                forbidden_hits.append(f"Forbidden proprietary/legacy entry in AAR: {n} (matched {pat.pattern})")
                break
    if classes_jar_names is not None:
        for n in classes_jar_names:
            for pat in FORBIDDEN_ENTRY_PATTERNS:
                if pat.search(n):
                    forbidden_hits.append(
                        f"Forbidden proprietary/legacy entry in classes.jar: {n} (matched {pat.pattern})"
                    )
                    break
    if forbidden_hits:
        errors.extend(forbidden_hits)
    else:
        print("  OK [1/11]: Zero forbidden proprietary/legacy entries in AAR and classes.jar")

    # 2. Zero leaked driver stubs, retired OpenCL/legacy libs, or DSP/STL binaries under jni/ (or stubs anywhere).
    leaked_hits = []
    for n in names:
        if n.endswith("/"):
            continue
        if RETIRED_OPENCL_PATTERN.search(n):
            leaked_hits.append(f"Retired OpenCL library libroar_opencl.so must not be packaged in AAR: {n}")
            continue
        matched_jni = False
        for pat in LEAKED_JNI_PATTERNS:
            if pat.search(n):
                leaked_hits.append(f"Leaked driver stub or DSP/STL library under jni/: {n}")
                matched_jni = True
                break
        if matched_jni:
            continue
        if RETIRED_LEGACY_PATTERN.search(n):
            leaked_hits.append(f"Retired legacy native library must not be packaged in AAR: {n}")
            continue
        for pat in LEAKED_STUB_ANYWHERE_PATTERNS:
            if pat.search(n):
                leaked_hits.append(f"Leaked driver stub library in AAR: {n}")
                break
    if leaked_hits:
        errors.extend(leaked_hits)
    else:
        print(
            "  OK [2/11]: Zero leaked driver stubs, retired legacy libraries "
            "(libroar_vulkan/hexagon/opencl, libggml-htp*), or STL libraries"
        )

    # 3. jni/ contains only supported ABIs (arm64-v8a, x86_64), unified libroar.so, and zero ELF32 binaries.
    jni_entries = [n for n in names if n.startswith("jni/") and not n.endswith("/")]
    supported_abis = {"arm64-v8a", "x86_64"}
    allowed_by_abi = {
        "arm64-v8a": {"libroar.so"},
        "x86_64": {"libroar.so"},
    }
    jni_struct_ok = True
    if not jni_entries:
        errors.append("No native libraries found under jni/")
        jni_struct_ok = False
    for n in jni_entries:
        parts = n.split("/")
        if len(parts) != 3 or parts[1] not in supported_abis:
            errors.append(f"Unsupported ABI or path under jni/: {n}")
            jni_struct_ok = False
            continue
        abi, fname = parts[1], parts[2]
        # Skip duplicate error for entries already flagged by checks 1/2.
        already_flagged = (
            any(p.search(n) for p in FORBIDDEN_ENTRY_PATTERNS + LEAKED_JNI_PATTERNS)
            or bool(RETIRED_OPENCL_PATTERN.search(n))
            or bool(RETIRED_LEGACY_PATTERN.search(n))
        )
        if not already_flagged and fname not in allowed_by_abi[abi]:
            errors.append(f"Unexpected native library under jni/{abi}/: {n}")
            jni_struct_ok = False
        raw = zf.read(n)
        try:
            ei_class, _ei_data, _endian, _e_type, e_machine = parse_elf_ident(raw)
            if ei_class == 1:
                errors.append(f"Forbidden ELF32 binary under jni/: {n} (e_machine={e_machine})")
                jni_struct_ok = False
        except ElfError as exc:
            errors.append(f"Invalid ELF binary under jni/: {n}: {exc}")
            jni_struct_ok = False
    if jni_struct_ok:
        print(f"  OK [3/11]: jni/ contains only supported ABIs and ELF64 binaries ({len(jni_entries)} files)")

    # 4 & 5. Required unified arm64-v8a and x86_64 libraries and ELF machine types.
    required_libs = [
        ("jni/arm64-v8a/libroar.so", 183, "AArch64"),
        ("jni/x86_64/libroar.so", 62, "x86-64"),
    ]

    parsed_libs: dict[str, dict] = {}
    req_ok = True
    for lib_path, exp_machine, arch_name in required_libs:
        if lib_path not in name_set:
            errors.append(f"Missing required native library: {lib_path}")
            req_ok = False
            continue
        raw = zf.read(lib_path)
        try:
            info = parse_elf64_details(raw)
            if info["ei_data"] != 1 or info["e_machine"] != exp_machine:
                errors.append(
                    f"{lib_path}: expected ELF64 little-endian {arch_name} (e_machine={exp_machine}), "
                    f"got ei_data={info['ei_data']}, e_machine={info['e_machine']}"
                )
                req_ok = False
            else:
                parsed_libs[lib_path] = info
        except ElfError as exc:
            errors.append(f"{lib_path}: failed to parse ELF64 binary: {exc}")
            req_ok = False
    if req_ok:
        print(f"  OK [4-5/11]: All {len(required_libs)} required arm64-v8a & x86_64 ELF64 libraries present")

    # 6. PT_LOAD alignment >= 16384, exact per-library DT_NEEDED, forbidden imports, and zero path leaks.
    lib_hygiene_ok = True
    for lib_path, info in parsed_libs.items():
        if not info["pt_loads"]:
            errors.append(f"{lib_path}: ELF64 has no PT_LOAD segments")
            lib_hygiene_ok = False
        for seg_idx, _off, _va, _fsz, _msz, p_align in info["pt_loads"]:
            if p_align < 16384:
                errors.append(
                    f"{lib_path}: PT_LOAD segment {seg_idx} has alignment {p_align}, expected >= 16384"
                )
                lib_hygiene_ok = False
        allowed_deps, required_deps = DT_NEEDED_RULES.get(lib_path, (BASE_DT_NEEDED, set()))
        for dep in info["dt_needed"]:
            flagged = False
            if "/" in dep:
                errors.append(f"{lib_path}: DT_NEEDED contains host path: {dep}")
                lib_hygiene_ok = False
                flagged = True
            if dep == "libc++_shared.so":
                errors.append(f"{lib_path}: DT_NEEDED depends on libc++_shared.so (expected static libc++)")
                lib_hygiene_ok = False
                flagged = True
            if any(p.search(dep) for p in FORBIDDEN_ENTRY_PATTERNS):
                errors.append(f"{lib_path}: DT_NEEDED references forbidden library: {dep}")
                lib_hygiene_ok = False
                flagged = True
            if not flagged and dep not in allowed_deps:
                errors.append(
                    f"{lib_path}: disallowed DT_NEEDED entry: {dep} (allowed: {sorted(allowed_deps)})"
                )
                lib_hygiene_ok = False
        present_deps = set(info["dt_needed"])
        for req_dep in sorted(required_deps - present_deps):
            errors.append(f"{lib_path}: missing required DT_NEEDED entry: {req_dep}")
            lib_hygiene_ok = False
        bad_imports = sorted(info["imported"] & FORBIDDEN_IMPORTS)
        if bad_imports:
            errors.append(f"{lib_path}: imports forbidden symbol(s): {bad_imports}")
            lib_hygiene_ok = False
        leaks = find_build_path_leaks(zf.read(lib_path))
        if leaks:
            errors.append(f"{lib_path}: contains build-machine path leak(s): {leaks}")
            lib_hygiene_ok = False
    if lib_hygiene_ok and parsed_libs:
        print("  OK [6/11]: Both unified libroar.so libraries are 16 KB aligned with BASE_DT_NEEDED, clean imports, and zero path leaks")

    # 7. Multi-gen Hexagon DSP assets (or absence with --no-hexagon).
    if hexagon_enabled:
        all_dsp_ok = True
        for skel_name in DSP_SKELS:
            dsp_entry = f"assets/dsp/{skel_name}"
            sha_entry = f"assets/dsp/{skel_name}.sha256"
            dsp_ok = True
            if dsp_entry not in name_set:
                errors.append(f"Missing required Hexagon DSP asset: {dsp_entry}")
                dsp_ok = False
            if sha_entry not in name_set:
                errors.append(f"Missing required Hexagon DSP checksum: {sha_entry}")
                dsp_ok = False
            if dsp_ok:
                dsp_bytes = zf.read(dsp_entry)
                sha_text = zf.read(sha_entry).decode("utf-8", errors="replace").strip()
                if not re.fullmatch(r"[0-9a-f]{64}", sha_text):
                    errors.append(
                        f"Invalid SHA-256 checksum format in {sha_entry}: expected bare 64 lowercase hex chars, got {sha_text!r}"
                    )
                    dsp_ok = False
                else:
                    got_hash = hashlib.sha256(dsp_bytes).hexdigest()
                    if got_hash != sha_text:
                        errors.append(
                            f"Hexagon DSP SHA-256 mismatch for {dsp_entry}: got {got_hash}, expected {sha_text}"
                        )
                        dsp_ok = False
                try:
                    ei_class, ei_data, _endian, _e_type, e_machine = parse_elf_ident(dsp_bytes)
                    if ei_class != 1 or ei_data != 1 or e_machine != 164:
                        errors.append(
                            f"{dsp_entry}: expected ELF32 little-endian Hexagon (class=1, data=1, e_machine=164), "
                            f"got class={ei_class}, data={ei_data}, e_machine={e_machine}"
                        )
                        dsp_ok = False
                except ElfError as exc:
                    errors.append(f"{dsp_entry}: not a valid ELF binary: {exc}")
                    dsp_ok = False
                dsp_leaks = find_build_path_leaks(dsp_bytes)
                if dsp_leaks:
                    errors.append(f"{dsp_entry}: contains build-machine path leak(s): {dsp_leaks}")
                    dsp_ok = False
            if not dsp_ok:
                all_dsp_ok = False
        if all_dsp_ok:
            print(
                "  OK [7/11]: All 3 Hexagon DSP skeletons (v73, v75, v79) are ELF32 Hexagon "
                "(e_machine=164) with verified SHA-256 and zero path leaks"
            )
    else:
        hex_files = [
            n for n in names
            if re.match(r"^jni/[^/]+/libroar_hexagon\.so$", n) or (n.startswith("assets/dsp/") and not n.endswith("/"))
        ]
        if hex_files:
            for hf in hex_files:
                errors.append(f"AAR checked with --no-hexagon must not contain Hexagon file: {hf}")
        else:
            print("  OK [7/11]: --no-hexagon mode verified (no libroar_hexagon.so or assets/dsp/ entries)")

    # 8. AndroidManifest.xml declares libcdsprpc.so with android:required="false" and omits libOpenCL.so.
    if "AndroidManifest.xml" not in name_set:
        errors.append("Missing AndroidManifest.xml in AAR")
    else:
        try:
            root = ET.fromstring(zf.read("AndroidManifest.xml").decode("utf-8"))
            ns = "{http://schemas.android.com/apk/res/android}"
            found_libs: dict[str, list[str]] = {}
            for elem in root.iter("uses-native-library"):
                lib_name = elem.attrib.get(f"{ns}name")
                if lib_name:
                    req_val = elem.attrib.get(f"{ns}required", "")
                    found_libs.setdefault(lib_name, []).append(req_val)
            manifest_ok = True
            vals = found_libs.get("libcdsprpc.so")
            if not vals:
                errors.append(
                    'AndroidManifest.xml missing <uses-native-library android:name="libcdsprpc.so" android:required="false" />'
                )
                manifest_ok = False
            elif not any(v.lower() == "false" for v in vals):
                errors.append(
                    f"AndroidManifest.xml uses-native-library libcdsprpc.so has android:required='{vals[0]}' (must be 'false')"
                )
                manifest_ok = False
            for declared_lib in sorted(found_libs):
                if declared_lib.lower() == "libopencl.so":
                    errors.append(
                        f'AndroidManifest.xml must not declare retired <uses-native-library android:name="{declared_lib}" />'
                    )
                    manifest_ok = False
            if manifest_ok:
                print('  OK [8/11]: AndroidManifest.xml declares libcdsprpc.so with required="false" and omits libOpenCL.so')
        except Exception as exc:
            errors.append(f"Failed to parse AndroidManifest.xml: {exc}")

    # 9. proguard.txt present and keeps Core, NativeLogBridge, NativeHardwareBridge, TranscribeListener (and no stale legacy classes).
    if "proguard.txt" not in name_set:
        errors.append("Missing proguard.txt (consumer rules) in AAR")
    else:
        pg_text = zf.read("proguard.txt").decode("utf-8", errors="replace")
        pg_lines = [line.strip() for line in pg_text.splitlines() if line.strip() and not line.strip().startswith("#")]
        pg_ok = True
        for cls in ("Core", "NativeLogBridge", "NativeHardwareBridge", "TranscribeListener"):
            pat = re.compile(rf"-keep\S*\b.*\bdev\.azaeldrm\.roar\.{cls}\b")
            if not any(pat.search(line) for line in pg_lines):
                errors.append(f"proguard.txt does not keep dev.azaeldrm.roar.{cls}")
                pg_ok = False
        for stale_cls in ("SpeechOpencl", "SpeechCpu", "SpeechVulkan", "SpeechHexagon"):
            stale_pat = re.compile(rf"\b(?:dev\.azaeldrm\.roar\.)?{stale_cls}\b")
            if any(stale_pat.search(line) for line in pg_lines):
                errors.append(f"proguard.txt must not keep retired dev.azaeldrm.roar.{stale_cls}")
                pg_ok = False
        if pg_ok:
            print(
                "  OK [9/11]: proguard.txt keeps Core, NativeLogBridge, NativeHardwareBridge, "
                "and TranscribeListener (no stale SpeechOpencl/SpeechCpu/SpeechVulkan/SpeechHexagon)"
            )

    # 10. classes.jar present and contains non-empty META-INF/roar/{LICENSE,NOTICE,LICENSES.md}.
    if "classes.jar" not in name_set:
        errors.append("Missing classes.jar in AAR")
    elif classes_jar_zf is not None:
        jar_name_set = set(classes_jar_names or [])
        attr_ok = True
        for attr in ("META-INF/roar/LICENSE", "META-INF/roar/NOTICE", "META-INF/roar/LICENSES.md"):
            if attr not in jar_name_set:
                errors.append(f"Missing attribution file in classes.jar: {attr}")
                attr_ok = False
            else:
                content = classes_jar_zf.read(attr)
                if not content.strip():
                    errors.append(f"Empty attribution file in classes.jar: {attr}")
                    attr_ok = False
        if attr_ok:
            print(f"  OK [10/11]: classes.jar present ({zf.getinfo('classes.jar').file_size} bytes) with META-INF/roar/ attributions")
        classes_jar_zf.close()

    # 11. Dynamic symbol exports match header on unified libroar.so (arm64-v8a and x86_64).
    try:
        expected_funcs = parse_header_roar_functions(header_path)
    except OSError as exc:
        expected_funcs = set()
        errors.append(f"Failed to read header {header_path}: {exc}")

    if not expected_funcs:
        errors.append(f"No roar_* function prototypes parsed from header {header_path}")
    else:
        exports_ok = True
        c_api_libs = [
            "jni/arm64-v8a/libroar.so",
            "jni/x86_64/libroar.so",
        ]
        for lib_path in c_api_libs:
            info = parsed_libs.get(lib_path)
            if info is None:
                continue
            if not info["has_dynsym"]:
                errors.append(f"{lib_path}: missing dynamic symbol table")
                exports_ok = False
                continue
            exported = info["exported"]
            missing = sorted(expected_funcs - exported)
            jni_syms = sorted(s for s in exported if JNI_SYM_RE.match(s))
            unexpected = sorted(
                s for s in exported if s not in expected_funcs and not JNI_SYM_RE.match(s)
            )
            if missing:
                errors.append(f"{lib_path}: missing exported roar_* C ABI symbols: {missing[:10]}" + (f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""))
                exports_ok = False
            if not jni_syms:
                errors.append(f"{lib_path}: missing exported JNI symbols (Java_*/JNI_OnLoad)")
                exports_ok = False
            if unexpected:
                errors.append(f"{lib_path}: exports unexpected dynamic symbols: {unexpected[:10]}" + (f" (+{len(unexpected) - 10} more)" if len(unexpected) > 10 else ""))
                exports_ok = False

        if exports_ok and parsed_libs:
            print(f"  OK [11/11]: Dynamic symbol exports verified ({len(expected_funcs)} roar_* C ABI symbols + JNI symbols)")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)

print(f"=== AAR verification PASSED: {aar_path} ===")
