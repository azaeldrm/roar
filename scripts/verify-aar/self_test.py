"""Tampers with copies of a good AAR and checks that each is rejected for the expected reason.

Run through scripts/verify-aar.sh --self-test. Arguments: <aar> <roar.h> <hexagon: 1|0> <temp dir> <verify-aar.sh>.
"""

import hashlib
import io
import os
import re
import struct
import subprocess
import sys
import zipfile

src_aar = sys.argv[1]
header_path = sys.argv[2]
hexagon_enabled = sys.argv[3] == "1"
tmp_dir = sys.argv[4]
self_script = sys.argv[5]


def write_aar(name: str, entries: dict[str, bytes]) -> str:
    dst = os.path.join(tmp_dir, f"{name}.aar")
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for k, v in entries.items():
            zout.writestr(k, v)
    return dst


def modify_jar(jar_bytes: bytes, transform) -> bytes:
    with zipfile.ZipFile(io.BytesIO(jar_bytes), "r") as zin:
        items = {info.filename: zin.read(info.filename) for info in zin.infolist()}
    transform(items)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zout:
        for k, v in items.items():
            zout.writestr(k, v)
    return buf.getvalue()


def make_elf32_arm() -> bytes:
    b = bytearray(64)
    b[0:4] = b"\x7fELF"
    b[4] = 1  # ELFCLASS32
    b[5] = 1  # ELFDATA2LSB
    b[6] = 1
    struct.pack_into("<HH", b, 16, 3, 40)  # ET_DYN, EM_ARM
    return bytes(b)


def patch_first_pt_load_align(elf: bytes, new_align: int) -> bytes:
    b = bytearray(elf)
    endian = "<" if b[5] == 1 else ">"
    e_phoff = struct.unpack_from(endian + "Q", b, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from(endian + "HH", b, 54)
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        if struct.unpack_from(endian + "I", b, off)[0] == 1:
            struct.pack_into(endian + "Q", b, off + 48, new_align)
            return bytes(b)
    raise RuntimeError("No PT_LOAD segment found to tamper")


def patch_dynstr_bytes(elf: bytes, old: bytes, new: bytes) -> bytes:
    assert len(old) == len(new)
    endian = "<" if elf[5] == 1 else ">"
    e_shoff = struct.unpack_from(endian + "Q", elf, 40)[0]
    e_shentsize, e_shnum = struct.unpack_from(endian + "HH", elf, 58)
    if e_shoff != 0 and e_shnum != 0 and e_shentsize >= 64 and e_shoff + e_shnum * e_shentsize <= len(elf):
        str_indices = set()
        for i in range(e_shnum):
            off = e_shoff + i * e_shentsize
            sh_type = struct.unpack_from(endian + "I", elf, off + 4)[0]
            if sh_type in (6, 11):  # SHT_DYNAMIC, SHT_DYNSYM
                str_indices.add(struct.unpack_from(endian + "I", elf, off + 40)[0])
        for sidx in str_indices:
            if 0 <= sidx < e_shnum:
                soff = e_shoff + sidx * e_shentsize
                sh_offset, sh_size = struct.unpack_from(endian + "QQ", elf, soff + 24)
                pos = elf.find(old, sh_offset, sh_offset + sh_size)
                if pos != -1:
                    return elf[:pos] + new + elf[pos + len(old):]
    idx = elf.find(old)
    if idx == -1:
        raise RuntimeError(f"Could not find {old!r} in ELF to tamper")
    return elf[:idx] + new + elf[idx + len(old):]


with zipfile.ZipFile(src_aar, "r") as zin:
    base_entries = {info.filename: zin.read(info.filename) for info in zin.infolist()}

cases: list[tuple[str, object, str]] = []

def add_case(name: str, transform, expected_regex: str):
    cases.append((name, transform, expected_regex))

# 1. Forbidden proprietary/legacy entry in AAR
add_case(
    "forbidden_vendor_qnn",
    lambda e: e.__setitem__("jni/arm64-v8a/libQnnHtp.so", e["jni/arm64-v8a/libroar.so"]),
    r"Forbidden proprietary/legacy entry in AAR: jni/arm64-v8a/libQnnHtp\.so",
)

# 2. Forbidden entry in classes.jar
add_case(
    "forbidden_in_classes_jar",
    lambda e: e.__setitem__(
        "classes.jar",
        modify_jar(e["classes.jar"], lambda j: j.__setitem__("com/qualcomm/qti/Fake.class", b"fake")),
    ),
    r"Forbidden proprietary/legacy entry in classes\.jar: com/qualcomm/qti/Fake\.class",
)

# 3. Leaked libOpenCL.so stub under jni/
add_case(
    "leaked_opencl_stub",
    lambda e: e.__setitem__("jni/arm64-v8a/libOpenCL.so", e["jni/arm64-v8a/libroar.so"]),
    r"Leaked driver stub or DSP/STL library under jni/: jni/arm64-v8a/libOpenCL\.so",
)

# 4. Leaked libcdsprpc.so stub under jni/
add_case(
    "leaked_cdsprpc_stub",
    lambda e: e.__setitem__("jni/arm64-v8a/libcdsprpc.so", e["jni/arm64-v8a/libroar.so"]),
    r"Leaked driver stub or DSP/STL library under jni/: jni/arm64-v8a/libcdsprpc\.so",
)

# 4b. Leaked libvulkan.so stub under jni/
add_case(
    "leaked_vulkan_stub",
    lambda e: e.__setitem__("jni/arm64-v8a/libvulkan.so", e["jni/arm64-v8a/libroar.so"]),
    r"Leaked driver stub or DSP/STL library under jni/: jni/arm64-v8a/libvulkan\.so",
)

# 5. Leaked DSP library under jni/
add_case(
    "leaked_dsp_in_jni",
    lambda e: e.__setitem__("jni/arm64-v8a/libggml-htp-v75.so", make_elf32_arm()),
    r"Leaked driver stub or DSP/STL library under jni/: jni/arm64-v8a/libggml-htp-v75\.so",
)

# 5b. Retired legacy libroar_vulkan.so and libroar_hexagon.so
add_case(
    "retired_vulkan_lib",
    lambda e: e.__setitem__("jni/arm64-v8a/libroar_vulkan.so", e["jni/arm64-v8a/libroar.so"]),
    r"Retired legacy native library must not be packaged in AAR: jni/arm64-v8a/libroar_vulkan\.so",
)

add_case(
    "retired_hexagon_lib",
    lambda e: e.__setitem__("jni/arm64-v8a/libroar_hexagon.so", e["jni/arm64-v8a/libroar.so"]),
    r"Retired legacy native library must not be packaged in AAR: jni/arm64-v8a/libroar_hexagon\.so",
)

# 6. Leaked libc++_shared.so under jni/
add_case(
    "leaked_libcxx_shared",
    lambda e: e.__setitem__("jni/arm64-v8a/libc++_shared.so", e["jni/arm64-v8a/libroar.so"]),
    r"Leaked driver stub or DSP/STL library under jni/: jni/arm64-v8a/libc\+\+_shared\.so",
)

# 7. Unsupported ABI under jni/
add_case(
    "unsupported_abi",
    lambda e: e.__setitem__("jni/armeabi-v7a/libroar.so", e["jni/arm64-v8a/libroar.so"]),
    r"Unsupported ABI or path under jni/: jni/armeabi-v7a/libroar\.so",
)

# 8. ELF32 binary under jni/
add_case(
    "elf32_in_jni",
    lambda e: e.__setitem__("jni/arm64-v8a/libroar.so", make_elf32_arm()),
    r"Forbidden ELF32 binary under jni/: jni/arm64-v8a/libroar\.so",
)

# 9. Missing required x86_64 library
add_case(
    "missing_x86_64_lib",
    lambda e: e.pop("jni/x86_64/libroar.so", None),
    r"Missing required native library: jni/x86_64/libroar\.so",
)

# 9b. Missing required arm64-v8a library
add_case(
    "missing_arm64_lib",
    lambda e: e.pop("jni/arm64-v8a/libroar.so", None),
    r"Missing required native library: jni/arm64-v8a/libroar\.so",
)

# 9c. Unexpected extra native library in x86_64
add_case(
    "unexpected_lib_in_x86_64",
    lambda e: e.__setitem__("jni/x86_64/libextra.so", e["jni/x86_64/libroar.so"]),
    r"Unexpected native library under jni/x86_64/: jni/x86_64/libextra\.so",
)

# 10. Truncated/garbage ELF (must report cleanly, never traceback)
add_case(
    "truncated_elf",
    lambda e: e.__setitem__("jni/x86_64/libroar.so", b"\x7fELF\x02\x01\x01\x00truncated"),
    r"Invalid ELF binary under jni/: jni/x86_64/libroar\.so",
)

# 11. 4 KB PT_LOAD alignment
add_case(
    "bad_pt_load_align",
    lambda e: e.__setitem__("jni/arm64-v8a/libroar.so", patch_first_pt_load_align(e["jni/arm64-v8a/libroar.so"], 4096)),
    r"jni/arm64-v8a/libroar\.so: PT_LOAD segment \d+ has alignment 4096, expected >= 16384",
)

# 12. Build-machine path leak in native library
add_case(
    "build_path_leak_lib",
    lambda e: e.__setitem__("jni/arm64-v8a/libroar.so", e["jni/arm64-v8a/libroar.so"] + b"\x00/home/dev/roar/core.cpp\x00"),
    r"jni/arm64-v8a/libroar\.so: contains build-machine path leak\(s\):.*(/home/dev/roar/core\.cpp)",
)

# 13. Host-path DT_NEEDED (if liblog.so/libc.so/libm.so/libdl.so/libandroid.so present in libroar.so)
roar_bytes = base_entries["jni/arm64-v8a/libroar.so"]
dt_target = next((dep for dep in (b"liblog.so\x00", b"libc.so\x00", b"libm.so\x00", b"libdl.so\x00", b"libandroid.so\x00") if dep in roar_bytes), None)
if dt_target is not None:
    replacement = b"/" + dt_target[1:]
    add_case(
        "host_path_dt_needed",
        lambda e, old=dt_target, new=replacement: e.__setitem__("jni/arm64-v8a/libroar.so", patch_dynstr_bytes(e["jni/arm64-v8a/libroar.so"], old, new)),
        r"jni/arm64-v8a/libroar\.so: DT_NEEDED contains host path:",
    )

# 14. Leaked retired libroar_opencl.so under jni/
add_case(
    "leaked_roar_opencl",
    lambda e: e.__setitem__("jni/arm64-v8a/libroar_opencl.so", e["jni/arm64-v8a/libroar.so"]),
    r"Retired OpenCL library libroar_opencl\.so must not be packaged in AAR: jni/arm64-v8a/libroar_opencl\.so",
)

# 15. Missing roar_* export in libroar.so (pick first prototype declared in header)
with open(header_path, "r", encoding="utf-8") as hf:
    htext = re.sub(r"/\*.*?\*/", "", hf.read(), flags=re.DOTALL)
    htext = re.sub(r"//.*", "", htext)
    htext = re.sub(r"^[ \t]*#(?:[^\n\\]|\\.)*(?:\n|$)", "\n", htext, flags=re.MULTILINE)
first_roar_fn = None
for stmt in htext.split(";"):
    if re.search(r"\btypedef\b", stmt):
        continue
    m = re.search(r"\b(roar_[A-Za-z0-9_]+)\s*\)?\s*\(", re.sub(r"\{[^{}]*\}", "", stmt))
    if m and (m.group(1).encode("utf-8") + b"\x00") in roar_bytes:
        first_roar_fn = m.group(1)
        break
if first_roar_fn is None:
    raise RuntimeError("Could not find a header roar_* symbol in libroar.so to tamper")
mutated_fn = first_roar_fn[:-1] + ("X" if first_roar_fn[-1] != "X" else "Y")
add_case(
    "missing_roar_export",
    lambda e, old=(first_roar_fn + "\x00").encode("utf-8"), new=(mutated_fn + "\x00").encode("utf-8"): e.__setitem__(
        "jni/arm64-v8a/libroar.so", patch_dynstr_bytes(e["jni/arm64-v8a/libroar.so"], old, new)
    ),
    rf"jni/arm64-v8a/libroar\.so: missing exported roar_\* C ABI symbols:.*{re.escape(first_roar_fn)}",
)

# 15b. Extra unexpected dynamic export in libroar.so
if b"Java_" in roar_bytes:
    extra_old, extra_new = b"Java_", b"Evil_"
else:
    extra_old, extra_new = b"JNI_OnLoad\x00", b"EvilOnLoad\x00"
add_case(
    "extra_export_roar",
    lambda e, old=extra_old, new=extra_new: e.__setitem__(
        "jni/arm64-v8a/libroar.so", patch_dynstr_bytes(e["jni/arm64-v8a/libroar.so"], old, new)
    ),
    r"jni/arm64-v8a/libroar\.so: exports unexpected dynamic symbols:",
)

# 15c. Missing roar_* export in x86_64 libroar.so
add_case(
    "missing_roar_export_x86_64",
    lambda e, old=(first_roar_fn + "\x00").encode("utf-8"), new=(mutated_fn + "\x00").encode("utf-8"): e.__setitem__(
        "jni/x86_64/libroar.so", patch_dynstr_bytes(e["jni/x86_64/libroar.so"], old, new)
    ),
    rf"jni/x86_64/libroar\.so: missing exported roar_\* C ABI symbols:.*{re.escape(first_roar_fn)}",
)

# 15d. Disallowed DT_NEEDED in unified libroar.so (e.g. liblog.so -> libfoo.so)
if b"\x00liblog.so\x00" in roar_bytes:
    add_case(
        "disallowed_dt_needed_roar",
        lambda e: e.__setitem__(
            "jni/arm64-v8a/libroar.so",
            patch_dynstr_bytes(e["jni/arm64-v8a/libroar.so"], b"\x00liblog.so\x00", b"\x00libfoo.so\x00"),
        ),
        r"jni/arm64-v8a/libroar\.so: disallowed DT_NEEDED entry: libfoo\.so",
    )

# 16. AndroidManifest.xml missing libcdsprpc.so
add_case(
    "manifest_missing_cdsprpc",
    lambda e: e.__setitem__(
        "AndroidManifest.xml",
        (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<manifest xmlns:android="http://schemas.android.com/apk/res/android">\n'
            '  <application />\n'
            '</manifest>\n'
        ).encode("utf-8"),
    ),
    r'AndroidManifest\.xml missing <uses-native-library android:name="libcdsprpc\.so"',
)

# 16b. AndroidManifest.xml declaring retired libOpenCL.so
add_case(
    "manifest_declares_opencl",
    lambda e: e.__setitem__(
        "AndroidManifest.xml",
        (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<manifest xmlns:android="http://schemas.android.com/apk/res/android">\n'
            '  <application>\n'
            '    <uses-native-library android:name="libOpenCL.so" android:required="false" />\n'
            '    <uses-native-library android:name="libcdsprpc.so" android:required="false" />\n'
            '  </application>\n'
            '</manifest>\n'
        ).encode("utf-8"),
    ),
    r'AndroidManifest\.xml must not declare retired <uses-native-library android:name="libOpenCL\.so"',
)

# 17. AndroidManifest.xml required="true"
add_case(
    "manifest_required_true",
    lambda e: e.__setitem__(
        "AndroidManifest.xml",
        e["AndroidManifest.xml"].decode("utf-8").replace('required="false"', 'required="true"').encode("utf-8"),
    ),
    r"AndroidManifest\.xml uses-native-library .* has android:required='true'",
)

# 18. proguard.txt missing
add_case(
    "proguard_missing",
    lambda e: e.pop("proguard.txt", None),
    r"Missing proguard\.txt",
)

# 19. proguard.txt missing NativeHardwareBridge keep rule
add_case(
    "proguard_missing_hardware_bridge",
    lambda e: e.__setitem__(
        "proguard.txt",
        "\n".join(l for l in e["proguard.txt"].decode("utf-8").splitlines() if "NativeHardwareBridge" not in l).encode("utf-8"),
    ),
    r"proguard\.txt does not keep dev\.azaeldrm\.roar\.NativeHardwareBridge",
)

# 19b. proguard.txt missing TranscribeListener keep rule
add_case(
    "proguard_missing_transcribe_listener",
    lambda e: e.__setitem__(
        "proguard.txt",
        "\n".join(l for l in e["proguard.txt"].decode("utf-8").splitlines() if "TranscribeListener" not in l).encode("utf-8"),
    ),
    r"proguard\.txt does not keep dev\.azaeldrm\.roar\.TranscribeListener",
)

# 19c. proguard.txt retaining stale legacy keep rules
for stale_cls in ("SpeechOpencl", "SpeechCpu", "SpeechVulkan", "SpeechHexagon"):
    add_case(
        f"proguard_stale_{stale_cls.lower()}",
        lambda e, cls=stale_cls: e.__setitem__(
            "proguard.txt",
            (
                e["proguard.txt"].decode("utf-8").rstrip("\n")
                + f"\n-keepclasseswithmembernames class dev.azaeldrm.roar.{cls} {{ native <methods>; }}\n"
            ).encode("utf-8"),
        ),
        rf"proguard\.txt must not keep retired dev\.azaeldrm\.roar\.{stale_cls}",
    )

# 20. Missing attribution file in classes.jar
add_case(
    "missing_attribution_notice",
    lambda e: e.__setitem__(
        "classes.jar",
        modify_jar(e["classes.jar"], lambda j: j.pop("META-INF/roar/NOTICE", None)),
    ),
    r"Missing attribution file in classes\.jar: META-INF/roar/NOTICE",
)

if hexagon_enabled:
    for arch in ("v73", "v75", "v79"):
        dsp_entry = f"assets/dsp/libroar_dsp_skel_{arch}.so"
        sha_entry = f"{dsp_entry}.sha256"

        # Missing DSP skeleton
        add_case(
            f"dsp_missing_{arch}",
            lambda e, k=dsp_entry: e.pop(k, None),
            rf"Missing required Hexagon DSP asset: {re.escape(dsp_entry)}",
        )

        # DSP hash mismatch
        add_case(
            f"dsp_hash_mismatch_{arch}",
            lambda e, k=sha_entry: e.__setitem__(k, ("0" * 64 + "\n").encode("utf-8")),
            rf"Hexagon DSP SHA-256 mismatch for {re.escape(dsp_entry)}",
        )

    # DSP .sha256 containing sha256sum filename suffix instead of bare 64-char hex
    def t_dsp_sha_with_filename(e):
        dsp = e["assets/dsp/libroar_dsp_skel_v75.so"]
        e["assets/dsp/libroar_dsp_skel_v75.so.sha256"] = (
            f"{hashlib.sha256(dsp).hexdigest()}  libroar_dsp_skel_v75.so\n"
        ).encode("utf-8")

    add_case(
        "dsp_sha_with_filename",
        t_dsp_sha_with_filename,
        r"Invalid SHA-256 checksum format in assets/dsp/libroar_dsp_skel_v75\.so\.sha256: expected bare 64 lowercase hex chars",
    )

    # DSP wrong ELF architecture (with matching hash so arch check is tested)
    def t_dsp_wrong_arch(e):
        bad = e["jni/arm64-v8a/libroar.so"]
        e["assets/dsp/libroar_dsp_skel_v75.so"] = bad
        e["assets/dsp/libroar_dsp_skel_v75.so.sha256"] = (hashlib.sha256(bad).hexdigest() + "\n").encode("utf-8")

    add_case(
        "dsp_wrong_arch",
        t_dsp_wrong_arch,
        r"assets/dsp/libroar_dsp_skel_v75\.so: expected ELF32 little-endian Hexagon",
    )

    # DSP build-machine path leak (with matching hash)
    def t_dsp_path_leak(e):
        bad = e["assets/dsp/libroar_dsp_skel_v79.so"] + b"\x00/srv/code/roar/dsp.c\x00"
        e["assets/dsp/libroar_dsp_skel_v79.so"] = bad
        e["assets/dsp/libroar_dsp_skel_v79.so.sha256"] = (hashlib.sha256(bad).hexdigest() + "\n").encode("utf-8")

    add_case(
        "dsp_build_path_leak",
        t_dsp_path_leak,
        r"assets/dsp/libroar_dsp_skel_v79\.so: contains build-machine path leak\(s\):.*(/srv/code/roar/dsp\.c)",
    )
else:
    add_case(
        "dsp_present_in_no_hexagon",
        lambda e: e.__setitem__("assets/dsp/libroar_dsp_skel_v73.so", make_elf32_arm()),
        r"AAR checked with --no-hexagon must not contain Hexagon file: assets/dsp/libroar_dsp_skel_v73\.so",
    )

base_cmd = ["bash", self_script, "--header", header_path]
if not hexagon_enabled:
    base_cmd.append("--no-hexagon")

failures = []
for case_name, transform, expected_re in cases:
    entries = dict(base_entries)
    transform(entries)
    tampered_path = write_aar(case_name, entries)
    res = subprocess.run(base_cmd + [tampered_path], capture_output=True, text=True)
    if res.returncode == 0:
        failures.append(f"{case_name}: was NOT rejected (exit 0)")
    elif "Traceback" in res.stderr:
        failures.append(f"{case_name}: produced Python traceback:\n{res.stderr}")
    elif not re.search(expected_re, res.stderr):
        failures.append(
            f"{case_name}: rejected, but stderr did not match /{expected_re}/:\n{res.stderr.strip()}"
        )
    else:
        print(f"  PASS (rejected with expected reason): {case_name}")

if failures:
    for f in failures:
        print(f"SELF-TEST FAILED: {f}", file=sys.stderr)
    sys.exit(1)

print(f"=== verify-aar.sh --self-test PASSED ({len(cases)}/{len(cases)} tampered cases rejected as expected) ===")
