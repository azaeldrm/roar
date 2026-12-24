#!/usr/bin/env bash
# Verifies that a Roar Android AAR meets all packaging, ABI, ELF, alignment,
# export, manifest, ProGuard, attribution, and zero-SDK invariants.
#
# Usage: scripts/verify-aar.sh [--no-hexagon] [--header <path>] [--self-test] <path-to-aar>
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HEADER_PATH="${ROOT_DIR}/core/include/roar.h"
HEXAGON=1
SELF_TEST=0
AAR_PATH=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [--no-hexagon] [--header <path>] [--self-test] <path-to-aar>

Verifies a Roar Android AAR against all release invariants:
  1. Zero forbidden proprietary/legacy entries in AAR and classes.jar
     (QNN, ONNX Runtime, roar_npu, Qualcomm AI Hub, SNPE, LiteRT, vendor notices)
  2. Zero leaked driver stubs, retired OpenCL library, or DSP/STL libraries under jni/
     (libvulkan.so, libOpenCL.so, libcdsprpc.so, libroar_opencl.so, libggml-htp*.so, libc++_shared.so)
  3. jni/ contains only supported ABIs (arm64-v8a, x86_64) and zero ELF32 binaries
  4. Required arm64-v8a ELF64 AArch64 libraries: libroar.so, libroar_vulkan.so,
     and (unless --no-hexagon) libroar_hexagon.so
  5. Required x86_64 ELF64 x86-64 library: libroar.so
  6. Every 64-bit libroar*.so has PT_LOAD alignment >= 16384, exact per-library
     DT_NEEDED rules, zero forbidden imports (fork/execlp/execve/prctl/dlopen/system),
     no libc++_shared.so dependency, and no build-machine path leaks
  7. Hexagon DSP asset assets/dsp/libggml-htp-v75.so + .sha256 valid ELF32 Hexagon
     with matching hash and zero build-machine path leaks (or all Hexagon files absent
     with --no-hexagon)
  8. AndroidManifest.xml declares libcdsprpc.so with required="false" and does not
     declare retired libOpenCL.so
  9. proguard.txt keeps Core, SpeechCpu, SpeechVulkan, and SpeechHexagon (and does not
     keep retired SpeechOpencl)
 10. classes.jar present and contains non-empty META-INF/roar/{LICENSE,NOTICE,LICENSES.md}
 11. libroar.so, libroar_vulkan.so, and libroar_hexagon.so export exactly the roar_*
     functions from roar.h plus JNI symbols

Options:
  --no-hexagon        Verify a CPU + Vulkan only AAR (Hexagon files must be absent)
  --header <path>     Path to roar.h (default: <repo>/core/include/roar.h)
  --self-test         Verify <path-to-aar>, then tamper copies for each rule and assert
                      each copy is rejected for the expected reason
  -h, --help          Show this help message
EOF
}

require_opt_arg() {
  local opt="$1"
  local remaining="$2"
  if [[ "${remaining}" -lt 2 ]]; then
    echo "ERROR: Option ${opt} requires a value." >&2
    usage >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-hexagon)
      HEXAGON=0
      shift
      ;;
    --header)
      require_opt_arg "$1" "$#"
      HEADER_PATH="$2"
      shift 2
      ;;
    --self-test)
      SELF_TEST=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -n "${AAR_PATH}" ]]; then
        echo "ERROR: Unexpected extra argument: $1" >&2
        usage >&2
        exit 1
      fi
      AAR_PATH="$1"
      shift
      ;;
  esac
done

if [[ -z "${AAR_PATH}" ]]; then
  echo "ERROR: Missing <path-to-aar>" >&2
  usage >&2
  exit 1
fi
if [[ ! -f "${AAR_PATH}" ]]; then
  echo "ERROR: AAR not found: ${AAR_PATH}" >&2
  exit 1
fi
if [[ ! -f "${HEADER_PATH}" ]]; then
  echo "ERROR: Header not found: ${HEADER_PATH}" >&2
  exit 1
fi

run_verify() {
  local target_aar="$1"
  python3 - "${target_aar}" "${HEADER_PATH}" "${HEXAGON}" <<'PY'
import hashlib
import io
import re
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile

aar_path = sys.argv[1]
header_path = sys.argv[2]
hexagon_enabled = sys.argv[3] == "1"
errors: list[str] = []


class ElfError(Exception):
    pass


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

FORBIDDEN_IMPORTS = {"fork", "execlp", "execve", "prctl", "dlopen", "system"}

BASE_DT_NEEDED = {"libandroid.so", "liblog.so", "libm.so", "libdl.so", "libc.so"}
DT_NEEDED_RULES = {
    "jni/arm64-v8a/libroar.so": (BASE_DT_NEEDED, set()),
    "jni/x86_64/libroar.so": (BASE_DT_NEEDED, set()),
    "jni/arm64-v8a/libroar_vulkan.so": (BASE_DT_NEEDED | {"libvulkan.so"}, {"libvulkan.so"}),
    "jni/arm64-v8a/libroar_hexagon.so": (
        BASE_DT_NEEDED | {"libvulkan.so", "libcdsprpc.so"},
        {"libvulkan.so", "libcdsprpc.so"},
    ),
}

# /tmp/ counts only at a path start: /data/local/tmp/ is a real device path. The others count anywhere (e.g. -I/home/x).
BUILD_PATH_RE = re.compile(
    rb"(/(?:srv|home|Users|github/workspace)/[^\x00-\x1f\"'\s<>]{0,120}|(?<![A-Za-z0-9._/-])/tmp/[^\x00-\x1f\"'\s<>]{0,120})"
)

JNI_SYM_RE = re.compile(r"^(?:Java_[A-Za-z0-9_]+|JNI_OnLoad|JNI_OnUnload)$")


def read_cstr(buf: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(buf):
        raise ElfError(f"string table offset {offset} out of range (table size {len(buf)})")
    end = buf.find(b"\x00", offset)
    raw = buf[offset:] if end == -1 else buf[offset:end]
    return raw.decode("utf-8", errors="replace")


def parse_elf_ident(data: bytes):
    if len(data) < 20 or data[:4] != b"\x7fELF":
        raise ElfError("not a valid ELF file (missing ELF magic or truncated header)")
    ei_class = data[4]
    ei_data = data[5]
    if ei_class not in (1, 2):
        raise ElfError(f"invalid ELF class ({ei_class})")
    if ei_data == 1:
        endian = "<"
    elif ei_data == 2:
        endian = ">"
    else:
        raise ElfError(f"invalid ELF endianness ({ei_data})")
    if ei_class == 1 and len(data) < 52:
        raise ElfError("truncated ELF32 header")
    if ei_class == 2 and len(data) < 64:
        raise ElfError("truncated ELF64 header")
    e_type, e_machine = struct.unpack_from(endian + "HH", data, 16)
    return ei_class, ei_data, endian, e_type, e_machine


def parse_elf64_details(data: bytes):
    ei_class, ei_data, endian, e_type, e_machine = parse_elf_ident(data)
    if ei_class != 2:
        raise ElfError(f"expected ELF64, got class={ei_class}")

    e_phoff = struct.unpack_from(endian + "Q", data, 32)[0]
    e_shoff = struct.unpack_from(endian + "Q", data, 40)[0]
    e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack_from(endian + "HHHH", data, 54)

    if e_phnum == 0 or e_phentsize < 56:
        raise ElfError(f"invalid ELF64 program header table (phnum={e_phnum}, phentsize={e_phentsize})")
    if e_phoff + e_phnum * e_phentsize > len(data):
        raise ElfError("truncated ELF64 program header table")

    pt_loads = []
    pt_dynamic = None
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, _p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from(
            endian + "IIQQQQQQ", data, off
        )
        if p_type == 1:  # PT_LOAD
            pt_loads.append((i, p_offset, p_vaddr, p_filesz, p_memsz, p_align))
        elif p_type == 2 and pt_dynamic is None:  # PT_DYNAMIC
            pt_dynamic = (p_offset, p_filesz)

    def vaddr_to_offset(vaddr: int):
        for _i, p_offset, p_vaddr, p_filesz, _p_memsz, _p_align in pt_loads:
            if p_vaddr <= vaddr < p_vaddr + p_filesz:
                return p_offset + (vaddr - p_vaddr)
        return None

    sections = []
    if e_shoff != 0 and e_shnum != 0:
        if e_shentsize < 64:
            raise ElfError(f"invalid ELF64 section header entry size ({e_shentsize})")
        if e_shoff + e_shnum * e_shentsize > len(data):
            raise ElfError("truncated ELF64 section header table")
        for idx in range(e_shnum):
            off = e_shoff + idx * e_shentsize
            sh_type = struct.unpack_from(endian + "I", data, off + 4)[0]
            sh_offset, sh_size, sh_link = struct.unpack_from(endian + "QQI", data, off + 24)
            sh_entsize = struct.unpack_from(endian + "Q", data, off + 56)[0]
            sections.append((sh_type, sh_offset, sh_size, sh_link, sh_entsize))

    def read_section_bytes(idx: int) -> bytes:
        if idx < 0 or idx >= len(sections):
            raise ElfError(f"section index {idx} out of range")
        _sh_type, sh_offset, sh_size, _sh_link, _sh_entsize = sections[idx]
        if sh_offset + sh_size > len(data):
            raise ElfError(f"section {idx} extends past end of file")
        return data[sh_offset:sh_offset + sh_size]

    # Extract DT_NEEDED (prefer SHT_DYNAMIC, fall back to PT_DYNAMIC).
    dt_needed: list[str] = []
    has_dynamic = False
    dyn_sec = next((s for s in sections if s[0] == 6), None)  # SHT_DYNAMIC
    if dyn_sec is not None:
        has_dynamic = True
        _t, dyn_off, dyn_sz, str_idx, entsize = dyn_sec
        step = entsize if entsize else 16
        if step < 16 or dyn_off + dyn_sz > len(data):
            raise ElfError("corrupt SHT_DYNAMIC section")
        dynstr = read_section_bytes(str_idx)
        for pos in range(dyn_off, dyn_off + dyn_sz - 15, step):
            d_tag, d_val = struct.unpack_from(endian + "qQ", data, pos)
            if d_tag == 0:
                break
            if d_tag == 1:  # DT_NEEDED
                dt_needed.append(read_cstr(dynstr, d_val))
    elif pt_dynamic is not None:
        has_dynamic = True
        dyn_off, dyn_sz = pt_dynamic
        if dyn_off + dyn_sz > len(data):
            raise ElfError("truncated PT_DYNAMIC segment")
        needed_offs = []
        dt_strtab = None
        dt_strsz = None
        for pos in range(dyn_off, dyn_off + dyn_sz - 15, 16):
            d_tag, d_val = struct.unpack_from(endian + "qQ", data, pos)
            if d_tag == 0:
                break
            if d_tag == 1:
                needed_offs.append(d_val)
            elif d_tag == 5:
                dt_strtab = d_val
            elif d_tag == 10:
                dt_strsz = d_val
        if needed_offs:
            if dt_strtab is None or dt_strsz is None:
                raise ElfError("PT_DYNAMIC has DT_NEEDED without DT_STRTAB/DT_STRSZ")
            str_off = vaddr_to_offset(dt_strtab)
            if str_off is None or str_off + dt_strsz > len(data):
                raise ElfError("DT_STRTAB out of file bounds")
            dynstr = data[str_off:str_off + dt_strsz]
            for off_val in needed_offs:
                dt_needed.append(read_cstr(dynstr, off_val))

    # Extract exported and imported dynamic symbols (prefer SHT_DYNSYM, fall back to PT_DYNAMIC).
    exported: set[str] = set()
    imported: set[str] = set()
    has_dynsym = False
    dynsym_sec = next((s for s in sections if s[0] == 11), None)  # SHT_DYNSYM
    if dynsym_sec is not None:
        has_dynsym = True
        _t, sym_off, sym_sz, str_idx, entsize = dynsym_sec
        step = entsize if entsize else 24
        if step < 24 or sym_off + sym_sz > len(data):
            raise ElfError("corrupt SHT_DYNSYM section")
        dynstr = read_section_bytes(str_idx)
        for pos in range(sym_off, sym_off + sym_sz - 23, step):
            st_name, st_info, st_other, st_shndx, _st_val, _st_sz = struct.unpack_from(
                endian + "IBBHQQ", data, pos
            )
            bind = st_info >> 4
            vis = st_other & 0x3
            if st_shndx == 0 and st_name != 0:
                name = read_cstr(dynstr, st_name)
                if name:
                    imported.add(name)
            elif st_shndx != 0 and bind in (1, 2) and vis in (0, 3) and st_name != 0:
                name = read_cstr(dynstr, st_name)
                if name:
                    exported.add(name)
    elif pt_dynamic is not None:
        dyn_off, dyn_sz = pt_dynamic
        if dyn_off + dyn_sz > len(data):
            raise ElfError("truncated PT_DYNAMIC segment")
        dt_strtab = None
        dt_strsz = None
        dt_symtab = None
        dt_syment = 24
        dt_hash = None
        dt_gnu_hash = None
        for pos in range(dyn_off, dyn_off + dyn_sz - 15, 16):
            d_tag, d_val = struct.unpack_from(endian + "qQ", data, pos)
            if d_tag == 0:
                break
            if d_tag == 4:
                dt_hash = d_val
            elif d_tag == 5:
                dt_strtab = d_val
            elif d_tag == 6:
                dt_symtab = d_val
            elif d_tag == 10:
                dt_strsz = d_val
            elif d_tag == 11:
                dt_syment = d_val
            elif d_tag == 0x6FFFFEF5:
                dt_gnu_hash = d_val
        if dt_symtab is not None and dt_strtab is not None and dt_strsz is not None:
            sym_off = vaddr_to_offset(dt_symtab)
            str_off = vaddr_to_offset(dt_strtab)
            if sym_off is None or str_off is None or str_off + dt_strsz > len(data):
                raise ElfError("DT_SYMTAB/DT_STRTAB out of file bounds")
            if dt_syment < 24:
                raise ElfError(f"invalid DT_SYMENT ({dt_syment})")
            nsyms = None
            if dt_hash is not None:
                h_off = vaddr_to_offset(dt_hash)
                if h_off is None or h_off + 8 > len(data):
                    raise ElfError("DT_HASH out of file bounds")
                _nbucket, nchain = struct.unpack_from(endian + "II", data, h_off)
                nsyms = nchain
            elif dt_gnu_hash is not None:
                g_off = vaddr_to_offset(dt_gnu_hash)
                if g_off is None or g_off + 16 > len(data):
                    raise ElfError("DT_GNU_HASH header out of file bounds")
                nbuckets, symoffset, bloom_size, _bloom_shift = struct.unpack_from(endian + "IIII", data, g_off)
                buckets_off = g_off + 16 + bloom_size * 8
                chains_off = buckets_off + nbuckets * 4
                if chains_off > len(data):
                    raise ElfError("DT_GNU_HASH buckets out of file bounds")
                max_sym = 0
                for b in range(nbuckets):
                    val = struct.unpack_from(endian + "I", data, buckets_off + b * 4)[0]
                    if val > max_sym:
                        max_sym = val
                if max_sym < symoffset:
                    nsyms = symoffset
                else:
                    idx = max_sym
                    while True:
                        c_off = chains_off + (idx - symoffset) * 4
                        if c_off + 4 > len(data):
                            raise ElfError("DT_GNU_HASH chain out of file bounds")
                        entry = struct.unpack_from(endian + "I", data, c_off)[0]
                        if entry & 1:
                            break
                        idx += 1
                    nsyms = idx + 1
            if nsyms is None:
                raise ElfError("cannot determine dynamic symbol count from PT_DYNAMIC (missing DT_HASH/DT_GNU_HASH)")
            if sym_off + nsyms * dt_syment > len(data):
                raise ElfError("DT_SYMTAB extends past end of file")
            has_dynsym = True
            dynstr = data[str_off:str_off + dt_strsz]
            for i in range(nsyms):
                pos = sym_off + i * dt_syment
                st_name, st_info, st_other, st_shndx, _st_val, _st_sz = struct.unpack_from(
                    endian + "IBBHQQ", data, pos
                )
                bind = st_info >> 4
                vis = st_other & 0x3
                if st_shndx == 0 and st_name != 0:
                    name = read_cstr(dynstr, st_name)
                    if name:
                        imported.add(name)
                elif st_shndx != 0 and bind in (1, 2) and vis in (0, 3) and st_name != 0:
                    name = read_cstr(dynstr, st_name)
                    if name:
                        exported.add(name)

    return {
        "ei_class": ei_class,
        "ei_data": ei_data,
        "e_type": e_type,
        "e_machine": e_machine,
        "pt_loads": pt_loads,
        "dt_needed": dt_needed,
        "exported": exported,
        "imported": imported,
        "has_dynamic": has_dynamic,
        "has_dynsym": has_dynsym,
    }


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

    # 2. Zero leaked driver stubs, retired OpenCL library, or DSP/STL binaries under jni/ (or stubs anywhere).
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
        if not matched_jni:
            for pat in LEAKED_STUB_ANYWHERE_PATTERNS:
                if pat.search(n):
                    leaked_hits.append(f"Leaked driver stub library in AAR: {n}")
                    break
    if leaked_hits:
        errors.extend(leaked_hits)
    else:
        print("  OK [2/11]: Zero leaked driver stubs, retired libroar_opencl.so, or DSP/STL libraries under jni/")

    # 3. jni/ contains only supported ABIs (arm64-v8a, x86_64) and zero ELF32 binaries.
    jni_entries = [n for n in names if n.startswith("jni/") and not n.endswith("/")]
    supported_abis = {"arm64-v8a", "x86_64"}
    allowed_by_abi = {
        "arm64-v8a": {"libroar.so", "libroar_vulkan.so"}
        | ({"libroar_hexagon.so"} if hexagon_enabled else set()),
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
        # Skip duplicate error for entries already flagged by checks 1/2 or --no-hexagon check 7.
        already_flagged = (
            any(p.search(n) for p in FORBIDDEN_ENTRY_PATTERNS + LEAKED_JNI_PATTERNS)
            or bool(RETIRED_OPENCL_PATTERN.search(n))
            or (not hexagon_enabled and fname == "libroar_hexagon.so")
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

    # 4 & 5. Required arm64-v8a and x86_64 libraries and ELF machine types.
    required_libs = [
        ("jni/arm64-v8a/libroar.so", 183, "AArch64"),
        ("jni/arm64-v8a/libroar_vulkan.so", 183, "AArch64"),
        ("jni/x86_64/libroar.so", 62, "x86-64"),
    ]
    if hexagon_enabled:
        required_libs.insert(2, ("jni/arm64-v8a/libroar_hexagon.so", 183, "AArch64"))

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
        print("  OK [6/11]: All 64-bit libroar*.so libraries are 16 KB aligned with exact DT_NEEDED, clean imports, and zero path leaks")

    # 7. Hexagon DSP asset (or absence with --no-hexagon).
    if hexagon_enabled:
        dsp_entry = "assets/dsp/libggml-htp-v75.so"
        sha_entry = "assets/dsp/libggml-htp-v75.so.sha256"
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
            want_hash = sha_text.split()[0].lower() if sha_text else ""
            if not re.fullmatch(r"[0-9a-f]{64}", want_hash):
                errors.append(f"Invalid SHA-256 checksum format in {sha_entry}: {sha_text!r}")
                dsp_ok = False
            else:
                got_hash = hashlib.sha256(dsp_bytes).hexdigest()
                if got_hash != want_hash:
                    errors.append(
                        f"Hexagon DSP SHA-256 mismatch for {dsp_entry}: got {got_hash}, expected {want_hash}"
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
        if dsp_ok:
            print(f"  OK [7/11]: {dsp_entry} is ELF32 Hexagon (e_machine=164) with verified SHA-256 and zero path leaks")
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

    # 9. proguard.txt present and keeps Core, SpeechCpu, SpeechVulkan, SpeechHexagon (and no SpeechOpencl).
    if "proguard.txt" not in name_set:
        errors.append("Missing proguard.txt (consumer rules) in AAR")
    else:
        pg_text = zf.read("proguard.txt").decode("utf-8", errors="replace")
        pg_lines = [line.strip() for line in pg_text.splitlines() if line.strip() and not line.strip().startswith("#")]
        pg_ok = True
        for cls in ("Core", "SpeechCpu", "SpeechVulkan", "SpeechHexagon"):
            pat = re.compile(rf"-keep\S*\b.*\bdev\.azaeldrm\.roar\.{cls}\b")
            if not any(pat.search(line) for line in pg_lines):
                errors.append(f"proguard.txt does not keep dev.azaeldrm.roar.{cls}")
                pg_ok = False
        stale_opencl_pat = re.compile(r"\b(?:dev\.azaeldrm\.roar\.)?SpeechOpencl\b")
        if any(stale_opencl_pat.search(line) for line in pg_lines):
            errors.append("proguard.txt must not keep retired dev.azaeldrm.roar.SpeechOpencl")
            pg_ok = False
        if pg_ok:
            print("  OK [9/11]: proguard.txt keeps Core, SpeechCpu, SpeechVulkan, and SpeechHexagon (no SpeechOpencl)")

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

    # 11. Dynamic symbol exports match header (libroar.so, libroar_vulkan.so, libroar_hexagon.so).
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
            "jni/arm64-v8a/libroar_vulkan.so",
        ]
        if hexagon_enabled:
            c_api_libs.append("jni/arm64-v8a/libroar_hexagon.so")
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
PY
}

# Always verify the input AAR first.
run_verify "${AAR_PATH}"

if [[ "${SELF_TEST}" -eq 1 ]]; then
  echo ""
  echo "=== Running verify-aar.sh --self-test against tampered copies ==="
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "${TMP_DIR}"' EXIT

  python3 - "${AAR_PATH}" "${HEADER_PATH}" "${HEXAGON}" "${TMP_DIR}" "$0" <<'PY'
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
    lambda e: e.__setitem__("jni/arm64-v8a/libvulkan.so", e["jni/arm64-v8a/libroar_vulkan.so"]),
    r"Leaked driver stub or DSP/STL library under jni/: jni/arm64-v8a/libvulkan\.so",
)

# 5. Leaked DSP library under jni/
add_case(
    "leaked_dsp_in_jni",
    lambda e: e.__setitem__("jni/arm64-v8a/libggml-htp-v75.so", make_elf32_arm()),
    r"Leaked driver stub or DSP/STL library under jni/: jni/arm64-v8a/libggml-htp-v75\.so",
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
    lambda e: e.__setitem__("jni/arm64-v8a/libroar_vulkan.so", make_elf32_arm()),
    r"Forbidden ELF32 binary under jni/: jni/arm64-v8a/libroar_vulkan\.so",
)

# 9. Missing required x86_64 library
add_case(
    "missing_x86_64_lib",
    lambda e: e.pop("jni/x86_64/libroar.so", None),
    r"Missing required native library: jni/x86_64/libroar\.so",
)

# 9b. Missing required arm64-v8a Vulkan library
add_case(
    "missing_vulkan_lib",
    lambda e: e.pop("jni/arm64-v8a/libroar_vulkan.so", None),
    r"Missing required native library: jni/arm64-v8a/libroar_vulkan\.so",
)

# 9c. Vulkan library unexpectedly packaged in x86_64
add_case(
    "vulkan_in_x86_64",
    lambda e: e.__setitem__("jni/x86_64/libroar_vulkan.so", e["jni/arm64-v8a/libroar_vulkan.so"]),
    r"Unexpected native library under jni/x86_64/: jni/x86_64/libroar_vulkan\.so",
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

# 15b. Missing roar_* export in libroar_vulkan.so
add_case(
    "missing_roar_export_vulkan",
    lambda e, old=(first_roar_fn + "\x00").encode("utf-8"), new=(mutated_fn + "\x00").encode("utf-8"): e.__setitem__(
        "jni/arm64-v8a/libroar_vulkan.so", patch_dynstr_bytes(e["jni/arm64-v8a/libroar_vulkan.so"], old, new)
    ),
    rf"jni/arm64-v8a/libroar_vulkan\.so: missing exported roar_\* C ABI symbols:.*{re.escape(first_roar_fn)}",
)

# 15c. Extra unexpected dynamic export in libroar_vulkan.so
vulkan_bytes = base_entries["jni/arm64-v8a/libroar_vulkan.so"]
if b"Java_" in vulkan_bytes:
    vk_old, vk_new = b"Java_", b"Evil_"
else:
    vk_old, vk_new = b"JNI_OnLoad\x00", b"EvilOnLoad\x00"
add_case(
    "extra_export_vulkan",
    lambda e, old=vk_old, new=vk_new: e.__setitem__(
        "jni/arm64-v8a/libroar_vulkan.so", patch_dynstr_bytes(e["jni/arm64-v8a/libroar_vulkan.so"], old, new)
    ),
    r"jni/arm64-v8a/libroar_vulkan\.so: exports unexpected dynamic symbols:",
)

# 15d. Wrong DT_NEEDED: libroar_vulkan.so missing libvulkan.so
add_case(
    "vulkan_missing_libvulkan_dt_needed",
    lambda e: e.__setitem__(
        "jni/arm64-v8a/libroar_vulkan.so",
        patch_dynstr_bytes(e["jni/arm64-v8a/libroar_vulkan.so"], b"\x00libvulkan.so\x00", b"\x00liblog.so\x00\x00\x00\x00"),
    ),
    r"jni/arm64-v8a/libroar_vulkan\.so: missing required DT_NEEDED entry: libvulkan\.so",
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

# 19. proguard.txt missing SpeechHexagon keep rule
add_case(
    "proguard_missing_class",
    lambda e: e.__setitem__(
        "proguard.txt",
        "\n".join(l for l in e["proguard.txt"].decode("utf-8").splitlines() if "SpeechHexagon" not in l).encode("utf-8"),
    ),
    r"proguard\.txt does not keep dev\.azaeldrm\.roar\.SpeechHexagon",
)

# 19b. proguard.txt missing SpeechVulkan keep rule
add_case(
    "proguard_missing_vulkan",
    lambda e: e.__setitem__(
        "proguard.txt",
        "\n".join(l for l in e["proguard.txt"].decode("utf-8").splitlines() if "SpeechVulkan" not in l).encode("utf-8"),
    ),
    r"proguard\.txt does not keep dev\.azaeldrm\.roar\.SpeechVulkan",
)

# 19c. proguard.txt retaining stale SpeechOpencl keep rule
add_case(
    "proguard_stale_opencl",
    lambda e: e.__setitem__(
        "proguard.txt",
        (
            e["proguard.txt"].decode("utf-8").rstrip("\n")
            + "\n-keepclasseswithmembernames class dev.azaeldrm.roar.SpeechOpencl { native <methods>; }\n"
        ).encode("utf-8"),
    ),
    r"proguard\.txt must not keep retired dev\.azaeldrm\.roar\.SpeechOpencl",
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
    # 21. Wrong DT_NEEDED: libroar_hexagon.so with disallowed libOpenCL.so
    add_case(
        "hexagon_disallowed_opencl_dt_needed",
        lambda e: e.__setitem__(
            "jni/arm64-v8a/libroar_hexagon.so",
            patch_dynstr_bytes(e["jni/arm64-v8a/libroar_hexagon.so"], b"\x00libvulkan.so\x00", b"\x00libOpenCL.so\x00"),
        ),
        r"jni/arm64-v8a/libroar_hexagon\.so: disallowed DT_NEEDED entry: libOpenCL\.so",
    )

    # 21b. Missing roar_* export in libroar_hexagon.so
    add_case(
        "missing_roar_export_hexagon",
        lambda e, old=(first_roar_fn + "\x00").encode("utf-8"), new=(mutated_fn + "\x00").encode("utf-8"): e.__setitem__(
            "jni/arm64-v8a/libroar_hexagon.so", patch_dynstr_bytes(e["jni/arm64-v8a/libroar_hexagon.so"], old, new)
        ),
        rf"jni/arm64-v8a/libroar_hexagon\.so: missing exported roar_\* C ABI symbols:.*{re.escape(first_roar_fn)}",
    )

    # 21c. DSP hash mismatch
    add_case(
        "dsp_hash_mismatch",
        lambda e: e.__setitem__("assets/dsp/libggml-htp-v75.so.sha256", ("0" * 64 + "\n").encode("utf-8")),
        r"Hexagon DSP SHA-256 mismatch for assets/dsp/libggml-htp-v75\.so",
    )

    # 22. DSP wrong ELF architecture (with matching hash so arch check is tested)
    def t_dsp_wrong_arch(e):
        bad = e["jni/arm64-v8a/libroar.so"]
        e["assets/dsp/libggml-htp-v75.so"] = bad
        e["assets/dsp/libggml-htp-v75.so.sha256"] = (hashlib.sha256(bad).hexdigest() + "\n").encode("utf-8")

    add_case(
        "dsp_wrong_arch",
        t_dsp_wrong_arch,
        r"assets/dsp/libggml-htp-v75\.so: expected ELF32 little-endian Hexagon",
    )

    # 23. DSP build-machine path leak (with matching hash)
    def t_dsp_path_leak(e):
        bad = e["assets/dsp/libggml-htp-v75.so"] + b"\x00/srv/code/roar/dsp.c\x00"
        e["assets/dsp/libggml-htp-v75.so"] = bad
        e["assets/dsp/libggml-htp-v75.so.sha256"] = (hashlib.sha256(bad).hexdigest() + "\n").encode("utf-8")

    add_case(
        "dsp_build_path_leak",
        t_dsp_path_leak,
        r"assets/dsp/libggml-htp-v75\.so: contains build-machine path leak\(s\):.*(/srv/code/roar/dsp\.c)",
    )
else:
    add_case(
        "hexagon_present_in_no_hexagon",
        lambda e: e.__setitem__("jni/arm64-v8a/libroar_hexagon.so", e["jni/arm64-v8a/libroar.so"]),
        r"AAR checked with --no-hexagon must not contain Hexagon file: jni/arm64-v8a/libroar_hexagon\.so",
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
PY
fi
