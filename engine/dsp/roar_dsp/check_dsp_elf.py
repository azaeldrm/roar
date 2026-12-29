#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Verifies a linked Hexagon DSP shared object (libroar_dsp_skel_v{73,75,79}.so) against:
#   - ELF32 little-endian ET_DYN, EM_HEXAGON (164), e_flags & 0xff == arch_flag
#   - Exactly 2 PT_LOAD segments (RX at 0, RW 4 KiB aligned, p_offset == p_vaddr)
#     plus 1 PT_DYNAMIC
#   - DT_SONAME == expected SONAME and DT_NEEDED subset of {libc.so, libgcc.so}
#   - Dynamic defined global exports == {roar_dsp_skel_handle_invoke}
#   - Every undefined dynamic import in imports-allowlist.txt
#   - Zero leaked host build-machine path strings anywhere in the binary

import argparse
import struct
import sys

ELF_MAGIC = b"\x7fELF"
ET_DYN = 3
EM_HEXAGON = 164
PT_LOAD = 1
PT_DYNAMIC = 2
PF_X = 1
PF_W = 2
PF_R = 4
SHT_DYNSYM = 11
SHT_STRTAB = 3
DT_NULL = 0
DT_NEEDED = 1
DT_STRTAB = 5
DT_SONAME = 14
STB_GLOBAL = 1
STB_WEAK = 2
SHN_UNDEF = 0
SWIV_SHT = 0xD3574956


def parse_allowlist(path):
    allowed = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("#", 1)
            sym = parts[0].strip()
            reason = parts[1].strip() if len(parts) > 1 else ""
            if sym:
                allowed[sym] = reason
    return allowed


def read_cstr(buf, off):
    end = buf.find(b"\x00", off)
    if end < 0:
        end = len(buf)
    return buf[off:end].decode("utf-8", errors="replace")


def verify_elf(so_path, allowlist_path, expected_soname, expected_export, expected_arch_flag, require_swiv=False):
    with open(so_path, "rb") as f:
        data = f.read()

    if len(data) < 52 or data[:4] != ELF_MAGIC:
        raise RuntimeError(f"{so_path}: not an ELF file")

    ei_class, ei_data = data[4], data[5]
    if ei_class != 1 or ei_data != 1:
        raise RuntimeError(f"{so_path}: expected ELF32 little-endian, got class={ei_class} data={ei_data}")

    (e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags,
     e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx) = struct.unpack_from("<HHIIIIIHHHHHH", data, 16)

    if e_type != ET_DYN:
        raise RuntimeError(f"Expected ET_DYN ({ET_DYN}), got {e_type}")
    if e_machine != EM_HEXAGON:
        raise RuntimeError(f"Expected EM_HEXAGON ({EM_HEXAGON}), got {e_machine}")
    if (e_flags & 0xff) != expected_arch_flag:
        raise RuntimeError(f"Expected arch flag 0x{expected_arch_flag:x}, got 0x{e_flags:x}")

    # Program headers: 2 PT_LOAD (RX at 0, RW 4K-aligned, offset == vaddr) + 1 PT_DYNAMIC.
    loads = []
    dynamics = []
    for i in range(e_phnum):
        p_type, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_flags, p_align = struct.unpack_from(
            "<IIIIIIII", data, e_phoff + i * e_phentsize
        )
        if p_type == PT_LOAD:
            loads.append((p_offset, p_vaddr, p_filesz, p_memsz, p_flags, p_align))
        elif p_type == PT_DYNAMIC:
            dynamics.append((p_offset, p_filesz))

    if len(loads) != 2 or len(dynamics) != 1:
        raise RuntimeError(f"Expected 2 PT_LOAD and 1 PT_DYNAMIC, got {len(loads)} LOAD and {len(dynamics)} DYNAMIC")

    for idx, (off, va, fsz, msz, flags, align) in enumerate(loads):
        if off != va:
            raise RuntimeError(f"PT_LOAD[{idx}]: p_offset (0x{off:x}) != p_vaddr (0x{va:x})")
        if align != 0x1000 or (off & 0xfff) != 0:
            raise RuntimeError(f"PT_LOAD[{idx}]: not 4 KiB aligned (off=0x{off:x}, align=0x{align:x})")
        if idx == 0 and (off != 0 or flags != (PF_R | PF_X)):
            raise RuntimeError(f"PT_LOAD[0]: expected RX at 0, got off=0x{off:x} flags=0x{flags:x}")
        if idx == 1 and flags != (PF_R | PF_W):
            raise RuntimeError(f"PT_LOAD[1]: expected RW, got flags=0x{flags:x}")

    # Section headers: locate .dynsym, .dynstr, optional SWIV.
    shdrs = []
    for i in range(e_shnum):
        sh = struct.unpack_from("<IIIIIIIIII", data, e_shoff + i * e_shentsize)
        shdrs.append(sh)

    dynsym_sh = None
    swiv_found = False
    for sh in shdrs:
        sh_type = sh[1]
        sh_offset = sh[4]
        sh_size = sh[5]
        if sh_type == SHT_DYNSYM:
            dynsym_sh = sh
        elif sh_type == SWIV_SHT:
            if sh_size >= 16 and data[sh_offset:sh_offset + 4] == b"SWIV":
                swiv_found = True

    if require_swiv and not swiv_found:
        raise RuntimeError("Missing valid SWIV section (0xD3574956)")
    if dynsym_sh is None:
        raise RuntimeError("Missing .dynsym section")

    dynstr_sh = shdrs[dynsym_sh[6]]
    if dynstr_sh[1] != SHT_STRTAB:
        raise RuntimeError(".dynsym sh_link does not point to SHT_STRTAB")
    dynstr = data[dynstr_sh[4]:dynstr_sh[4] + dynstr_sh[5]]

    # Dynamic tags: SONAME and NEEDED.
    dyn_off, dyn_sz = dynamics[0]
    soname = None
    needed = []
    for off in range(dyn_off, dyn_off + dyn_sz, 8):
        d_tag, d_val = struct.unpack_from("<iI", data, off)
        if d_tag == DT_NULL:
            break
        elif d_tag == DT_SONAME:
            soname = read_cstr(dynstr, d_val)
        elif d_tag == DT_NEEDED:
            needed.append(read_cstr(dynstr, d_val))

    if soname != expected_soname:
        raise RuntimeError(f"Expected DT_SONAME '{expected_soname}', got '{soname}'")
    bad_needed = [n for n in needed if n not in ("libc.so", "libgcc.so")]
    if bad_needed:
        raise RuntimeError(f"Unexpected DT_NEEDED entries: {sorted(needed)}")

    # Dynamic symbols: exports and imports.
    exports = set()
    imports = {}
    sym_off, sym_sz, sym_ent = dynsym_sh[4], dynsym_sh[5], dynsym_sh[9]
    for off in range(sym_off, sym_off + sym_sz, sym_ent):
        st_name, st_value, st_size, st_info, st_other, st_shndx = struct.unpack_from("<IIIBBH", data, off)
        if st_name == 0:
            continue
        name = read_cstr(dynstr, st_name)
        bind = st_info >> 4
        if st_shndx == SHN_UNDEF:
            imports[name] = "WEAK" if bind == STB_WEAK else "GLOBAL"
        elif bind in (STB_GLOBAL, STB_WEAK):
            exports.add(name)

    if exports != {expected_export}:
        raise RuntimeError(f"Expected exports {{{expected_export}}}, got {sorted(exports)}")

    allowed = parse_allowlist(allowlist_path)
    disallowed = sorted(sym for sym in imports if sym not in allowed)
    if disallowed:
        msg = "\n".join(f"  - {sym} ({imports[sym]})" for sym in disallowed)
        raise RuntimeError(f"Disallowed firmware imports not in {allowlist_path}:\n{msg}")

    # Zero leaked host build-machine paths anywhere in the binary.
    for prefix in ("srv", "home", "Users"):
        needle = ("/" + prefix + "/").encode("ascii")
        idx = data.find(needle)
        if idx >= 0:
            ctx = data[max(0, idx - 8):idx + 48]
            raise RuntimeError(f"Leaked host path {needle!r} at offset 0x{idx:x}: {ctx!r}")

    print(f"ELF CHECK PASS: {so_path}")
    print(f"  size={len(data)} B, arch=0x{e_flags:x}, soname={soname}, needed={sorted(needed)}, path_leaks=0")
    print(f"  exports={sorted(exports)}")
    print(f"  imports ({len(imports)} total, all allowlisted):")
    for sym in sorted(imports):
        print(f"    [{imports[sym]:6s}] {sym:55s} {allowed[sym]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", required=True)
    ap.add_argument("--allowlist", required=True)
    ap.add_argument("--soname", required=True)
    ap.add_argument("--export", default="roar_dsp_skel_handle_invoke")
    ap.add_argument("--arch-flag", type=lambda s: int(s, 0), default=0x75)
    ap.add_argument("--require-swiv", action="store_true")
    args = ap.parse_args()
    try:
        verify_elf(args.so, args.allowlist, args.soname, args.export, args.arch_flag, args.require_swiv)
    except RuntimeError as exc:
        print(f"ELF CHECK FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
