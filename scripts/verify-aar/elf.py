"""Minimal ELF reader: identity, load segments, DT_NEEDED, and dynamic symbols."""

import struct


class ElfError(Exception):
    pass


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
