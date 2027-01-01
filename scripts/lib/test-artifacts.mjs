// Fake ZIP, ELF, and AAR building blocks shared by the release script tests (verify-aar, package-release, release-apk-check).
import { readFileSync } from "node:fs";
import { deflateRawSync } from "node:zlib";

const roarHeader = new URL("../../core/include/roar.h", import.meta.url);

export const DSP_SKELS = [
  "libroar_dsp_skel_v73.so",
  "libroar_dsp_skel_v75.so",
  "libroar_dsp_skel_v79.so",
];

export const VALID_AAR_MANIFEST = `<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android">
  <application>
    <uses-native-library android:name="libcdsprpc.so" android:required="false" />
  </application>
</manifest>
`;

export const VALID_PROGUARD_RULES = `
-keepclasseswithmembernames class dev.azaeldrm.roar.Core { native <methods>; }
-keepclassmembers class dev.azaeldrm.roar.NativeLogBridge { void onLog(int, java.lang.String); }
-keepclassmembers class dev.azaeldrm.roar.NativeHardwareBridge { void onEvent(int, int, int, long, double); }
-keepclassmembers class dev.azaeldrm.roar.TranscribeListener { boolean onText(java.lang.String, java.lang.String); }
`;

const CRC_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  CRC_TABLE[i] = c >>> 0;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/** Builds a ZIP archive; `stored: true` keeps an entry uncompressed (method 0 instead of 8 = deflate). */
export function makeZip(entries) {
  const locals = [];
  const centrals = [];
  let offset = 0;
  for (const { name, data, stored = false } of entries) {
    const nameBuf = Buffer.from(name, "utf8");
    const raw = Buffer.isBuffer(data) ? data : Buffer.from(data, "utf8");
    const method = stored ? 0 : 8;
    const payload = stored ? raw : deflateRawSync(raw);
    const crc = crc32(raw);

    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt16LE(method, 8);
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(payload.length, 18);
    local.writeUInt32LE(raw.length, 22);
    local.writeUInt16LE(nameBuf.length, 26);
    locals.push(local, nameBuf, payload);

    const central = Buffer.alloc(46);
    central.writeUInt32LE(0x02014b50, 0);
    central.writeUInt16LE(20, 4);
    central.writeUInt16LE(20, 6);
    central.writeUInt16LE(method, 10);
    central.writeUInt32LE(crc, 16);
    central.writeUInt32LE(payload.length, 20);
    central.writeUInt32LE(raw.length, 24);
    central.writeUInt16LE(nameBuf.length, 28);
    central.writeUInt32LE(offset, 42);
    centrals.push(central, nameBuf);

    offset += local.length + nameBuf.length + payload.length;
  }
  const centralBuf = Buffer.concat(centrals);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(centralBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  return Buffer.concat([...locals, centralBuf, eocd]);
}

function align8(n) {
  return (n + 7) & ~7;
}

/**
 * Builds a minimal valid ELF64 little-endian shared object with real PT_LOAD,
 * PT_DYNAMIC, DT_HASH, SHT_DYNSYM, SHT_DYNAMIC, and SHT_STRTAB tables.
 * Set stripSections=true to emit e_shnum=0 (program-header-only ELF).
 */
export function makeElf64({
  eMachine = 183,
  loadAligns = [16384],
  dtNeeded = ["liblog.so", "libc.so"],
  exportedSyms = ["JNI_OnLoad"],
  importedSyms = [],
  extraBytes = Buffer.alloc(0),
  stripSections = false,
} = {}) {
  const strParts = [Buffer.from([0])];
  const strOff = new Map();
  let strCursor = 1;
  const intern = (s) => {
    if (strOff.has(s)) return strOff.get(s);
    const b = Buffer.from(s + "\0", "utf8");
    strOff.set(s, strCursor);
    strParts.push(b);
    strCursor += b.length;
    return strOff.get(s);
  };
  for (const dep of dtNeeded) intern(dep);
  for (const sym of exportedSyms) intern(sym);
  for (const sym of importedSyms) intern(sym);
  const dynstrBuf = Buffer.concat(strParts);

  const symCount = 1 + exportedSyms.length + importedSyms.length;
  const dynsymBuf = Buffer.alloc(symCount * 24);
  exportedSyms.forEach((sym, idx) => {
    const off = (idx + 1) * 24;
    dynsymBuf.writeUInt32LE(intern(sym), off); // st_name
    dynsymBuf[off + 4] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
    dynsymBuf[off + 5] = 0; // STV_DEFAULT
    dynsymBuf.writeUInt16LE(1, off + 6); // st_shndx (defined)
    dynsymBuf.writeBigUInt64LE(0x1000n, off + 8);
    dynsymBuf.writeBigUInt64LE(4n, off + 16);
  });
  importedSyms.forEach((sym, idx) => {
    const off = (1 + exportedSyms.length + idx) * 24;
    dynsymBuf.writeUInt32LE(intern(sym), off); // st_name
    dynsymBuf[off + 4] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
    dynsymBuf[off + 5] = 0; // STV_DEFAULT
    dynsymBuf.writeUInt16LE(0, off + 6); // st_shndx = SHN_UNDEF (imported)
    dynsymBuf.writeBigUInt64LE(0n, off + 8);
    dynsymBuf.writeBigUInt64LE(0n, off + 16);
  });

  // SysV DT_HASH: nbucket=1, nchain=symCount, buckets[1], chains[symCount]
  const hashBuf = Buffer.alloc((2 + 1 + symCount) * 4);
  hashBuf.writeUInt32LE(1, 0);
  hashBuf.writeUInt32LE(symCount, 4);

  const phnum = loadAligns.length + 1; // PT_LOADs + PT_DYNAMIC
  const phoff = 64;
  const phentsize = 56;
  const dynstrOff = align8(phoff + phnum * phentsize);
  const dynsymOff = align8(dynstrOff + dynstrBuf.length);
  const hashOff = align8(dynsymOff + dynsymBuf.length);
  const dynOff = align8(hashOff + hashBuf.length);

  const dynEntries = [
    ...dtNeeded.map((dep) => [1n, BigInt(intern(dep))]), // DT_NEEDED
    [5n, BigInt(dynstrOff)], // DT_STRTAB
    [6n, BigInt(dynsymOff)], // DT_SYMTAB
    [10n, BigInt(dynstrBuf.length)], // DT_STRSZ
    [11n, 24n], // DT_SYMENT
    [4n, BigInt(hashOff)], // DT_HASH
    [0n, 0n], // DT_NULL
  ];
  const dynBuf = Buffer.alloc(dynEntries.length * 16);
  dynEntries.forEach(([tag, val], i) => {
    dynBuf.writeBigInt64LE(tag, i * 16);
    dynBuf.writeBigUInt64LE(val, i * 16 + 8);
  });

  const extraOff = align8(dynOff + dynBuf.length);
  const afterExtra = align8(extraOff + extraBytes.length);
  const shnum = stripSections ? 0 : 4;
  const shoff = stripSections ? 0 : afterExtra;
  const totalSize = stripSections ? afterExtra : shoff + shnum * 64;

  const buf = Buffer.alloc(totalSize);
  buf[0] = 0x7f;
  buf[1] = 0x45;
  buf[2] = 0x4c;
  buf[3] = 0x46;
  buf[4] = 2; // ELFCLASS64
  buf[5] = 1; // ELFDATA2LSB
  buf[6] = 1; // EV_CURRENT
  buf.writeUInt16LE(3, 16); // ET_DYN
  buf.writeUInt16LE(eMachine, 18);
  buf.writeUInt32LE(1, 20);
  buf.writeBigUInt64LE(BigInt(phoff), 32);
  buf.writeBigUInt64LE(BigInt(shoff), 40);
  buf.writeUInt16LE(64, 52);
  buf.writeUInt16LE(phentsize, 54);
  buf.writeUInt16LE(phnum, 56);
  buf.writeUInt16LE(64, 58);
  buf.writeUInt16LE(shnum, 60);

  loadAligns.forEach((align, i) => {
    const off = phoff + i * phentsize;
    buf.writeUInt32LE(1, off); // PT_LOAD
    buf.writeUInt32LE(5, off + 4); // PF_R | PF_X
    buf.writeBigUInt64LE(0n, off + 8); // p_offset
    buf.writeBigUInt64LE(0n, off + 16); // p_vaddr
    buf.writeBigUInt64LE(0n, off + 24); // p_paddr
    buf.writeBigUInt64LE(BigInt(totalSize), off + 32); // p_filesz
    buf.writeBigUInt64LE(BigInt(totalSize), off + 40); // p_memsz
    buf.writeBigUInt64LE(BigInt(align), off + 48); // p_align
  });

  // PT_DYNAMIC
  const ptDynOff = phoff + loadAligns.length * phentsize;
  buf.writeUInt32LE(2, ptDynOff);
  buf.writeUInt32LE(6, ptDynOff + 4);
  buf.writeBigUInt64LE(BigInt(dynOff), ptDynOff + 8);
  buf.writeBigUInt64LE(BigInt(dynOff), ptDynOff + 16);
  buf.writeBigUInt64LE(BigInt(dynOff), ptDynOff + 24);
  buf.writeBigUInt64LE(BigInt(dynBuf.length), ptDynOff + 32);
  buf.writeBigUInt64LE(BigInt(dynBuf.length), ptDynOff + 40);
  buf.writeBigUInt64LE(8n, ptDynOff + 48);

  dynstrBuf.copy(buf, dynstrOff);
  dynsymBuf.copy(buf, dynsymOff);
  hashBuf.copy(buf, hashOff);
  dynBuf.copy(buf, dynOff);
  extraBytes.copy(buf, extraOff);

  if (!stripSections) {
    const writeShdr = (idx, { type, offset, size, link = 0, entsize = 0 }) => {
      const o = shoff + idx * 64;
      buf.writeUInt32LE(type, o + 4);
      buf.writeBigUInt64LE(BigInt(offset), o + 24);
      buf.writeBigUInt64LE(BigInt(size), o + 32);
      buf.writeUInt32LE(link, o + 40);
      buf.writeBigUInt64LE(BigInt(entsize), o + 56);
    };
    writeShdr(0, { type: 0, offset: 0, size: 0 });
    writeShdr(1, { type: 3, offset: dynstrOff, size: dynstrBuf.length }); // SHT_STRTAB
    writeShdr(2, { type: 11, offset: dynsymOff, size: dynsymBuf.length, link: 1, entsize: 24 }); // SHT_DYNSYM
    writeShdr(3, { type: 6, offset: dynOff, size: dynBuf.length, link: 1, entsize: 16 }); // SHT_DYNAMIC
  }

  return buf;
}

export function makeHexagonElf(eMachine = 164, extraBytes = Buffer.alloc(0)) {
  const hdr = Buffer.alloc(64);
  hdr[0] = 0x7f;
  hdr[1] = 0x45;
  hdr[2] = 0x4c;
  hdr[3] = 0x46;
  hdr[4] = 1; // ELFCLASS32
  hdr[5] = 1; // ELFDATA2LSB
  hdr[6] = 1;
  hdr.writeUInt16LE(3, 16); // ET_DYN
  hdr.writeUInt16LE(eMachine, 18);
  return Buffer.concat([hdr, extraBytes]);
}

/** Names of every roar_* function declared in core/include/roar.h. */
export function parseRoarHeaderFuncs() {
  let text = readFileSync(roarHeader, "utf8");
  text = text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*/g, "");
  text = text.replace(/^[ \t]*#(?:[^\n\\]|\\.)*(?:\n|$)/gm, "\n");
  const funcs = new Set();
  for (const stmt of text.split(";")) {
    if (/\btypedef\b/.test(stmt)) continue;
    const m = /\b(roar_[A-Za-z0-9_]+)\s*\)?\s*\(/.exec(stmt.replace(/\{[^{}]*\}/g, ""));
    if (m) funcs.add(m[1]);
  }
  return [...funcs];
}
