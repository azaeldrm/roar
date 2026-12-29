// Generated from JDK 17 Character BMP tables (0x0080..0xFFFF), matching core/src/audio/unicode.{h,cpp}.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Utf8Char {
    /// Decoded code point, or `0xFFFF_FFFF` for an invalid byte.
    pub cp: u32,
    pub len: usize,
    pub valid: bool,
}

#[inline]
pub fn decode_utf8(s: &[u8], pos: usize) -> Utf8Char {
    let b0 = s[pos];
    if b0 < 0x80 {
        return Utf8Char {
            cp: u32::from(b0),
            len: 1,
            valid: true,
        };
    }
    let rem = s.len() - pos;
    if (0xC2..=0xDF).contains(&b0) {
        if rem >= 2 {
            let b1 = s[pos + 1];
            if (b1 & 0xC0) == 0x80 {
                return Utf8Char {
                    cp: (u32::from(b0 & 0x1F) << 6) | u32::from(b1 & 0x3F),
                    len: 2,
                    valid: true,
                };
            }
        }
        return Utf8Char {
            cp: u32::MAX,
            len: 1,
            valid: false,
        };
    }
    if (0xE0..=0xEF).contains(&b0) {
        if rem >= 3 {
            let b1 = s[pos + 1];
            let b2 = s[pos + 2];
            if (b1 & 0xC0) == 0x80
                && (b2 & 0xC0) == 0x80
                && !(b0 == 0xE0 && b1 < 0xA0)
                && !(b0 == 0xED && b1 >= 0xA0)
            {
                let cp = (u32::from(b0 & 0x0F) << 12)
                    | (u32::from(b1 & 0x3F) << 6)
                    | u32::from(b2 & 0x3F);
                return Utf8Char {
                    cp,
                    len: 3,
                    valid: true,
                };
            }
        }
        return Utf8Char {
            cp: u32::MAX,
            len: 1,
            valid: false,
        };
    }
    if (0xF0..=0xF4).contains(&b0) {
        if rem >= 4 {
            let b1 = s[pos + 1];
            let b2 = s[pos + 2];
            let b3 = s[pos + 3];
            if (b1 & 0xC0) == 0x80
                && (b2 & 0xC0) == 0x80
                && (b3 & 0xC0) == 0x80
                && !(b0 == 0xF0 && b1 < 0x90)
                && !(b0 == 0xF4 && b1 >= 0x90)
            {
                let cp = (u32::from(b0 & 0x07) << 18)
                    | (u32::from(b1 & 0x3F) << 12)
                    | (u32::from(b2 & 0x3F) << 6)
                    | u32::from(b3 & 0x3F);
                return Utf8Char {
                    cp,
                    len: 4,
                    valid: true,
                };
            }
        }
        return Utf8Char {
            cp: u32::MAX,
            len: 1,
            valid: false,
        };
    }
    Utf8Char {
        cp: u32::MAX,
        len: 1,
        valid: false,
    }
}

#[inline]
pub fn append_utf8(out: &mut Vec<u8>, cp: u32) {
    if cp < 0x80 {
        out.push(cp as u8);
    } else if cp < 0x800 {
        out.push((0xC0 | (cp >> 6)) as u8);
        out.push((0x80 | (cp & 0x3F)) as u8);
    } else if cp <= 0xFFFF {
        out.push((0xE0 | (cp >> 12)) as u8);
        out.push((0x80 | ((cp >> 6) & 0x3F)) as u8);
        out.push((0x80 | (cp & 0x3F)) as u8);
    } else {
        out.push((0xF0 | (cp >> 18)) as u8);
        out.push((0x80 | ((cp >> 12) & 0x3F)) as u8);
        out.push((0x80 | ((cp >> 6) & 0x3F)) as u8);
        out.push((0x80 | (cp & 0x3F)) as u8);
    }
}

#[derive(Clone, Copy)]
struct Range {
    lo: u16,
    hi: u16,
}

#[derive(Clone, Copy)]
struct StepRange {
    lo: u16,
    hi: u16,
    step: u8,
}

#[derive(Clone, Copy)]
struct LowerRun {
    lo: u16,
    hi: u16,
    delta: i32,
    step: u8,
}

const LETTER_RANGES: &[Range] = &[
    Range { lo: 0x00AA, hi: 0x00AA }, Range { lo: 0x00B5, hi: 0x00B5 }, Range { lo: 0x00BA, hi: 0x00BA }, Range { lo: 0x00C0, hi: 0x00D6 }, Range { lo: 0x00D8, hi: 0x00F6 }, Range { lo: 0x00F8, hi: 0x02C1 },
    Range { lo: 0x02C6, hi: 0x02D1 }, Range { lo: 0x02E0, hi: 0x02E4 }, Range { lo: 0x02EC, hi: 0x02EC }, Range { lo: 0x02EE, hi: 0x02EE }, Range { lo: 0x0370, hi: 0x0374 }, Range { lo: 0x0376, hi: 0x0377 },
    Range { lo: 0x037A, hi: 0x037D }, Range { lo: 0x037F, hi: 0x037F }, Range { lo: 0x0386, hi: 0x0386 }, Range { lo: 0x0388, hi: 0x038A }, Range { lo: 0x038C, hi: 0x038C }, Range { lo: 0x038E, hi: 0x03A1 },
    Range { lo: 0x03A3, hi: 0x03F5 }, Range { lo: 0x03F7, hi: 0x0481 }, Range { lo: 0x048A, hi: 0x052F }, Range { lo: 0x0531, hi: 0x0556 }, Range { lo: 0x0559, hi: 0x0559 }, Range { lo: 0x0560, hi: 0x0588 },
    Range { lo: 0x05D0, hi: 0x05EA }, Range { lo: 0x05EF, hi: 0x05F2 }, Range { lo: 0x0620, hi: 0x064A }, Range { lo: 0x066E, hi: 0x066F }, Range { lo: 0x0671, hi: 0x06D3 }, Range { lo: 0x06D5, hi: 0x06D5 },
    Range { lo: 0x06E5, hi: 0x06E6 }, Range { lo: 0x06EE, hi: 0x06EF }, Range { lo: 0x06FA, hi: 0x06FC }, Range { lo: 0x06FF, hi: 0x06FF }, Range { lo: 0x0710, hi: 0x0710 }, Range { lo: 0x0712, hi: 0x072F },
    Range { lo: 0x074D, hi: 0x07A5 }, Range { lo: 0x07B1, hi: 0x07B1 }, Range { lo: 0x07CA, hi: 0x07EA }, Range { lo: 0x07F4, hi: 0x07F5 }, Range { lo: 0x07FA, hi: 0x07FA }, Range { lo: 0x0800, hi: 0x0815 },
    Range { lo: 0x081A, hi: 0x081A }, Range { lo: 0x0824, hi: 0x0824 }, Range { lo: 0x0828, hi: 0x0828 }, Range { lo: 0x0840, hi: 0x0858 }, Range { lo: 0x0860, hi: 0x086A }, Range { lo: 0x08A0, hi: 0x08B4 },
    Range { lo: 0x08B6, hi: 0x08C7 }, Range { lo: 0x0904, hi: 0x0939 }, Range { lo: 0x093D, hi: 0x093D }, Range { lo: 0x0950, hi: 0x0950 }, Range { lo: 0x0958, hi: 0x0961 }, Range { lo: 0x0971, hi: 0x0980 },
    Range { lo: 0x0985, hi: 0x098C }, Range { lo: 0x098F, hi: 0x0990 }, Range { lo: 0x0993, hi: 0x09A8 }, Range { lo: 0x09AA, hi: 0x09B0 }, Range { lo: 0x09B2, hi: 0x09B2 }, Range { lo: 0x09B6, hi: 0x09B9 },
    Range { lo: 0x09BD, hi: 0x09BD }, Range { lo: 0x09CE, hi: 0x09CE }, Range { lo: 0x09DC, hi: 0x09DD }, Range { lo: 0x09DF, hi: 0x09E1 }, Range { lo: 0x09F0, hi: 0x09F1 }, Range { lo: 0x09FC, hi: 0x09FC },
    Range { lo: 0x0A05, hi: 0x0A0A }, Range { lo: 0x0A0F, hi: 0x0A10 }, Range { lo: 0x0A13, hi: 0x0A28 }, Range { lo: 0x0A2A, hi: 0x0A30 }, Range { lo: 0x0A32, hi: 0x0A33 }, Range { lo: 0x0A35, hi: 0x0A36 },
    Range { lo: 0x0A38, hi: 0x0A39 }, Range { lo: 0x0A59, hi: 0x0A5C }, Range { lo: 0x0A5E, hi: 0x0A5E }, Range { lo: 0x0A72, hi: 0x0A74 }, Range { lo: 0x0A85, hi: 0x0A8D }, Range { lo: 0x0A8F, hi: 0x0A91 },
    Range { lo: 0x0A93, hi: 0x0AA8 }, Range { lo: 0x0AAA, hi: 0x0AB0 }, Range { lo: 0x0AB2, hi: 0x0AB3 }, Range { lo: 0x0AB5, hi: 0x0AB9 }, Range { lo: 0x0ABD, hi: 0x0ABD }, Range { lo: 0x0AD0, hi: 0x0AD0 },
    Range { lo: 0x0AE0, hi: 0x0AE1 }, Range { lo: 0x0AF9, hi: 0x0AF9 }, Range { lo: 0x0B05, hi: 0x0B0C }, Range { lo: 0x0B0F, hi: 0x0B10 }, Range { lo: 0x0B13, hi: 0x0B28 }, Range { lo: 0x0B2A, hi: 0x0B30 },
    Range { lo: 0x0B32, hi: 0x0B33 }, Range { lo: 0x0B35, hi: 0x0B39 }, Range { lo: 0x0B3D, hi: 0x0B3D }, Range { lo: 0x0B5C, hi: 0x0B5D }, Range { lo: 0x0B5F, hi: 0x0B61 }, Range { lo: 0x0B71, hi: 0x0B71 },
    Range { lo: 0x0B83, hi: 0x0B83 }, Range { lo: 0x0B85, hi: 0x0B8A }, Range { lo: 0x0B8E, hi: 0x0B90 }, Range { lo: 0x0B92, hi: 0x0B95 }, Range { lo: 0x0B99, hi: 0x0B9A }, Range { lo: 0x0B9C, hi: 0x0B9C },
    Range { lo: 0x0B9E, hi: 0x0B9F }, Range { lo: 0x0BA3, hi: 0x0BA4 }, Range { lo: 0x0BA8, hi: 0x0BAA }, Range { lo: 0x0BAE, hi: 0x0BB9 }, Range { lo: 0x0BD0, hi: 0x0BD0 }, Range { lo: 0x0C05, hi: 0x0C0C },
    Range { lo: 0x0C0E, hi: 0x0C10 }, Range { lo: 0x0C12, hi: 0x0C28 }, Range { lo: 0x0C2A, hi: 0x0C39 }, Range { lo: 0x0C3D, hi: 0x0C3D }, Range { lo: 0x0C58, hi: 0x0C5A }, Range { lo: 0x0C60, hi: 0x0C61 },
    Range { lo: 0x0C80, hi: 0x0C80 }, Range { lo: 0x0C85, hi: 0x0C8C }, Range { lo: 0x0C8E, hi: 0x0C90 }, Range { lo: 0x0C92, hi: 0x0CA8 }, Range { lo: 0x0CAA, hi: 0x0CB3 }, Range { lo: 0x0CB5, hi: 0x0CB9 },
    Range { lo: 0x0CBD, hi: 0x0CBD }, Range { lo: 0x0CDE, hi: 0x0CDE }, Range { lo: 0x0CE0, hi: 0x0CE1 }, Range { lo: 0x0CF1, hi: 0x0CF2 }, Range { lo: 0x0D04, hi: 0x0D0C }, Range { lo: 0x0D0E, hi: 0x0D10 },
    Range { lo: 0x0D12, hi: 0x0D3A }, Range { lo: 0x0D3D, hi: 0x0D3D }, Range { lo: 0x0D4E, hi: 0x0D4E }, Range { lo: 0x0D54, hi: 0x0D56 }, Range { lo: 0x0D5F, hi: 0x0D61 }, Range { lo: 0x0D7A, hi: 0x0D7F },
    Range { lo: 0x0D85, hi: 0x0D96 }, Range { lo: 0x0D9A, hi: 0x0DB1 }, Range { lo: 0x0DB3, hi: 0x0DBB }, Range { lo: 0x0DBD, hi: 0x0DBD }, Range { lo: 0x0DC0, hi: 0x0DC6 }, Range { lo: 0x0E01, hi: 0x0E30 },
    Range { lo: 0x0E32, hi: 0x0E33 }, Range { lo: 0x0E40, hi: 0x0E46 }, Range { lo: 0x0E81, hi: 0x0E82 }, Range { lo: 0x0E84, hi: 0x0E84 }, Range { lo: 0x0E86, hi: 0x0E8A }, Range { lo: 0x0E8C, hi: 0x0EA3 },
    Range { lo: 0x0EA5, hi: 0x0EA5 }, Range { lo: 0x0EA7, hi: 0x0EB0 }, Range { lo: 0x0EB2, hi: 0x0EB3 }, Range { lo: 0x0EBD, hi: 0x0EBD }, Range { lo: 0x0EC0, hi: 0x0EC4 }, Range { lo: 0x0EC6, hi: 0x0EC6 },
    Range { lo: 0x0EDC, hi: 0x0EDF }, Range { lo: 0x0F00, hi: 0x0F00 }, Range { lo: 0x0F40, hi: 0x0F47 }, Range { lo: 0x0F49, hi: 0x0F6C }, Range { lo: 0x0F88, hi: 0x0F8C }, Range { lo: 0x1000, hi: 0x102A },
    Range { lo: 0x103F, hi: 0x103F }, Range { lo: 0x1050, hi: 0x1055 }, Range { lo: 0x105A, hi: 0x105D }, Range { lo: 0x1061, hi: 0x1061 }, Range { lo: 0x1065, hi: 0x1066 }, Range { lo: 0x106E, hi: 0x1070 },
    Range { lo: 0x1075, hi: 0x1081 }, Range { lo: 0x108E, hi: 0x108E }, Range { lo: 0x10A0, hi: 0x10C5 }, Range { lo: 0x10C7, hi: 0x10C7 }, Range { lo: 0x10CD, hi: 0x10CD }, Range { lo: 0x10D0, hi: 0x10FA },
    Range { lo: 0x10FC, hi: 0x1248 }, Range { lo: 0x124A, hi: 0x124D }, Range { lo: 0x1250, hi: 0x1256 }, Range { lo: 0x1258, hi: 0x1258 }, Range { lo: 0x125A, hi: 0x125D }, Range { lo: 0x1260, hi: 0x1288 },
    Range { lo: 0x128A, hi: 0x128D }, Range { lo: 0x1290, hi: 0x12B0 }, Range { lo: 0x12B2, hi: 0x12B5 }, Range { lo: 0x12B8, hi: 0x12BE }, Range { lo: 0x12C0, hi: 0x12C0 }, Range { lo: 0x12C2, hi: 0x12C5 },
    Range { lo: 0x12C8, hi: 0x12D6 }, Range { lo: 0x12D8, hi: 0x1310 }, Range { lo: 0x1312, hi: 0x1315 }, Range { lo: 0x1318, hi: 0x135A }, Range { lo: 0x1380, hi: 0x138F }, Range { lo: 0x13A0, hi: 0x13F5 },
    Range { lo: 0x13F8, hi: 0x13FD }, Range { lo: 0x1401, hi: 0x166C }, Range { lo: 0x166F, hi: 0x167F }, Range { lo: 0x1681, hi: 0x169A }, Range { lo: 0x16A0, hi: 0x16EA }, Range { lo: 0x16F1, hi: 0x16F8 },
    Range { lo: 0x1700, hi: 0x170C }, Range { lo: 0x170E, hi: 0x1711 }, Range { lo: 0x1720, hi: 0x1731 }, Range { lo: 0x1740, hi: 0x1751 }, Range { lo: 0x1760, hi: 0x176C }, Range { lo: 0x176E, hi: 0x1770 },
    Range { lo: 0x1780, hi: 0x17B3 }, Range { lo: 0x17D7, hi: 0x17D7 }, Range { lo: 0x17DC, hi: 0x17DC }, Range { lo: 0x1820, hi: 0x1878 }, Range { lo: 0x1880, hi: 0x1884 }, Range { lo: 0x1887, hi: 0x18A8 },
    Range { lo: 0x18AA, hi: 0x18AA }, Range { lo: 0x18B0, hi: 0x18F5 }, Range { lo: 0x1900, hi: 0x191E }, Range { lo: 0x1950, hi: 0x196D }, Range { lo: 0x1970, hi: 0x1974 }, Range { lo: 0x1980, hi: 0x19AB },
    Range { lo: 0x19B0, hi: 0x19C9 }, Range { lo: 0x1A00, hi: 0x1A16 }, Range { lo: 0x1A20, hi: 0x1A54 }, Range { lo: 0x1AA7, hi: 0x1AA7 }, Range { lo: 0x1B05, hi: 0x1B33 }, Range { lo: 0x1B45, hi: 0x1B4B },
    Range { lo: 0x1B83, hi: 0x1BA0 }, Range { lo: 0x1BAE, hi: 0x1BAF }, Range { lo: 0x1BBA, hi: 0x1BE5 }, Range { lo: 0x1C00, hi: 0x1C23 }, Range { lo: 0x1C4D, hi: 0x1C4F }, Range { lo: 0x1C5A, hi: 0x1C7D },
    Range { lo: 0x1C80, hi: 0x1C88 }, Range { lo: 0x1C90, hi: 0x1CBA }, Range { lo: 0x1CBD, hi: 0x1CBF }, Range { lo: 0x1CE9, hi: 0x1CEC }, Range { lo: 0x1CEE, hi: 0x1CF3 }, Range { lo: 0x1CF5, hi: 0x1CF6 },
    Range { lo: 0x1CFA, hi: 0x1CFA }, Range { lo: 0x1D00, hi: 0x1DBF }, Range { lo: 0x1E00, hi: 0x1F15 }, Range { lo: 0x1F18, hi: 0x1F1D }, Range { lo: 0x1F20, hi: 0x1F45 }, Range { lo: 0x1F48, hi: 0x1F4D },
    Range { lo: 0x1F50, hi: 0x1F57 }, Range { lo: 0x1F59, hi: 0x1F59 }, Range { lo: 0x1F5B, hi: 0x1F5B }, Range { lo: 0x1F5D, hi: 0x1F5D }, Range { lo: 0x1F5F, hi: 0x1F7D }, Range { lo: 0x1F80, hi: 0x1FB4 },
    Range { lo: 0x1FB6, hi: 0x1FBC }, Range { lo: 0x1FBE, hi: 0x1FBE }, Range { lo: 0x1FC2, hi: 0x1FC4 }, Range { lo: 0x1FC6, hi: 0x1FCC }, Range { lo: 0x1FD0, hi: 0x1FD3 }, Range { lo: 0x1FD6, hi: 0x1FDB },
    Range { lo: 0x1FE0, hi: 0x1FEC }, Range { lo: 0x1FF2, hi: 0x1FF4 }, Range { lo: 0x1FF6, hi: 0x1FFC }, Range { lo: 0x2071, hi: 0x2071 }, Range { lo: 0x207F, hi: 0x207F }, Range { lo: 0x2090, hi: 0x209C },
    Range { lo: 0x2102, hi: 0x2102 }, Range { lo: 0x2107, hi: 0x2107 }, Range { lo: 0x210A, hi: 0x2113 }, Range { lo: 0x2115, hi: 0x2115 }, Range { lo: 0x2119, hi: 0x211D }, Range { lo: 0x2124, hi: 0x2124 },
    Range { lo: 0x2126, hi: 0x2126 }, Range { lo: 0x2128, hi: 0x2128 }, Range { lo: 0x212A, hi: 0x212D }, Range { lo: 0x212F, hi: 0x2139 }, Range { lo: 0x213C, hi: 0x213F }, Range { lo: 0x2145, hi: 0x2149 },
    Range { lo: 0x214E, hi: 0x214E }, Range { lo: 0x2183, hi: 0x2184 }, Range { lo: 0x2C00, hi: 0x2C2E }, Range { lo: 0x2C30, hi: 0x2C5E }, Range { lo: 0x2C60, hi: 0x2CE4 }, Range { lo: 0x2CEB, hi: 0x2CEE },
    Range { lo: 0x2CF2, hi: 0x2CF3 }, Range { lo: 0x2D00, hi: 0x2D25 }, Range { lo: 0x2D27, hi: 0x2D27 }, Range { lo: 0x2D2D, hi: 0x2D2D }, Range { lo: 0x2D30, hi: 0x2D67 }, Range { lo: 0x2D6F, hi: 0x2D6F },
    Range { lo: 0x2D80, hi: 0x2D96 }, Range { lo: 0x2DA0, hi: 0x2DA6 }, Range { lo: 0x2DA8, hi: 0x2DAE }, Range { lo: 0x2DB0, hi: 0x2DB6 }, Range { lo: 0x2DB8, hi: 0x2DBE }, Range { lo: 0x2DC0, hi: 0x2DC6 },
    Range { lo: 0x2DC8, hi: 0x2DCE }, Range { lo: 0x2DD0, hi: 0x2DD6 }, Range { lo: 0x2DD8, hi: 0x2DDE }, Range { lo: 0x2E2F, hi: 0x2E2F }, Range { lo: 0x3005, hi: 0x3006 }, Range { lo: 0x3031, hi: 0x3035 },
    Range { lo: 0x303B, hi: 0x303C }, Range { lo: 0x3041, hi: 0x3096 }, Range { lo: 0x309D, hi: 0x309F }, Range { lo: 0x30A1, hi: 0x30FA }, Range { lo: 0x30FC, hi: 0x30FF }, Range { lo: 0x3105, hi: 0x312F },
    Range { lo: 0x3131, hi: 0x318E }, Range { lo: 0x31A0, hi: 0x31BF }, Range { lo: 0x31F0, hi: 0x31FF }, Range { lo: 0x3400, hi: 0x4DBF }, Range { lo: 0x4E00, hi: 0x9FFC }, Range { lo: 0xA000, hi: 0xA48C },
    Range { lo: 0xA4D0, hi: 0xA4FD }, Range { lo: 0xA500, hi: 0xA60C }, Range { lo: 0xA610, hi: 0xA61F }, Range { lo: 0xA62A, hi: 0xA62B }, Range { lo: 0xA640, hi: 0xA66E }, Range { lo: 0xA67F, hi: 0xA69D },
    Range { lo: 0xA6A0, hi: 0xA6E5 }, Range { lo: 0xA717, hi: 0xA71F }, Range { lo: 0xA722, hi: 0xA788 }, Range { lo: 0xA78B, hi: 0xA7BF }, Range { lo: 0xA7C2, hi: 0xA7CA }, Range { lo: 0xA7F5, hi: 0xA801 },
    Range { lo: 0xA803, hi: 0xA805 }, Range { lo: 0xA807, hi: 0xA80A }, Range { lo: 0xA80C, hi: 0xA822 }, Range { lo: 0xA840, hi: 0xA873 }, Range { lo: 0xA882, hi: 0xA8B3 }, Range { lo: 0xA8F2, hi: 0xA8F7 },
    Range { lo: 0xA8FB, hi: 0xA8FB }, Range { lo: 0xA8FD, hi: 0xA8FE }, Range { lo: 0xA90A, hi: 0xA925 }, Range { lo: 0xA930, hi: 0xA946 }, Range { lo: 0xA960, hi: 0xA97C }, Range { lo: 0xA984, hi: 0xA9B2 },
    Range { lo: 0xA9CF, hi: 0xA9CF }, Range { lo: 0xA9E0, hi: 0xA9E4 }, Range { lo: 0xA9E6, hi: 0xA9EF }, Range { lo: 0xA9FA, hi: 0xA9FE }, Range { lo: 0xAA00, hi: 0xAA28 }, Range { lo: 0xAA40, hi: 0xAA42 },
    Range { lo: 0xAA44, hi: 0xAA4B }, Range { lo: 0xAA60, hi: 0xAA76 }, Range { lo: 0xAA7A, hi: 0xAA7A }, Range { lo: 0xAA7E, hi: 0xAAAF }, Range { lo: 0xAAB1, hi: 0xAAB1 }, Range { lo: 0xAAB5, hi: 0xAAB6 },
    Range { lo: 0xAAB9, hi: 0xAABD }, Range { lo: 0xAAC0, hi: 0xAAC0 }, Range { lo: 0xAAC2, hi: 0xAAC2 }, Range { lo: 0xAADB, hi: 0xAADD }, Range { lo: 0xAAE0, hi: 0xAAEA }, Range { lo: 0xAAF2, hi: 0xAAF4 },
    Range { lo: 0xAB01, hi: 0xAB06 }, Range { lo: 0xAB09, hi: 0xAB0E }, Range { lo: 0xAB11, hi: 0xAB16 }, Range { lo: 0xAB20, hi: 0xAB26 }, Range { lo: 0xAB28, hi: 0xAB2E }, Range { lo: 0xAB30, hi: 0xAB5A },
    Range { lo: 0xAB5C, hi: 0xAB69 }, Range { lo: 0xAB70, hi: 0xABE2 }, Range { lo: 0xAC00, hi: 0xD7A3 }, Range { lo: 0xD7B0, hi: 0xD7C6 }, Range { lo: 0xD7CB, hi: 0xD7FB }, Range { lo: 0xF900, hi: 0xFA6D },
    Range { lo: 0xFA70, hi: 0xFAD9 }, Range { lo: 0xFB00, hi: 0xFB06 }, Range { lo: 0xFB13, hi: 0xFB17 }, Range { lo: 0xFB1D, hi: 0xFB1D }, Range { lo: 0xFB1F, hi: 0xFB28 }, Range { lo: 0xFB2A, hi: 0xFB36 },
    Range { lo: 0xFB38, hi: 0xFB3C }, Range { lo: 0xFB3E, hi: 0xFB3E }, Range { lo: 0xFB40, hi: 0xFB41 }, Range { lo: 0xFB43, hi: 0xFB44 }, Range { lo: 0xFB46, hi: 0xFBB1 }, Range { lo: 0xFBD3, hi: 0xFD3D },
    Range { lo: 0xFD50, hi: 0xFD8F }, Range { lo: 0xFD92, hi: 0xFDC7 }, Range { lo: 0xFDF0, hi: 0xFDFB }, Range { lo: 0xFE70, hi: 0xFE74 }, Range { lo: 0xFE76, hi: 0xFEFC }, Range { lo: 0xFF21, hi: 0xFF3A },
    Range { lo: 0xFF41, hi: 0xFF5A }, Range { lo: 0xFF66, hi: 0xFFBE }, Range { lo: 0xFFC2, hi: 0xFFC7 }, Range { lo: 0xFFCA, hi: 0xFFCF }, Range { lo: 0xFFD2, hi: 0xFFD7 }, Range { lo: 0xFFDA, hi: 0xFFDC },
];

const DIGIT_RANGES: &[Range] = &[
    Range { lo: 0x0660, hi: 0x0669 }, Range { lo: 0x06F0, hi: 0x06F9 }, Range { lo: 0x07C0, hi: 0x07C9 }, Range { lo: 0x0966, hi: 0x096F }, Range { lo: 0x09E6, hi: 0x09EF }, Range { lo: 0x0A66, hi: 0x0A6F },
    Range { lo: 0x0AE6, hi: 0x0AEF }, Range { lo: 0x0B66, hi: 0x0B6F }, Range { lo: 0x0BE6, hi: 0x0BEF }, Range { lo: 0x0C66, hi: 0x0C6F }, Range { lo: 0x0CE6, hi: 0x0CEF }, Range { lo: 0x0D66, hi: 0x0D6F },
    Range { lo: 0x0DE6, hi: 0x0DEF }, Range { lo: 0x0E50, hi: 0x0E59 }, Range { lo: 0x0ED0, hi: 0x0ED9 }, Range { lo: 0x0F20, hi: 0x0F29 }, Range { lo: 0x1040, hi: 0x1049 }, Range { lo: 0x1090, hi: 0x1099 },
    Range { lo: 0x17E0, hi: 0x17E9 }, Range { lo: 0x1810, hi: 0x1819 }, Range { lo: 0x1946, hi: 0x194F }, Range { lo: 0x19D0, hi: 0x19D9 }, Range { lo: 0x1A80, hi: 0x1A89 }, Range { lo: 0x1A90, hi: 0x1A99 },
    Range { lo: 0x1B50, hi: 0x1B59 }, Range { lo: 0x1BB0, hi: 0x1BB9 }, Range { lo: 0x1C40, hi: 0x1C49 }, Range { lo: 0x1C50, hi: 0x1C59 }, Range { lo: 0xA620, hi: 0xA629 }, Range { lo: 0xA8D0, hi: 0xA8D9 },
    Range { lo: 0xA900, hi: 0xA909 }, Range { lo: 0xA9D0, hi: 0xA9D9 }, Range { lo: 0xA9F0, hi: 0xA9F9 }, Range { lo: 0xAA50, hi: 0xAA59 }, Range { lo: 0xABF0, hi: 0xABF9 }, Range { lo: 0xFF10, hi: 0xFF19 },
];

const UPPER_RANGES: &[StepRange] = &[
    StepRange { lo: 0x00C0, hi: 0x00D6, step: 1 }, StepRange { lo: 0x00D8, hi: 0x00DE, step: 1 }, StepRange { lo: 0x0100, hi: 0x0136, step: 2 }, StepRange { lo: 0x0139, hi: 0x0147, step: 2 }, StepRange { lo: 0x014A, hi: 0x0176, step: 2 },
    StepRange { lo: 0x0178, hi: 0x0179, step: 1 }, StepRange { lo: 0x017B, hi: 0x017D, step: 2 }, StepRange { lo: 0x0181, hi: 0x0182, step: 1 }, StepRange { lo: 0x0184, hi: 0x0184, step: 2 }, StepRange { lo: 0x0186, hi: 0x0187, step: 1 },
    StepRange { lo: 0x0189, hi: 0x018B, step: 1 }, StepRange { lo: 0x018E, hi: 0x0191, step: 1 }, StepRange { lo: 0x0193, hi: 0x0194, step: 1 }, StepRange { lo: 0x0196, hi: 0x0198, step: 1 }, StepRange { lo: 0x019C, hi: 0x019D, step: 1 },
    StepRange { lo: 0x019F, hi: 0x01A0, step: 1 }, StepRange { lo: 0x01A2, hi: 0x01A4, step: 2 }, StepRange { lo: 0x01A6, hi: 0x01A7, step: 1 }, StepRange { lo: 0x01A9, hi: 0x01A9, step: 1 }, StepRange { lo: 0x01AC, hi: 0x01AC, step: 2 },
    StepRange { lo: 0x01AE, hi: 0x01AF, step: 1 }, StepRange { lo: 0x01B1, hi: 0x01B3, step: 1 }, StepRange { lo: 0x01B5, hi: 0x01B5, step: 2 }, StepRange { lo: 0x01B7, hi: 0x01B8, step: 1 }, StepRange { lo: 0x01BC, hi: 0x01BC, step: 1 },
    StepRange { lo: 0x01C4, hi: 0x01C4, step: 1 }, StepRange { lo: 0x01C7, hi: 0x01C7, step: 1 }, StepRange { lo: 0x01CA, hi: 0x01CA, step: 1 }, StepRange { lo: 0x01CD, hi: 0x01DB, step: 2 }, StepRange { lo: 0x01DE, hi: 0x01EE, step: 2 },
    StepRange { lo: 0x01F1, hi: 0x01F1, step: 1 }, StepRange { lo: 0x01F4, hi: 0x01F4, step: 2 }, StepRange { lo: 0x01F6, hi: 0x01F8, step: 1 }, StepRange { lo: 0x01FA, hi: 0x0232, step: 2 }, StepRange { lo: 0x023A, hi: 0x023B, step: 1 },
    StepRange { lo: 0x023D, hi: 0x023E, step: 1 }, StepRange { lo: 0x0241, hi: 0x0241, step: 2 }, StepRange { lo: 0x0243, hi: 0x0246, step: 1 }, StepRange { lo: 0x0248, hi: 0x024E, step: 2 }, StepRange { lo: 0x0370, hi: 0x0372, step: 2 },
    StepRange { lo: 0x0376, hi: 0x0376, step: 1 }, StepRange { lo: 0x037F, hi: 0x037F, step: 1 }, StepRange { lo: 0x0386, hi: 0x0386, step: 2 }, StepRange { lo: 0x0388, hi: 0x038A, step: 1 }, StepRange { lo: 0x038C, hi: 0x038C, step: 2 },
    StepRange { lo: 0x038E, hi: 0x038F, step: 1 }, StepRange { lo: 0x0391, hi: 0x03A1, step: 1 }, StepRange { lo: 0x03A3, hi: 0x03AB, step: 1 }, StepRange { lo: 0x03CF, hi: 0x03CF, step: 1 }, StepRange { lo: 0x03D2, hi: 0x03D4, step: 1 },
    StepRange { lo: 0x03D8, hi: 0x03EE, step: 2 }, StepRange { lo: 0x03F4, hi: 0x03F4, step: 1 }, StepRange { lo: 0x03F7, hi: 0x03F7, step: 2 }, StepRange { lo: 0x03F9, hi: 0x03FA, step: 1 }, StepRange { lo: 0x03FD, hi: 0x042F, step: 1 },
    StepRange { lo: 0x0460, hi: 0x0480, step: 2 }, StepRange { lo: 0x048A, hi: 0x04BE, step: 2 }, StepRange { lo: 0x04C0, hi: 0x04C1, step: 1 }, StepRange { lo: 0x04C3, hi: 0x04CD, step: 2 }, StepRange { lo: 0x04D0, hi: 0x052E, step: 2 },
    StepRange { lo: 0x0531, hi: 0x0556, step: 1 }, StepRange { lo: 0x10A0, hi: 0x10C5, step: 1 }, StepRange { lo: 0x10C7, hi: 0x10C7, step: 1 }, StepRange { lo: 0x10CD, hi: 0x10CD, step: 1 }, StepRange { lo: 0x13A0, hi: 0x13F5, step: 1 },
    StepRange { lo: 0x1C90, hi: 0x1CBA, step: 1 }, StepRange { lo: 0x1CBD, hi: 0x1CBF, step: 1 }, StepRange { lo: 0x1E00, hi: 0x1E94, step: 2 }, StepRange { lo: 0x1E9E, hi: 0x1EFE, step: 2 }, StepRange { lo: 0x1F08, hi: 0x1F0F, step: 1 },
    StepRange { lo: 0x1F18, hi: 0x1F1D, step: 1 }, StepRange { lo: 0x1F28, hi: 0x1F2F, step: 1 }, StepRange { lo: 0x1F38, hi: 0x1F3F, step: 1 }, StepRange { lo: 0x1F48, hi: 0x1F4D, step: 1 }, StepRange { lo: 0x1F59, hi: 0x1F5F, step: 2 },
    StepRange { lo: 0x1F68, hi: 0x1F6F, step: 1 }, StepRange { lo: 0x1FB8, hi: 0x1FBB, step: 1 }, StepRange { lo: 0x1FC8, hi: 0x1FCB, step: 1 }, StepRange { lo: 0x1FD8, hi: 0x1FDB, step: 1 }, StepRange { lo: 0x1FE8, hi: 0x1FEC, step: 1 },
    StepRange { lo: 0x1FF8, hi: 0x1FFB, step: 1 }, StepRange { lo: 0x2102, hi: 0x2102, step: 1 }, StepRange { lo: 0x2107, hi: 0x2107, step: 1 }, StepRange { lo: 0x210B, hi: 0x210D, step: 1 }, StepRange { lo: 0x2110, hi: 0x2112, step: 1 },
    StepRange { lo: 0x2115, hi: 0x2115, step: 1 }, StepRange { lo: 0x2119, hi: 0x211D, step: 1 }, StepRange { lo: 0x2124, hi: 0x2128, step: 2 }, StepRange { lo: 0x212A, hi: 0x212D, step: 1 }, StepRange { lo: 0x2130, hi: 0x2133, step: 1 },
    StepRange { lo: 0x213E, hi: 0x213F, step: 1 }, StepRange { lo: 0x2145, hi: 0x2145, step: 1 }, StepRange { lo: 0x2160, hi: 0x216F, step: 1 }, StepRange { lo: 0x2183, hi: 0x2183, step: 1 }, StepRange { lo: 0x24B6, hi: 0x24CF, step: 1 },
    StepRange { lo: 0x2C00, hi: 0x2C2E, step: 1 }, StepRange { lo: 0x2C60, hi: 0x2C60, step: 2 }, StepRange { lo: 0x2C62, hi: 0x2C64, step: 1 }, StepRange { lo: 0x2C67, hi: 0x2C6B, step: 2 }, StepRange { lo: 0x2C6D, hi: 0x2C70, step: 1 },
    StepRange { lo: 0x2C72, hi: 0x2C72, step: 1 }, StepRange { lo: 0x2C75, hi: 0x2C75, step: 1 }, StepRange { lo: 0x2C7E, hi: 0x2C80, step: 1 }, StepRange { lo: 0x2C82, hi: 0x2CE2, step: 2 }, StepRange { lo: 0x2CEB, hi: 0x2CED, step: 2 },
    StepRange { lo: 0x2CF2, hi: 0x2CF2, step: 1 }, StepRange { lo: 0xA640, hi: 0xA66C, step: 2 }, StepRange { lo: 0xA680, hi: 0xA69A, step: 2 }, StepRange { lo: 0xA722, hi: 0xA72E, step: 2 }, StepRange { lo: 0xA732, hi: 0xA76E, step: 2 },
    StepRange { lo: 0xA779, hi: 0xA77B, step: 2 }, StepRange { lo: 0xA77D, hi: 0xA77E, step: 1 }, StepRange { lo: 0xA780, hi: 0xA786, step: 2 }, StepRange { lo: 0xA78B, hi: 0xA78D, step: 2 }, StepRange { lo: 0xA790, hi: 0xA792, step: 2 },
    StepRange { lo: 0xA796, hi: 0xA7A8, step: 2 }, StepRange { lo: 0xA7AA, hi: 0xA7AE, step: 1 }, StepRange { lo: 0xA7B0, hi: 0xA7B4, step: 1 }, StepRange { lo: 0xA7B6, hi: 0xA7BE, step: 2 }, StepRange { lo: 0xA7C2, hi: 0xA7C2, step: 2 },
    StepRange { lo: 0xA7C4, hi: 0xA7C7, step: 1 }, StepRange { lo: 0xA7C9, hi: 0xA7C9, step: 1 }, StepRange { lo: 0xA7F5, hi: 0xA7F5, step: 1 }, StepRange { lo: 0xFF21, hi: 0xFF3A, step: 1 },
];

const LOWER_RANGES: &[StepRange] = &[
    StepRange { lo: 0x00AA, hi: 0x00AA, step: 1 }, StepRange { lo: 0x00B5, hi: 0x00B5, step: 1 }, StepRange { lo: 0x00BA, hi: 0x00BA, step: 1 }, StepRange { lo: 0x00DF, hi: 0x00F6, step: 1 }, StepRange { lo: 0x00F8, hi: 0x00FF, step: 1 },
    StepRange { lo: 0x0101, hi: 0x0135, step: 2 }, StepRange { lo: 0x0137, hi: 0x0138, step: 1 }, StepRange { lo: 0x013A, hi: 0x0146, step: 2 }, StepRange { lo: 0x0148, hi: 0x0149, step: 1 }, StepRange { lo: 0x014B, hi: 0x0177, step: 2 },
    StepRange { lo: 0x017A, hi: 0x017C, step: 2 }, StepRange { lo: 0x017E, hi: 0x0180, step: 1 }, StepRange { lo: 0x0183, hi: 0x0185, step: 2 }, StepRange { lo: 0x0188, hi: 0x0188, step: 1 }, StepRange { lo: 0x018C, hi: 0x018D, step: 1 },
    StepRange { lo: 0x0192, hi: 0x0192, step: 1 }, StepRange { lo: 0x0195, hi: 0x0195, step: 1 }, StepRange { lo: 0x0199, hi: 0x019B, step: 1 }, StepRange { lo: 0x019E, hi: 0x019E, step: 1 }, StepRange { lo: 0x01A1, hi: 0x01A5, step: 2 },
    StepRange { lo: 0x01A8, hi: 0x01A8, step: 2 }, StepRange { lo: 0x01AA, hi: 0x01AB, step: 1 }, StepRange { lo: 0x01AD, hi: 0x01AD, step: 1 }, StepRange { lo: 0x01B0, hi: 0x01B0, step: 1 }, StepRange { lo: 0x01B4, hi: 0x01B6, step: 2 },
    StepRange { lo: 0x01B9, hi: 0x01BA, step: 1 }, StepRange { lo: 0x01BD, hi: 0x01BF, step: 1 }, StepRange { lo: 0x01C6, hi: 0x01C6, step: 1 }, StepRange { lo: 0x01C9, hi: 0x01C9, step: 1 }, StepRange { lo: 0x01CC, hi: 0x01DA, step: 2 },
    StepRange { lo: 0x01DC, hi: 0x01DD, step: 1 }, StepRange { lo: 0x01DF, hi: 0x01ED, step: 2 }, StepRange { lo: 0x01EF, hi: 0x01F0, step: 1 }, StepRange { lo: 0x01F3, hi: 0x01F5, step: 2 }, StepRange { lo: 0x01F9, hi: 0x0231, step: 2 },
    StepRange { lo: 0x0233, hi: 0x0239, step: 1 }, StepRange { lo: 0x023C, hi: 0x023C, step: 1 }, StepRange { lo: 0x023F, hi: 0x0240, step: 1 }, StepRange { lo: 0x0242, hi: 0x0242, step: 1 }, StepRange { lo: 0x0247, hi: 0x024D, step: 2 },
    StepRange { lo: 0x024F, hi: 0x0293, step: 1 }, StepRange { lo: 0x0295, hi: 0x02B8, step: 1 }, StepRange { lo: 0x02C0, hi: 0x02C1, step: 1 }, StepRange { lo: 0x02E0, hi: 0x02E4, step: 1 }, StepRange { lo: 0x0345, hi: 0x0345, step: 1 },
    StepRange { lo: 0x0371, hi: 0x0373, step: 2 }, StepRange { lo: 0x0377, hi: 0x0377, step: 1 }, StepRange { lo: 0x037A, hi: 0x037D, step: 1 }, StepRange { lo: 0x0390, hi: 0x0390, step: 1 }, StepRange { lo: 0x03AC, hi: 0x03CE, step: 1 },
    StepRange { lo: 0x03D0, hi: 0x03D1, step: 1 }, StepRange { lo: 0x03D5, hi: 0x03D7, step: 1 }, StepRange { lo: 0x03D9, hi: 0x03ED, step: 2 }, StepRange { lo: 0x03EF, hi: 0x03F3, step: 1 }, StepRange { lo: 0x03F5, hi: 0x03F5, step: 1 },
    StepRange { lo: 0x03F8, hi: 0x03F8, step: 1 }, StepRange { lo: 0x03FB, hi: 0x03FC, step: 1 }, StepRange { lo: 0x0430, hi: 0x045F, step: 1 }, StepRange { lo: 0x0461, hi: 0x0481, step: 2 }, StepRange { lo: 0x048B, hi: 0x04BF, step: 2 },
    StepRange { lo: 0x04C2, hi: 0x04CC, step: 2 }, StepRange { lo: 0x04CE, hi: 0x04CF, step: 1 }, StepRange { lo: 0x04D1, hi: 0x052F, step: 2 }, StepRange { lo: 0x0560, hi: 0x0588, step: 1 }, StepRange { lo: 0x10D0, hi: 0x10FA, step: 1 },
    StepRange { lo: 0x10FD, hi: 0x10FF, step: 1 }, StepRange { lo: 0x13F8, hi: 0x13FD, step: 1 }, StepRange { lo: 0x1C80, hi: 0x1C88, step: 1 }, StepRange { lo: 0x1D00, hi: 0x1DBF, step: 1 }, StepRange { lo: 0x1E01, hi: 0x1E93, step: 2 },
    StepRange { lo: 0x1E95, hi: 0x1E9D, step: 1 }, StepRange { lo: 0x1E9F, hi: 0x1EFD, step: 2 }, StepRange { lo: 0x1EFF, hi: 0x1F07, step: 1 }, StepRange { lo: 0x1F10, hi: 0x1F15, step: 1 }, StepRange { lo: 0x1F20, hi: 0x1F27, step: 1 },
    StepRange { lo: 0x1F30, hi: 0x1F37, step: 1 }, StepRange { lo: 0x1F40, hi: 0x1F45, step: 1 }, StepRange { lo: 0x1F50, hi: 0x1F57, step: 1 }, StepRange { lo: 0x1F60, hi: 0x1F67, step: 1 }, StepRange { lo: 0x1F70, hi: 0x1F7D, step: 1 },
    StepRange { lo: 0x1F80, hi: 0x1F87, step: 1 }, StepRange { lo: 0x1F90, hi: 0x1F97, step: 1 }, StepRange { lo: 0x1FA0, hi: 0x1FA7, step: 1 }, StepRange { lo: 0x1FB0, hi: 0x1FB4, step: 1 }, StepRange { lo: 0x1FB6, hi: 0x1FB7, step: 1 },
    StepRange { lo: 0x1FBE, hi: 0x1FBE, step: 1 }, StepRange { lo: 0x1FC2, hi: 0x1FC4, step: 1 }, StepRange { lo: 0x1FC6, hi: 0x1FC7, step: 1 }, StepRange { lo: 0x1FD0, hi: 0x1FD3, step: 1 }, StepRange { lo: 0x1FD6, hi: 0x1FD7, step: 1 },
    StepRange { lo: 0x1FE0, hi: 0x1FE7, step: 1 }, StepRange { lo: 0x1FF2, hi: 0x1FF4, step: 1 }, StepRange { lo: 0x1FF6, hi: 0x1FF7, step: 1 }, StepRange { lo: 0x2071, hi: 0x2071, step: 1 }, StepRange { lo: 0x207F, hi: 0x207F, step: 1 },
    StepRange { lo: 0x2090, hi: 0x209C, step: 1 }, StepRange { lo: 0x210A, hi: 0x210A, step: 1 }, StepRange { lo: 0x210E, hi: 0x210F, step: 1 }, StepRange { lo: 0x2113, hi: 0x2113, step: 1 }, StepRange { lo: 0x212F, hi: 0x212F, step: 1 },
    StepRange { lo: 0x2134, hi: 0x2134, step: 1 }, StepRange { lo: 0x2139, hi: 0x2139, step: 1 }, StepRange { lo: 0x213C, hi: 0x213D, step: 1 }, StepRange { lo: 0x2146, hi: 0x2149, step: 1 }, StepRange { lo: 0x214E, hi: 0x214E, step: 1 },
    StepRange { lo: 0x2170, hi: 0x217F, step: 1 }, StepRange { lo: 0x2184, hi: 0x2184, step: 1 }, StepRange { lo: 0x24D0, hi: 0x24E9, step: 1 }, StepRange { lo: 0x2C30, hi: 0x2C5E, step: 1 }, StepRange { lo: 0x2C61, hi: 0x2C61, step: 1 },
    StepRange { lo: 0x2C65, hi: 0x2C66, step: 1 }, StepRange { lo: 0x2C68, hi: 0x2C6C, step: 2 }, StepRange { lo: 0x2C71, hi: 0x2C71, step: 2 }, StepRange { lo: 0x2C73, hi: 0x2C74, step: 1 }, StepRange { lo: 0x2C76, hi: 0x2C7D, step: 1 },
    StepRange { lo: 0x2C81, hi: 0x2CE1, step: 2 }, StepRange { lo: 0x2CE3, hi: 0x2CE4, step: 1 }, StepRange { lo: 0x2CEC, hi: 0x2CEE, step: 2 }, StepRange { lo: 0x2CF3, hi: 0x2CF3, step: 1 }, StepRange { lo: 0x2D00, hi: 0x2D25, step: 1 },
    StepRange { lo: 0x2D27, hi: 0x2D27, step: 1 }, StepRange { lo: 0x2D2D, hi: 0x2D2D, step: 1 }, StepRange { lo: 0xA641, hi: 0xA66D, step: 2 }, StepRange { lo: 0xA681, hi: 0xA699, step: 2 }, StepRange { lo: 0xA69B, hi: 0xA69D, step: 1 },
    StepRange { lo: 0xA723, hi: 0xA72D, step: 2 }, StepRange { lo: 0xA72F, hi: 0xA731, step: 1 }, StepRange { lo: 0xA733, hi: 0xA76D, step: 2 }, StepRange { lo: 0xA76F, hi: 0xA778, step: 1 }, StepRange { lo: 0xA77A, hi: 0xA77C, step: 2 },
    StepRange { lo: 0xA77F, hi: 0xA787, step: 2 }, StepRange { lo: 0xA78C, hi: 0xA78E, step: 2 }, StepRange { lo: 0xA791, hi: 0xA791, step: 2 }, StepRange { lo: 0xA793, hi: 0xA795, step: 1 }, StepRange { lo: 0xA797, hi: 0xA7A9, step: 2 },
    StepRange { lo: 0xA7AF, hi: 0xA7AF, step: 1 }, StepRange { lo: 0xA7B5, hi: 0xA7BF, step: 2 }, StepRange { lo: 0xA7C3, hi: 0xA7C3, step: 1 }, StepRange { lo: 0xA7C8, hi: 0xA7CA, step: 2 }, StepRange { lo: 0xA7F6, hi: 0xA7F6, step: 2 },
    StepRange { lo: 0xA7F8, hi: 0xA7FA, step: 1 }, StepRange { lo: 0xAB30, hi: 0xAB5A, step: 1 }, StepRange { lo: 0xAB5C, hi: 0xAB68, step: 1 }, StepRange { lo: 0xAB70, hi: 0xABBF, step: 1 }, StepRange { lo: 0xFB00, hi: 0xFB06, step: 1 },
    StepRange { lo: 0xFB13, hi: 0xFB17, step: 1 }, StepRange { lo: 0xFF41, hi: 0xFF5A, step: 1 },
];

const TO_LOWER_RUNS: &[LowerRun] = &[
    LowerRun { lo: 0x00C0, hi: 0x00D6, delta: 32, step: 1 }, LowerRun { lo: 0x00D8, hi: 0x00DE, delta: 32, step: 1 }, LowerRun { lo: 0x0100, hi: 0x012E, delta: 1, step: 2 }, LowerRun { lo: 0x0130, hi: 0x0130, delta: -199, step: 1 },
    LowerRun { lo: 0x0132, hi: 0x0136, delta: 1, step: 2 }, LowerRun { lo: 0x0139, hi: 0x0147, delta: 1, step: 2 }, LowerRun { lo: 0x014A, hi: 0x0176, delta: 1, step: 2 }, LowerRun { lo: 0x0178, hi: 0x0178, delta: -121, step: 1 },
    LowerRun { lo: 0x0179, hi: 0x017D, delta: 1, step: 2 }, LowerRun { lo: 0x0181, hi: 0x0181, delta: 210, step: 1 }, LowerRun { lo: 0x0182, hi: 0x0184, delta: 1, step: 2 }, LowerRun { lo: 0x0186, hi: 0x0186, delta: 206, step: 1 },
    LowerRun { lo: 0x0187, hi: 0x0187, delta: 1, step: 1 }, LowerRun { lo: 0x0189, hi: 0x018A, delta: 205, step: 1 }, LowerRun { lo: 0x018B, hi: 0x018B, delta: 1, step: 1 }, LowerRun { lo: 0x018E, hi: 0x018E, delta: 79, step: 1 },
    LowerRun { lo: 0x018F, hi: 0x018F, delta: 202, step: 1 }, LowerRun { lo: 0x0190, hi: 0x0190, delta: 203, step: 1 }, LowerRun { lo: 0x0191, hi: 0x0191, delta: 1, step: 1 }, LowerRun { lo: 0x0193, hi: 0x0193, delta: 205, step: 1 },
    LowerRun { lo: 0x0194, hi: 0x0194, delta: 207, step: 1 }, LowerRun { lo: 0x0196, hi: 0x0196, delta: 211, step: 1 }, LowerRun { lo: 0x0197, hi: 0x0197, delta: 209, step: 1 }, LowerRun { lo: 0x0198, hi: 0x0198, delta: 1, step: 1 },
    LowerRun { lo: 0x019C, hi: 0x019C, delta: 211, step: 1 }, LowerRun { lo: 0x019D, hi: 0x019D, delta: 213, step: 1 }, LowerRun { lo: 0x019F, hi: 0x019F, delta: 214, step: 1 }, LowerRun { lo: 0x01A0, hi: 0x01A4, delta: 1, step: 2 },
    LowerRun { lo: 0x01A6, hi: 0x01A6, delta: 218, step: 1 }, LowerRun { lo: 0x01A7, hi: 0x01A7, delta: 1, step: 1 }, LowerRun { lo: 0x01A9, hi: 0x01A9, delta: 218, step: 1 }, LowerRun { lo: 0x01AC, hi: 0x01AC, delta: 1, step: 1 },
    LowerRun { lo: 0x01AE, hi: 0x01AE, delta: 218, step: 1 }, LowerRun { lo: 0x01AF, hi: 0x01AF, delta: 1, step: 1 }, LowerRun { lo: 0x01B1, hi: 0x01B2, delta: 217, step: 1 }, LowerRun { lo: 0x01B3, hi: 0x01B5, delta: 1, step: 2 },
    LowerRun { lo: 0x01B7, hi: 0x01B7, delta: 219, step: 1 }, LowerRun { lo: 0x01B8, hi: 0x01B8, delta: 1, step: 1 }, LowerRun { lo: 0x01BC, hi: 0x01BC, delta: 1, step: 1 }, LowerRun { lo: 0x01C4, hi: 0x01C4, delta: 2, step: 1 },
    LowerRun { lo: 0x01C5, hi: 0x01C5, delta: 1, step: 1 }, LowerRun { lo: 0x01C7, hi: 0x01C7, delta: 2, step: 1 }, LowerRun { lo: 0x01C8, hi: 0x01C8, delta: 1, step: 1 }, LowerRun { lo: 0x01CA, hi: 0x01CA, delta: 2, step: 1 },
    LowerRun { lo: 0x01CB, hi: 0x01DB, delta: 1, step: 2 }, LowerRun { lo: 0x01DE, hi: 0x01EE, delta: 1, step: 2 }, LowerRun { lo: 0x01F1, hi: 0x01F1, delta: 2, step: 1 }, LowerRun { lo: 0x01F2, hi: 0x01F4, delta: 1, step: 2 },
    LowerRun { lo: 0x01F6, hi: 0x01F6, delta: -97, step: 1 }, LowerRun { lo: 0x01F7, hi: 0x01F7, delta: -56, step: 1 }, LowerRun { lo: 0x01F8, hi: 0x021E, delta: 1, step: 2 }, LowerRun { lo: 0x0220, hi: 0x0220, delta: -130, step: 1 },
    LowerRun { lo: 0x0222, hi: 0x0232, delta: 1, step: 2 }, LowerRun { lo: 0x023A, hi: 0x023A, delta: 10795, step: 1 }, LowerRun { lo: 0x023B, hi: 0x023B, delta: 1, step: 1 }, LowerRun { lo: 0x023D, hi: 0x023D, delta: -163, step: 1 },
    LowerRun { lo: 0x023E, hi: 0x023E, delta: 10792, step: 1 }, LowerRun { lo: 0x0241, hi: 0x0241, delta: 1, step: 1 }, LowerRun { lo: 0x0243, hi: 0x0243, delta: -195, step: 1 }, LowerRun { lo: 0x0244, hi: 0x0244, delta: 69, step: 1 },
    LowerRun { lo: 0x0245, hi: 0x0245, delta: 71, step: 1 }, LowerRun { lo: 0x0246, hi: 0x024E, delta: 1, step: 2 }, LowerRun { lo: 0x0370, hi: 0x0372, delta: 1, step: 2 }, LowerRun { lo: 0x0376, hi: 0x0376, delta: 1, step: 1 },
    LowerRun { lo: 0x037F, hi: 0x037F, delta: 116, step: 1 }, LowerRun { lo: 0x0386, hi: 0x0386, delta: 38, step: 1 }, LowerRun { lo: 0x0388, hi: 0x038A, delta: 37, step: 1 }, LowerRun { lo: 0x038C, hi: 0x038C, delta: 64, step: 1 },
    LowerRun { lo: 0x038E, hi: 0x038F, delta: 63, step: 1 }, LowerRun { lo: 0x0391, hi: 0x03A1, delta: 32, step: 1 }, LowerRun { lo: 0x03A3, hi: 0x03AB, delta: 32, step: 1 }, LowerRun { lo: 0x03CF, hi: 0x03CF, delta: 8, step: 1 },
    LowerRun { lo: 0x03D8, hi: 0x03EE, delta: 1, step: 2 }, LowerRun { lo: 0x03F4, hi: 0x03F4, delta: -60, step: 1 }, LowerRun { lo: 0x03F7, hi: 0x03F7, delta: 1, step: 1 }, LowerRun { lo: 0x03F9, hi: 0x03F9, delta: -7, step: 1 },
    LowerRun { lo: 0x03FA, hi: 0x03FA, delta: 1, step: 1 }, LowerRun { lo: 0x03FD, hi: 0x03FF, delta: -130, step: 1 }, LowerRun { lo: 0x0400, hi: 0x040F, delta: 80, step: 1 }, LowerRun { lo: 0x0410, hi: 0x042F, delta: 32, step: 1 },
    LowerRun { lo: 0x0460, hi: 0x0480, delta: 1, step: 2 }, LowerRun { lo: 0x048A, hi: 0x04BE, delta: 1, step: 2 }, LowerRun { lo: 0x04C0, hi: 0x04C0, delta: 15, step: 1 }, LowerRun { lo: 0x04C1, hi: 0x04CD, delta: 1, step: 2 },
    LowerRun { lo: 0x04D0, hi: 0x052E, delta: 1, step: 2 }, LowerRun { lo: 0x0531, hi: 0x0556, delta: 48, step: 1 }, LowerRun { lo: 0x10A0, hi: 0x10C5, delta: 7264, step: 1 }, LowerRun { lo: 0x10C7, hi: 0x10C7, delta: 7264, step: 1 },
    LowerRun { lo: 0x10CD, hi: 0x10CD, delta: 7264, step: 1 }, LowerRun { lo: 0x13A0, hi: 0x13EF, delta: 38864, step: 1 }, LowerRun { lo: 0x13F0, hi: 0x13F5, delta: 8, step: 1 }, LowerRun { lo: 0x1C90, hi: 0x1CBA, delta: -3008, step: 1 },
    LowerRun { lo: 0x1CBD, hi: 0x1CBF, delta: -3008, step: 1 }, LowerRun { lo: 0x1E00, hi: 0x1E94, delta: 1, step: 2 }, LowerRun { lo: 0x1E9E, hi: 0x1E9E, delta: -7615, step: 1 }, LowerRun { lo: 0x1EA0, hi: 0x1EFE, delta: 1, step: 2 },
    LowerRun { lo: 0x1F08, hi: 0x1F0F, delta: -8, step: 1 }, LowerRun { lo: 0x1F18, hi: 0x1F1D, delta: -8, step: 1 }, LowerRun { lo: 0x1F28, hi: 0x1F2F, delta: -8, step: 1 }, LowerRun { lo: 0x1F38, hi: 0x1F3F, delta: -8, step: 1 },
    LowerRun { lo: 0x1F48, hi: 0x1F4D, delta: -8, step: 1 }, LowerRun { lo: 0x1F59, hi: 0x1F5F, delta: -8, step: 2 }, LowerRun { lo: 0x1F68, hi: 0x1F6F, delta: -8, step: 1 }, LowerRun { lo: 0x1F88, hi: 0x1F8F, delta: -8, step: 1 },
    LowerRun { lo: 0x1F98, hi: 0x1F9F, delta: -8, step: 1 }, LowerRun { lo: 0x1FA8, hi: 0x1FAF, delta: -8, step: 1 }, LowerRun { lo: 0x1FB8, hi: 0x1FB9, delta: -8, step: 1 }, LowerRun { lo: 0x1FBA, hi: 0x1FBB, delta: -74, step: 1 },
    LowerRun { lo: 0x1FBC, hi: 0x1FBC, delta: -9, step: 1 }, LowerRun { lo: 0x1FC8, hi: 0x1FCB, delta: -86, step: 1 }, LowerRun { lo: 0x1FCC, hi: 0x1FCC, delta: -9, step: 1 }, LowerRun { lo: 0x1FD8, hi: 0x1FD9, delta: -8, step: 1 },
    LowerRun { lo: 0x1FDA, hi: 0x1FDB, delta: -100, step: 1 }, LowerRun { lo: 0x1FE8, hi: 0x1FE9, delta: -8, step: 1 }, LowerRun { lo: 0x1FEA, hi: 0x1FEB, delta: -112, step: 1 }, LowerRun { lo: 0x1FEC, hi: 0x1FEC, delta: -7, step: 1 },
    LowerRun { lo: 0x1FF8, hi: 0x1FF9, delta: -128, step: 1 }, LowerRun { lo: 0x1FFA, hi: 0x1FFB, delta: -126, step: 1 }, LowerRun { lo: 0x1FFC, hi: 0x1FFC, delta: -9, step: 1 }, LowerRun { lo: 0x2126, hi: 0x2126, delta: -7517, step: 1 },
    LowerRun { lo: 0x212A, hi: 0x212A, delta: -8383, step: 1 }, LowerRun { lo: 0x212B, hi: 0x212B, delta: -8262, step: 1 }, LowerRun { lo: 0x2132, hi: 0x2132, delta: 28, step: 1 }, LowerRun { lo: 0x2160, hi: 0x216F, delta: 16, step: 1 },
    LowerRun { lo: 0x2183, hi: 0x2183, delta: 1, step: 1 }, LowerRun { lo: 0x24B6, hi: 0x24CF, delta: 26, step: 1 }, LowerRun { lo: 0x2C00, hi: 0x2C2E, delta: 48, step: 1 }, LowerRun { lo: 0x2C60, hi: 0x2C60, delta: 1, step: 1 },
    LowerRun { lo: 0x2C62, hi: 0x2C62, delta: -10743, step: 1 }, LowerRun { lo: 0x2C63, hi: 0x2C63, delta: -3814, step: 1 }, LowerRun { lo: 0x2C64, hi: 0x2C64, delta: -10727, step: 1 }, LowerRun { lo: 0x2C67, hi: 0x2C6B, delta: 1, step: 2 },
    LowerRun { lo: 0x2C6D, hi: 0x2C6D, delta: -10780, step: 1 }, LowerRun { lo: 0x2C6E, hi: 0x2C6E, delta: -10749, step: 1 }, LowerRun { lo: 0x2C6F, hi: 0x2C6F, delta: -10783, step: 1 }, LowerRun { lo: 0x2C70, hi: 0x2C70, delta: -10782, step: 1 },
    LowerRun { lo: 0x2C72, hi: 0x2C72, delta: 1, step: 1 }, LowerRun { lo: 0x2C75, hi: 0x2C75, delta: 1, step: 1 }, LowerRun { lo: 0x2C7E, hi: 0x2C7F, delta: -10815, step: 1 }, LowerRun { lo: 0x2C80, hi: 0x2CE2, delta: 1, step: 2 },
    LowerRun { lo: 0x2CEB, hi: 0x2CED, delta: 1, step: 2 }, LowerRun { lo: 0x2CF2, hi: 0x2CF2, delta: 1, step: 1 }, LowerRun { lo: 0xA640, hi: 0xA66C, delta: 1, step: 2 }, LowerRun { lo: 0xA680, hi: 0xA69A, delta: 1, step: 2 },
    LowerRun { lo: 0xA722, hi: 0xA72E, delta: 1, step: 2 }, LowerRun { lo: 0xA732, hi: 0xA76E, delta: 1, step: 2 }, LowerRun { lo: 0xA779, hi: 0xA77B, delta: 1, step: 2 }, LowerRun { lo: 0xA77D, hi: 0xA77D, delta: -35332, step: 1 },
    LowerRun { lo: 0xA77E, hi: 0xA786, delta: 1, step: 2 }, LowerRun { lo: 0xA78B, hi: 0xA78B, delta: 1, step: 1 }, LowerRun { lo: 0xA78D, hi: 0xA78D, delta: -42280, step: 1 }, LowerRun { lo: 0xA790, hi: 0xA792, delta: 1, step: 2 },
    LowerRun { lo: 0xA796, hi: 0xA7A8, delta: 1, step: 2 }, LowerRun { lo: 0xA7AA, hi: 0xA7AA, delta: -42308, step: 1 }, LowerRun { lo: 0xA7AB, hi: 0xA7AB, delta: -42319, step: 1 }, LowerRun { lo: 0xA7AC, hi: 0xA7AC, delta: -42315, step: 1 },
    LowerRun { lo: 0xA7AD, hi: 0xA7AD, delta: -42305, step: 1 }, LowerRun { lo: 0xA7AE, hi: 0xA7AE, delta: -42308, step: 1 }, LowerRun { lo: 0xA7B0, hi: 0xA7B0, delta: -42258, step: 1 }, LowerRun { lo: 0xA7B1, hi: 0xA7B1, delta: -42282, step: 1 },
    LowerRun { lo: 0xA7B2, hi: 0xA7B2, delta: -42261, step: 1 }, LowerRun { lo: 0xA7B3, hi: 0xA7B3, delta: 928, step: 1 }, LowerRun { lo: 0xA7B4, hi: 0xA7BE, delta: 1, step: 2 }, LowerRun { lo: 0xA7C2, hi: 0xA7C2, delta: 1, step: 1 },
    LowerRun { lo: 0xA7C4, hi: 0xA7C4, delta: -48, step: 1 }, LowerRun { lo: 0xA7C5, hi: 0xA7C5, delta: -42307, step: 1 }, LowerRun { lo: 0xA7C6, hi: 0xA7C6, delta: -35384, step: 1 }, LowerRun { lo: 0xA7C7, hi: 0xA7C9, delta: 1, step: 2 },
    LowerRun { lo: 0xA7F5, hi: 0xA7F5, delta: 1, step: 1 }, LowerRun { lo: 0xFF21, hi: 0xFF3A, delta: 32, step: 1 },
];

fn in_ranges(table: &[Range], cp: u16) -> bool {
    let mut lo = 0;
    let mut hi = table.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if cp < table[mid].lo {
            hi = mid;
        } else if cp > table[mid].hi {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    false
}

fn in_step_ranges(table: &[StepRange], cp: u16) -> bool {
    let mut lo = 0;
    let mut hi = table.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if cp < table[mid].lo {
            hi = mid;
        } else if cp > table[mid].hi {
            lo = mid + 1;
        } else {
            return table[mid].step == 1 || ((cp - table[mid].lo) & 1) == 0;
        }
    }
    false
}

#[inline]
pub fn is_letter_non_ascii(cp: u32) -> bool {
    cp <= 0xFFFF && in_ranges(LETTER_RANGES, cp as u16)
}

#[inline]
pub fn is_digit_non_ascii(cp: u32) -> bool {
    cp <= 0xFFFF && in_ranges(DIGIT_RANGES, cp as u16)
}

#[inline]
pub fn is_upper_non_ascii(cp: u32) -> bool {
    cp <= 0xFFFF && in_step_ranges(UPPER_RANGES, cp as u16)
}

#[inline]
pub fn is_lower_non_ascii(cp: u32) -> bool {
    cp <= 0xFFFF && in_step_ranges(LOWER_RANGES, cp as u16)
}

pub fn to_lower_non_ascii(cp: u32) -> u32 {
    if cp > 0xFFFF {
        return cp;
    }
    let c = cp as u16;
    let mut lo = 0;
    let mut hi = TO_LOWER_RUNS.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if c < TO_LOWER_RUNS[mid].lo {
            hi = mid;
        } else if c > TO_LOWER_RUNS[mid].hi {
            lo = mid + 1;
        } else {
            if TO_LOWER_RUNS[mid].step == 2 && ((c - TO_LOWER_RUNS[mid].lo) & 1) != 0 {
                return cp;
            }
            return (i32::from(c) + TO_LOWER_RUNS[mid].delta) as u32;
        }
    }
    cp
}

#[inline]
pub fn is_letter(cp: u32) -> bool {
    if cp < 0x80 {
        (cp >= b'A' as u32 && cp <= b'Z' as u32) || (cp >= b'a' as u32 && cp <= b'z' as u32)
    } else {
        is_letter_non_ascii(cp)
    }
}

#[inline]
pub fn is_digit(cp: u32) -> bool {
    if cp < 0x80 {
        cp >= b'0' as u32 && cp <= b'9' as u32
    } else {
        is_digit_non_ascii(cp)
    }
}

#[inline]
pub fn is_letter_or_digit(cp: u32) -> bool {
    if cp < 0x80 {
        (cp >= b'A' as u32 && cp <= b'Z' as u32)
            || (cp >= b'a' as u32 && cp <= b'z' as u32)
            || (cp >= b'0' as u32 && cp <= b'9' as u32)
    } else {
        cp <= 0xFFFF && (is_letter_non_ascii(cp) || is_digit_non_ascii(cp))
    }
}

#[inline]
pub fn is_upper_case(cp: u32) -> bool {
    if cp < 0x80 {
        cp >= b'A' as u32 && cp <= b'Z' as u32
    } else {
        is_upper_non_ascii(cp)
    }
}

#[inline]
pub fn is_lower_case(cp: u32) -> bool {
    if cp < 0x80 {
        cp >= b'a' as u32 && cp <= b'z' as u32
    } else {
        is_lower_non_ascii(cp)
    }
}

#[inline]
pub fn to_lower_char(cp: u32) -> u32 {
    if cp < 0x80 {
        if cp >= b'A' as u32 && cp <= b'Z' as u32 {
            cp + 32
        } else {
            cp
        }
    } else {
        to_lower_non_ascii(cp)
    }
}

/// Unicode Z* (Space_Separator, Line_Separator, Paragraph_Separator).
#[inline]
pub fn is_unicode_z(cp: u32) -> bool {
    if cp == 0x20 {
        return true;
    }
    if cp < 0xA0 {
        return false;
    }
    cp == 0x00A0
        || cp == 0x1680
        || (0x2000..=0x200A).contains(&cp)
        || cp == 0x2028
        || cp == 0x2029
        || cp == 0x202F
        || cp == 0x205F
        || cp == 0x3000
}

/// Kotlin `Char.isWhitespace()`.
#[inline]
pub fn is_whitespace(cp: u32) -> bool {
    if cp <= 0x20 {
        cp == 0x20 || (0x09..=0x0D).contains(&cp) || (0x1C..=0x1F).contains(&cp)
    } else {
        is_unicode_z(cp)
    }
}

/// Android `Regex("\\s+")`: `[\t\n\f\r]` and Unicode Z*.
#[inline]
pub fn is_regex_space(cp: u32) -> bool {
    if cp <= 0x20 {
        cp == 0x20 || cp == b'\t' as u32 || cp == b'\n' as u32 || cp == 0x0C || cp == b'\r' as u32
    } else {
        is_unicode_z(cp)
    }
}

pub fn trim_bytes(s: &[u8]) -> &[u8] {
    let mut start = 0;
    while start < s.len() {
        let c = decode_utf8(s, start);
        if !c.valid || !is_whitespace(c.cp) {
            break;
        }
        start += c.len;
    }
    let mut end = s.len();
    while end > start {
        let last = s[end - 1];
        if last < 0x80 {
            if !is_whitespace(u32::from(last)) {
                break;
            }
            end -= 1;
            continue;
        }
        let mut p = end - 1;
        let mut steps = 0;
        while p > start && steps < 3 && (s[p] & 0xC0) == 0x80 {
            p -= 1;
            steps += 1;
        }
        let c = decode_utf8(s, p);
        if !c.valid || p + c.len != end || !is_whitespace(c.cp) {
            break;
        }
        end = p;
    }
    &s[start..end]
}

pub fn trim(s: &str) -> &str {
    // SAFETY: `trim_bytes` only strips valid UTF-8 whitespace characters at boundaries.
    unsafe { std::str::from_utf8_unchecked(trim_bytes(s.as_bytes())) }
}

pub fn to_lower_bytes(s: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    let mut prev_cased = false;
    let mut i = 0;
    while i < s.len() {
        let c = decode_utf8(s, i);
        if !c.valid {
            out.push(s[i]);
            prev_cased = false;
            i += 1;
            continue;
        }
        if c.cp == 0x0130 {
            // Latin capital I with dot above -> i + combining dot above (Locale.ROOT).
            out.push(b'i');
            append_utf8(&mut out, 0x0307);
            prev_cased = true;
        } else if c.cp == 0x03A3 && prev_cased {
            // Greek final sigma when preceded by a cased letter and not followed by one.
            let mut next_cased = false;
            let j = i + c.len;
            if j < s.len() {
                let n = decode_utf8(s, j);
                next_cased = n.valid && (is_upper_case(n.cp) || is_lower_case(n.cp));
            }
            append_utf8(&mut out, if next_cased { 0x03C3 } else { 0x03C2 });
            prev_cased = true;
        } else {
            let lc = to_lower_char(c.cp);
            if lc == c.cp {
                out.extend_from_slice(&s[i..i + c.len]);
            } else {
                append_utf8(&mut out, lc);
            }
            prev_cased = is_upper_case(c.cp) || is_lower_case(c.cp);
        }
        i += c.len;
    }
    out
}

pub fn to_lower_string(s: &str) -> String {
    // SAFETY: valid UTF-8 in + valid UTF-8 replacements -> valid UTF-8 out.
    unsafe { String::from_utf8_unchecked(to_lower_bytes(s.as_bytes())) }
}
