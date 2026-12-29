use crate::audio::chunker::SAMPLE_RATE;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WavInfo {
    pub data_offset: usize,
    pub sample_count: usize,
    pub bits: i32,
}

/// Clamps to `[-1, 1]` and truncates toward zero (NaN -> 0), matching Roar's C++/Kotlin conversion.
#[inline]
pub fn float_to_pcm16(x: f32) -> i16 {
    if x.is_nan() {
        return 0;
    }
    let clamped = x.clamp(-1.0, 1.0);
    let v = (clamped * 32767.0) as i32;
    v.clamp(-32768, 32767) as i16
}

#[inline]
fn read_u16_le(p: &[u8]) -> u16 {
    u16::from_le_bytes([p[0], p[1]])
}

#[inline]
fn read_i16_le(p: &[u8]) -> i16 {
    i16::from_le_bytes([p[0], p[1]])
}

#[inline]
fn read_u32_le(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

#[inline]
fn read_i32_le(p: &[u8]) -> i32 {
    i32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

fn format_tag(p: &[u8]) -> String {
    let mut out = String::with_capacity(4);
    for &b in &p[..4] {
        if b < 0x80 {
            out.push(b as char);
        } else {
            out.push('\u{FFFD}');
        }
    }
    out
}

pub fn parse_wav(bytes: &[u8]) -> Result<WavInfo, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("Not a WAV file".to_string());
    }

    let size = bytes.len();
    let mut at: usize = 12;
    let mut format: i32 = -1;
    let mut channels: i32 = 0;
    let mut rate: i32 = 0;
    let mut bits: i32 = 0;

    while at <= size && size - at >= 8 {
        let id = &bytes[at..at + 4];
        let chunk_size = read_u32_le(&bytes[at + 4..at + 8]);
        let body = at + 8;
        let available = size - body;
        if (chunk_size as u64) > (available as u64) {
            return Err(format!(
                "Truncated WAV chunk '{}' ({chunk_size} bytes, {available} available)",
                format_tag(id)
            ));
        }

        if id == b"fmt " {
            if chunk_size < 16 {
                return Err(format!("WAV fmt chunk too short ({chunk_size} bytes)"));
            }
            format = i32::from(read_u16_le(&bytes[body..body + 2]));
            channels = i32::from(read_i16_le(&bytes[body + 2..body + 4]));
            rate = read_i32_le(&bytes[body + 4..body + 8]);
            bits = i32::from(read_i16_le(&bytes[body + 14..body + 16]));
            // WAVE_FORMAT_EXTENSIBLE: real format is the subformat GUID's first two bytes.
            if format == 0xFFFE && chunk_size >= 26 {
                format = i32::from(read_u16_le(&bytes[body + 24..body + 26]));
            }
        } else if id == b"data" {
            if !((format == 1 && bits == 16) || (format == 3 && bits == 32)) {
                return Err(format!(
                    "WAV must be 16-bit PCM or 32-bit float, not format {format}/{bits}-bit"
                ));
            }
            if !(channels == 1 && rate == SAMPLE_RATE) {
                return Err(format!(
                    "WAV must be 16 kHz mono, not {rate} Hz with {channels} channels"
                ));
            }
            return Ok(WavInfo {
                data_offset: body,
                bits,
                sample_count: (chunk_size as usize) / ((bits / 8) as usize),
            });
        }

        let padded = (chunk_size as u64) + u64::from(chunk_size & 1);
        if padded > (available as u64) {
            break;
        }
        at = body + (padded as usize);
    }

    Err("WAV has no audio".to_string())
}

pub fn read_wav_samples(bytes: &[u8], info: &WavInfo, out: &mut [f32]) -> bool {
    if info.sample_count > out.len() {
        return false;
    }
    if info.sample_count == 0 {
        return true;
    }
    let sample_bytes = match info.bits {
        16 => 2usize,
        32 => 4usize,
        _ => return false,
    };
    let needed = match info.sample_count.checked_mul(sample_bytes) {
        Some(n) => n,
        None => return false,
    };
    let end = match info.data_offset.checked_add(needed) {
        Some(e) if e <= bytes.len() => e,
        _ => return false,
    };
    let src = &bytes[info.data_offset..end];
    match info.bits {
        16 => {
            for (i, dst) in out[..info.sample_count].iter_mut().enumerate() {
                let s = read_i16_le(&src[i * 2..i * 2 + 2]);
                *dst = (s as f32) / 32768.0;
            }
            true
        }
        32 => {
            for (i, dst) in out[..info.sample_count].iter_mut().enumerate() {
                let bits = read_u32_le(&src[i * 4..i * 4 + 4]);
                *dst = f32::from_bits(bits);
            }
            true
        }
        _ => false,
    }
}

pub fn read_wav_all(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let info = parse_wav(bytes)?;
    let mut out = vec![0.0f32; info.sample_count];
    if !read_wav_samples(bytes, &info, &mut out) {
        return Err("Failed to read WAV samples".to_string());
    }
    Ok(out)
}

pub fn wav_size_pcm16(count: usize) -> usize {
    const MAX_SAMPLES: u64 = (0xFFFF_FFFFu64 - 44) / 2;
    if (count as u64) > MAX_SAMPLES {
        return 0;
    }
    44 + count * 2
}

pub fn write_wav_pcm16(samples: &[f32], out: &mut [u8]) -> bool {
    let total = wav_size_pcm16(samples.len());
    if total == 0 || out.len() < total {
        return false;
    }
    let data_bytes = (samples.len() * 2) as u32;
    out[0..4].copy_from_slice(b"RIFF");
    out[4..8].copy_from_slice(&(36u32 + data_bytes).to_le_bytes());
    out[8..12].copy_from_slice(b"WAVE");
    out[12..16].copy_from_slice(b"fmt ");
    out[16..20].copy_from_slice(&16u32.to_le_bytes());
    out[20..22].copy_from_slice(&1u16.to_le_bytes());
    out[22..24].copy_from_slice(&1u16.to_le_bytes());
    out[24..28].copy_from_slice(&(SAMPLE_RATE as u32).to_le_bytes());
    out[28..32].copy_from_slice(&((SAMPLE_RATE * 2) as u32).to_le_bytes());
    out[32..34].copy_from_slice(&2u16.to_le_bytes());
    out[34..36].copy_from_slice(&16u16.to_le_bytes());
    out[36..40].copy_from_slice(b"data");
    out[40..44].copy_from_slice(&data_bytes.to_le_bytes());

    let dst = &mut out[44..total];
    for (i, &sample) in samples.iter().enumerate() {
        let s = float_to_pcm16(sample);
        dst[i * 2..i * 2 + 2].copy_from_slice(&s.to_le_bytes());
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wav(format: u16, bits: u16, rate: u32, channels: u16, samples: &[u8]) -> Vec<u8> {
        let mut b = Vec::with_capacity(44 + samples.len());
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36u32 + samples.len() as u32).to_le_bytes());
        b.extend_from_slice(b"WAVE");
        b.extend_from_slice(b"fmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&format.to_le_bytes());
        b.extend_from_slice(&channels.to_le_bytes());
        b.extend_from_slice(&rate.to_le_bytes());
        b.extend_from_slice(&(rate * u32::from(channels) * u32::from(bits) / 8).to_le_bytes());
        b.extend_from_slice(&(channels * bits / 8).to_le_bytes());
        b.extend_from_slice(&bits.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&(samples.len() as u32).to_le_bytes());
        b.extend_from_slice(samples);
        b
    }

    #[test]
    fn reads_a_16k_mono_wav() {
        let mut pcm = Vec::new();
        pcm.extend_from_slice(&16384i16.to_le_bytes());
        pcm.extend_from_slice(&(-32768i16).to_le_bytes());
        let w1 = make_wav(1, 16, 16000, 1, &pcm);

        let info1 = parse_wav(&w1).unwrap();
        assert_eq!(info1.sample_count, 2);
        let mut out1 = [0.0f32; 2];
        assert!(read_wav_samples(&w1, &info1, &mut out1));
        assert_eq!(out1[0], 0.5);
        assert_eq!(out1[1], -1.0);
        assert_eq!(read_wav_all(&w1).unwrap(), vec![0.5, -1.0]);

        let flt = 0.25f32.to_le_bytes();
        let w2 = make_wav(3, 32, 16000, 1, &flt);
        let info2 = parse_wav(&w2).unwrap();
        assert_eq!(info2.sample_count, 1);
        let mut out2 = [0.0f32; 1];
        assert!(read_wav_samples(&w2, &info2, &mut out2));
        assert_eq!(out2[0], 0.25);
    }

    #[test]
    fn refuses_bad_wavs_with_exact_messages() {
        assert_eq!(parse_wav(b"HELLO").unwrap_err(), "Not a WAV file");

        let bad_rate = make_wav(1, 16, 44100, 1, &[0, 0, 0, 0]);
        assert_eq!(
            parse_wav(&bad_rate).unwrap_err(),
            "WAV must be 16 kHz mono, not 44100 Hz with 1 channels"
        );

        let bad_ch = make_wav(1, 16, 16000, 2, &[0, 0, 0, 0]);
        assert_eq!(
            parse_wav(&bad_ch).unwrap_err(),
            "WAV must be 16 kHz mono, not 16000 Hz with 2 channels"
        );

        let bad_fmt = make_wav(6, 8, 16000, 1, &[0, 0, 0, 0]);
        assert_eq!(
            parse_wav(&bad_fmt).unwrap_err(),
            "WAV must be 16-bit PCM or 32-bit float, not format 6/8-bit"
        );

        let mut overflow = Vec::new();
        overflow.extend_from_slice(b"RIFF");
        overflow.extend_from_slice(&16u32.to_le_bytes());
        overflow.extend_from_slice(b"WAVE");
        overflow.extend_from_slice(b"JUNK");
        overflow.extend_from_slice(&0xFFFF_FFF8u32.to_le_bytes());
        overflow.resize(24, 0);
        assert_eq!(
            parse_wav(&overflow).unwrap_err(),
            "Truncated WAV chunk 'JUNK' (4294967288 bytes, 4 available)"
        );

        let mut short_fmt = Vec::new();
        short_fmt.extend_from_slice(b"RIFF");
        short_fmt.extend_from_slice(&20u32.to_le_bytes());
        short_fmt.extend_from_slice(b"WAVE");
        short_fmt.extend_from_slice(b"fmt ");
        short_fmt.extend_from_slice(&8u32.to_le_bytes());
        short_fmt.resize(28, 0);
        assert_eq!(
            parse_wav(&short_fmt).unwrap_err(),
            "WAV fmt chunk too short (8 bytes)"
        );

        let mut no_data = Vec::new();
        no_data.extend_from_slice(b"RIFF");
        no_data.extend_from_slice(&28u32.to_le_bytes());
        no_data.extend_from_slice(b"WAVE");
        no_data.extend_from_slice(b"fmt ");
        no_data.extend_from_slice(&16u32.to_le_bytes());
        no_data.resize(36, 0);
        assert_eq!(parse_wav(&no_data).unwrap_err(), "WAV has no audio");
    }

    #[test]
    fn extensible_format_and_odd_chunk_padding() {
        let mut b = Vec::new();
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(b"WAVE");
        // Odd-sized JUNK chunk (3 bytes + 1 pad byte)
        b.extend_from_slice(b"JUNK");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&[1, 2, 3, 0]);
        // WAVE_FORMAT_EXTENSIBLE (0xFFFE) with subformat 1 (PCM 16-bit)
        b.extend_from_slice(b"fmt ");
        b.extend_from_slice(&40u32.to_le_bytes());
        b.extend_from_slice(&0xFFFEu16.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&16000u32.to_le_bytes());
        b.extend_from_slice(&32000u32.to_le_bytes());
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&16u16.to_le_bytes());
        b.extend_from_slice(&22u16.to_le_bytes());
        b.extend_from_slice(&16u16.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes()); // subformat PCM
        b.extend_from_slice(&[0u8; 14]);
        b.extend_from_slice(b"data");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&8192i16.to_le_bytes());

        let info = parse_wav(&b).unwrap();
        assert_eq!(info.sample_count, 1);
        let mut out = [0.0f32; 1];
        assert!(read_wav_samples(&b, &info, &mut out));
        assert_eq!(out[0], 0.25);
    }

    #[test]
    fn encode_pcm16_round_trip_clamping_and_size_limit() {
        let input = [-2.0f32, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, f32::NAN];
        let sz = wav_size_pcm16(8);
        assert_eq!(sz, 44 + 16);
        let mut wav = vec![0u8; sz];
        assert!(write_wav_pcm16(&input, &mut wav));

        let out = read_wav_all(&wav).unwrap();
        assert_eq!(out[0], -32767.0 / 32768.0);
        assert_eq!(out[1], -32767.0 / 32768.0);
        assert_eq!(out[2], -16383.0 / 32768.0);
        assert_eq!(out[3], 0.0);
        assert_eq!(out[4], 16383.0 / 32768.0);
        assert_eq!(out[5], 32767.0 / 32768.0);
        assert_eq!(out[6], 32767.0 / 32768.0);
        assert_eq!(out[7], 0.0);

        assert_eq!(wav_size_pcm16(0), 44);
        assert_eq!(wav_size_pcm16(0xFFFF_FFFFusize), 0);
    }
}
