//! Full x86_64 PC host-simulation verification of `engine/dsp/roar_dsp/roar_dsp_skel.c`:
//! 1. All 8 Method 7 DSP kernel selftests via `HostSimTransport` vs `roar-cpu` / scalar references.
//! 2. Full Cohere Nano 11 s JFK end-to-end (encoder + one-shot Cross-KV + chunked K=12 decoder)
//!    compared layer-by-layer against Slice 1's 54-layer golden oracle (`cohere-nano-jfk`),
//!    plus PhraseBoost, cancellation, and clean `op_shutdown` / re-open.

#![cfg(all(unix, not(target_os = "android")))]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

static HOST_SIM_LOCK: Mutex<()> = Mutex::new(());

use roar_core::audio::read_wav_all;
use roar_core::cancel::CancelCheck;
use roar_core::gguf::quant::{dequantize_q8_0, f32_to_f16};
use roar_core::gguf::GgufFile;
use roar_core::text::PhraseBoost;
use roar_core::{
    BackendKind, Canceller, DetailCode, RunOptions, SpeechModel, VecLayerObserver,
};
use roar_hexagon::cohere_dsp::CohereDspModel;
use roar_hexagon::fastrpc::{as_bytes, as_bytes_mut, DspTransport};
use roar_hexagon::host_sim::HostSimTransport;
use roar_hexagon::pack::serialize_phrase_boost;
use roar_hexagon::wire::{
    RoarDspInitIn, RoarMatDesc, RoarSelftestIn, RoarSelftestOut, ROAR_DSP_MAGIC,
    ROAR_DSP_METHOD_SELFTEST, ROAR_DTYPE_Q8_0, ROAR_INIT_HMX_ENABLE, ROAR_SELFTEST_DW_CONV1D,
    ROAR_SELFTEST_HMX_BIDIR_ATTN, ROAR_SELFTEST_HMX_F16_GEMM, ROAR_SELFTEST_HMX_SWIGLU,
    ROAR_SELFTEST_PHRASE_BOOST, ROAR_SELFTEST_Q8_GEMV, ROAR_SELFTEST_RMS_NORM,
    ROAR_SELFTEST_UDMA_COPY,
};

const MODEL_REL: &str =
    "missions/roar-v02/hf-mirror/roar-models/cohere-transcribe-2.0-nano-Q8_0.gguf";
const JFK_REL: &str = "hmx-dev/tc/samples/jfk.wav";
const ORACLE_REL: &str = "missions/roar-rust-s1/oracle/cohere-nano-jfk";
const EXPECTED_JFK: &str =
    "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";

fn find_local_fixture(rel: &str) -> Option<PathBuf> {
    let mut dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    loop {
        let candidate = dir.join(".local").join(rel);
        if candidate.exists() {
            return Some(candidate);
        }
        dir = dir.parent()?;
    }
}

fn align_up(x: usize, a: usize) -> usize {
    (x + a - 1) & !(a - 1)
}

fn make_q8_planar_matrix(
    rows: usize,
    cols: usize,
    seed: u32,
    include_subnormal: bool,
) -> (Vec<u8>, Vec<u16>, usize, usize, Vec<f32>) {
    assert_eq!(cols % 32, 0);
    let row_stride = align_up(cols, 128);
    let sc_bytes = (cols / 32) * 2;
    let sc_stride = align_up(sc_bytes, 128);
    let mut qs = vec![0u8; rows * row_stride];
    let mut sc = vec![0u16; rows * (sc_stride / 2)];
    let mut f32_w = vec![0.0f32; rows * cols];

    let mut st = seed.max(1);
    let mut next_u32 = || {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        st
    };

    for r in 0..rows {
        let mut raw_q8 = Vec::with_capacity((cols / 32) * 34);
        for g in 0..(cols / 32) {
            let s_f32 = if include_subnormal && (r + g) % 5 < 2 {
                // ~40% subnormal scales < 2^-14
                2.0f32.powi(-17) * (1.0 + (next_u32() % 100) as f32 / 100.0)
            } else {
                0.002 + ((next_u32() % 1000) as f32 / 1000.0) * 0.02
            };
            let s_u16 = f32_to_f16(s_f32);
            sc[r * (sc_stride / 2) + g] = s_u16;
            raw_q8.extend_from_slice(&s_u16.to_le_bytes());
            for j in 0..32 {
                let q = if r == 0 && g == 0 && j == 0 {
                    -128i8
                } else {
                    ((next_u32() % 255) as i32 - 127) as i8
                };
                qs[r * row_stride + g * 32 + j] = q as u8;
                raw_q8.push(q as u8);
            }
        }
        dequantize_q8_0(&raw_q8, &mut f32_w[r * cols..(r + 1) * cols]).expect("dequantize_q8_0");
    }

    (qs, sc, row_stride, sc_stride, f32_w)
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        num += d * d;
        den += f64::from(y) * f64::from(y);
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

fn pearson_corr(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let n = a.len() as f64;
    let ma: f64 = a.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mb: f64 = b.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mut cov = 0.0f64;
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = f64::from(x) - ma;
        let dy = f64::from(y) - mb;
        cov += dx * dy;
        va += dx * dx;
        vb += dy * dy;
    }
    if va == 0.0 || vb == 0.0 {
        0.0
    } else {
        cov / (va.sqrt() * vb.sqrt())
    }
}

fn read_f32_bin(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn f32_slice_as_bytes_mut(s: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

fn u16_slice_as_bytes(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

#[test]
fn host_sim_method7_all_kernels() {
    let _guard = HOST_SIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let transport = HostSimTransport::open_default().expect("open HostSimTransport");
    let probe = transport.probe().expect("probe");
    assert_eq!(probe.magic, ROAR_DSP_MAGIC);
    assert_eq!(probe.hmx_compiled, 1);

    let init = transport
        .init_dsp(&RoarDspInitIn {
            req_threads: 4,
            req_vtcm_bytes: 8 * 1024 * 1024,
            udma_mode: 1,
            hmx_flags: ROAR_INIT_HMX_ENABLE,
            reserved: [0; 4],
        })
        .expect("init_dsp");
    assert_eq!(init.status, 0);
    assert_eq!(init.hmx_ok, 1);
    assert_eq!(init.udma_ok, 1);

    // 1. ROAR_SELFTEST_Q8_GEMV (including subnormal scales & -128 weights)
    {
        let (rows, cols) = (256usize, 512usize);
        let (qs, sc, rs, ss, wf) = make_q8_planar_matrix(rows, cols, 101, true);
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.031).sin()).collect();
        let bias: Vec<f32> = (0..rows).map(|i| (i as f32) * 0.005 - 0.5).collect();
        let mut y = vec![0.0f32; rows];

        let sin = RoarSelftestIn {
            op: ROAR_SELFTEST_Q8_GEMV,
            m: rows as u32,
            k: cols as u32,
            row_stride: rs as u32,
            sc_stride: ss as u32,
            aux_va: bias.as_ptr() as u64,
            ..Default::default()
        };
        let mut sout = RoarSelftestOut::default();
        transport
            .invoke(
                ROAR_DSP_METHOD_SELFTEST,
                &[as_bytes(&sin), &qs, u16_slice_as_bytes(&sc), f32_slice_as_bytes(&x)],
                &mut [as_bytes_mut(&mut sout), f32_slice_as_bytes_mut(&mut y)],
            )
            .expect("selftest q8_gemv");
        assert_eq!(sout.status, 0);

        let mut y_ref = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = f64::from(bias[r]);
            for c in 0..cols {
                acc += f64::from(wf[r * cols + c]) * f64::from(x[c]);
            }
            y_ref[r] = acc as f32;
        }
        let err = rel_l2(&y, &y_ref);
        assert!(err < 1e-2, "q8_gemv rel_l2={err}");
    }

    // 2. ROAR_SELFTEST_HMX_F16_GEMM (with 29,000 Layer-45 outlier + subnormal scales)
    {
        let (batch, n, k) = (64usize, 128usize, 256usize);
        let (qs, sc, rs, ss, wf) = make_q8_planar_matrix(n, k, 202, true);
        let mut x: Vec<f32> = (0..batch * k)
            .map(|i| ((i as f32) * 0.017).cos() * 0.8)
            .collect();
        x[17 * k + 5] = 29_000.0;
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01).collect();
        let mut y = vec![0.0f32; batch * n];

        let sin = RoarSelftestIn {
            op: ROAR_SELFTEST_HMX_F16_GEMM,
            m: batch as u32,
            n: n as u32,
            k: k as u32,
            row_stride: rs as u32,
            sc_stride: ss as u32,
            aux_va: bias.as_ptr() as u64,
            ..Default::default()
        };
        let mut sout = RoarSelftestOut::default();
        transport
            .invoke(
                ROAR_DSP_METHOD_SELFTEST,
                &[as_bytes(&sin), &qs, u16_slice_as_bytes(&sc), f32_slice_as_bytes(&x)],
                &mut [as_bytes_mut(&mut sout), f32_slice_as_bytes_mut(&mut y)],
            )
            .expect("selftest hmx_f16_gemm");
        assert_eq!(sout.status, 0);
        assert_eq!(sout.out_u32, 1);
        assert!(y.iter().all(|v| v.is_finite()));

        let mut y_ref = vec![0.0f32; batch * n];
        for b in 0..batch {
            for r in 0..n {
                let mut acc = f64::from(bias[r]);
                for c in 0..k {
                    acc += f64::from(x[b * k + c]) * f64::from(wf[r * k + c]);
                }
                y_ref[b * n + r] = acc as f32;
            }
        }
        let err = rel_l2(&y, &y_ref);
        assert!(err < 5e-3, "hmx_f16_gemm outlier rel_l2={err}");
    }

    // 3. ROAR_SELFTEST_HMX_SWIGLU
    {
        let (batch, d, d_ff) = (32usize, 128usize, 256usize);
        let (g_qs, g_sc, g_rs, g_ss, g_wf) = make_q8_planar_matrix(d_ff, d, 301, true);
        let (u_qs, u_sc, u_rs, u_ss, u_wf) = make_q8_planar_matrix(d_ff, d, 302, true);
        let (d_qs, d_sc, d_rs, d_ss, d_wf) = make_q8_planar_matrix(d, d_ff, 303, true);

        let mut slab = transport.alloc_slab(2 * 1024 * 1024).expect("alloc slab");
        let mut off = 0usize;
        let mut put = |bytes: &[u8]| -> u32 {
            off = align_up(off, 128);
            let start = off;
            slab.as_mut_slice()[start..start + bytes.len()].copy_from_slice(bytes);
            off += bytes.len();
            start as u32
        };
        let mats = [
            RoarMatDesc {
                slab_id: 0,
                qs_off: put(&g_qs),
                sc_off: put(u16_slice_as_bytes(&g_sc)),
                rows: d_ff as u32,
                cols: d as u32,
                row_stride: g_rs as u32,
                sc_stride: g_ss as u32,
                dtype: ROAR_DTYPE_Q8_0,
            },
            RoarMatDesc {
                slab_id: 0,
                qs_off: put(&u_qs),
                sc_off: put(u16_slice_as_bytes(&u_sc)),
                rows: d_ff as u32,
                cols: d as u32,
                row_stride: u_rs as u32,
                sc_stride: u_ss as u32,
                dtype: ROAR_DTYPE_Q8_0,
            },
            RoarMatDesc {
                slab_id: 0,
                qs_off: put(&d_qs),
                sc_off: put(u16_slice_as_bytes(&d_sc)),
                rows: d as u32,
                cols: d_ff as u32,
                row_stride: d_rs as u32,
                sc_stride: d_ss as u32,
                dtype: ROAR_DTYPE_Q8_0,
            },
        ];
        let slab_vas = [slab.dsp_va()];
        let x: Vec<f32> = (0..batch * d).map(|i| ((i as f32) * 0.023).sin()).collect();
        let mut y = vec![0.0f32; batch * d];
        let mut scratch = vec![0.0f32; 2 * batch * d_ff];

        let sin = RoarSelftestIn {
            op: ROAR_SELFTEST_HMX_SWIGLU,
            m: batch as u32,
            aux_u32: 1,
            aux_va: slab_vas.as_ptr() as u64,
            ..Default::default()
        };
        let mut sout = RoarSelftestOut::default();
        let mats_bytes = unsafe {
            std::slice::from_raw_parts(
                mats.as_ptr() as *const u8,
                std::mem::size_of_val(&mats),
            )
        };
        transport
            .invoke(
                ROAR_DSP_METHOD_SELFTEST,
                &[as_bytes(&sin), f32_slice_as_bytes(&x), mats_bytes],
                &mut [
                    as_bytes_mut(&mut sout),
                    f32_slice_as_bytes_mut(&mut y),
                    f32_slice_as_bytes_mut(&mut scratch),
                ],
            )
            .expect("selftest swiglu");
        assert_eq!(sout.status, 0);

        let mut y_ref = vec![0.0f32; batch * d];
        for b in 0..batch {
            let mut mid = vec![0.0f64; d_ff];
            for r in 0..d_ff {
                let mut g = 0.0f64;
                let mut u = 0.0f64;
                for c in 0..d {
                    let xv = f64::from(x[b * d + c]);
                    g += xv * f64::from(g_wf[r * d + c]);
                    u += xv * f64::from(u_wf[r * d + c]);
                }
                let sig = 1.0 / (1.0 + (-g).exp());
                mid[r] = (g * sig) * u;
            }
            for r in 0..d {
                let mut acc = 0.0f64;
                for c in 0..d_ff {
                    acc += mid[c] * f64::from(d_wf[r * d_ff + c]);
                }
                y_ref[b * d + r] = acc as f32;
            }
        }
        let err = rel_l2(&y, &y_ref);
        assert!(err < 5e-3, "hmx_swiglu rel_l2={err}");
    }

    // 4. ROAR_SELFTEST_HMX_BIDIR_ATTN
    {
        let (t, nh, hd) = (48usize, 4usize, 96usize);
        let q: Vec<f32> = (0..t * nh * hd).map(|i| ((i as f32) * 0.013).sin() * 0.5).collect();
        let k: Vec<f32> = (0..t * nh * hd).map(|i| ((i as f32) * 0.019).cos() * 0.5).collect();
        let v: Vec<f32> = (0..t * nh * hd).map(|i| ((i as f32) * 0.029).sin() * 0.7).collect();
        let mut y = vec![0.0f32; t * nh * hd];

        let sin = RoarSelftestIn {
            op: ROAR_SELFTEST_HMX_BIDIR_ATTN,
            m: t as u32,
            nh: nh as u32,
            hd: hd as u32,
            ..Default::default()
        };
        let mut sout = RoarSelftestOut::default();
        transport
            .invoke(
                ROAR_DSP_METHOD_SELFTEST,
                &[
                    as_bytes(&sin),
                    f32_slice_as_bytes(&q),
                    f32_slice_as_bytes(&k),
                    f32_slice_as_bytes(&v),
                ],
                &mut [as_bytes_mut(&mut sout), f32_slice_as_bytes_mut(&mut y)],
            )
            .expect("selftest bidir_attn");
        assert_eq!(sout.status, 0);

        let mut y_ref = vec![0.0f32; t * nh * hd];
        let pool = roar_cpu::pool::CpuPool::new(2);
        roar_cpu::kernels::encoder_mha(&pool, &q, &k, &v, t, t, nh, hd, &mut y_ref);
        let max_abs = y
            .iter()
            .zip(y_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs < 5e-3, "bidir_attn max_abs={max_abs}");
    }

    // 5. ROAR_SELFTEST_DW_CONV1D + ROAR_SELFTEST_RMS_NORM
    {
        let (t, c, k) = (25usize, 64usize, 9usize);
        let x: Vec<f32> = (0..t * c).map(|i| ((i as f32) * 0.07).sin()).collect();
        let dw_w: Vec<f32> = (0..c * k).map(|i| ((i as f32) * 0.11).cos() * 0.2).collect();
        let dw_b: Vec<f32> = (0..c).map(|i| (i as f32) * 0.003).collect();
        let bn_a: Vec<f32> = (0..c).map(|i| 0.8 + (i as f32) * 0.005).collect();
        let bn_b: Vec<f32> = (0..c).map(|i| -0.1 + (i as f32) * 0.002).collect();
        let mut y = vec![0.0f32; t * c];

        let sin = RoarSelftestIn {
            op: ROAR_SELFTEST_DW_CONV1D,
            m: t as u32,
            n: c as u32,
            k: k as u32,
            aux_u32: t as u32,
            ..Default::default()
        };
        let mut sout = RoarSelftestOut::default();
        transport
            .invoke(
                ROAR_DSP_METHOD_SELFTEST,
                &[
                    as_bytes(&sin),
                    f32_slice_as_bytes(&x),
                    f32_slice_as_bytes(&dw_w),
                    f32_slice_as_bytes(&dw_b),
                    f32_slice_as_bytes(&bn_a),
                    f32_slice_as_bytes(&bn_b),
                ],
                &mut [as_bytes_mut(&mut sout), f32_slice_as_bytes_mut(&mut y)],
            )
            .expect("selftest dw_conv1d");
        assert_eq!(sout.status, 0);

        let mut y_ref = vec![0.0f32; t * c];
        let pool = roar_cpu::pool::CpuPool::new(2);
        roar_cpu::kernels::depthwise_conv1d_bn_silu(
            &pool, &x, &dw_w, &dw_b, &bn_a, &bn_b, t, t, c, k, &mut y_ref,
        );
        let max_abs = y
            .iter()
            .zip(y_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs < 1e-4, "dw_conv1d max_abs={max_abs}");

        let w: Vec<f32> = (0..c).map(|i| 0.9 + (i as f32) * 0.004).collect();
        let mut y_norm = vec![0.0f32; t * c];
        let sin_n = RoarSelftestIn {
            op: ROAR_SELFTEST_RMS_NORM,
            m: t as u32,
            n: c as u32,
            extra_f32: 2.0f32.powi(-32),
            ..Default::default()
        };
        transport
            .invoke(
                ROAR_DSP_METHOD_SELFTEST,
                &[as_bytes(&sin_n), f32_slice_as_bytes(&x), f32_slice_as_bytes(&w)],
                &mut [as_bytes_mut(&mut sout), f32_slice_as_bytes_mut(&mut y_norm)],
            )
            .expect("selftest rms_norm");
        assert_eq!(sout.status, 0);

        let mut y_norm_ref = vec![0.0f32; t * c];
        roar_cpu::kernels::rms_norm_rows(&x, &w, 2.0f32.powi(-32), t, c, &mut y_norm_ref);
        let max_abs_n = y_norm
            .iter()
            .zip(y_norm_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs_n < 1e-5, "rms_norm max_abs={max_abs_n}");
    }

    // 6. ROAR_SELFTEST_PHRASE_BOOST (EOS guard + multi-token boost)
    {
        let mut boost = PhraseBoost::new();
        boost.build(&[vec![10, 20, 30], vec![20, 40]], 5.0);
        let wire_bytes = serialize_phrase_boost(&boost, 3).expect("serialize boost");

        // Case A: EOS is highest unbiased -> MUST return EOS (3) unchanged!
        let mut logits_eos = vec![-1.0f32; 64];
        logits_eos[3] = 9.0;
        logits_eos[20] = 7.0;
        let s1 = boost.next(PhraseBoost::K_START, 10) as u32;
        let sin_eos = RoarSelftestIn {
            op: ROAR_SELFTEST_PHRASE_BOOST,
            m: 64,
            extra_i32: 3,
            aux_u32: s1,
            ..Default::default()
        };
        let mut sout = RoarSelftestOut::default();
        let mut out_logits = vec![0.0f32; 64];
        transport
            .invoke(
                ROAR_DSP_METHOD_SELFTEST,
                &[as_bytes(&sin_eos), f32_slice_as_bytes(&logits_eos), &wire_bytes],
                &mut [as_bytes_mut(&mut sout), f32_slice_as_bytes_mut(&mut out_logits)],
            )
            .expect("selftest phrase_boost eos");
        assert_eq!(sout.status, 0);
        assert_eq!(sout.out_i32, 3);

        // Case B: Non-EOS highest (5 at 4.0), extending to 20 (1.0 + 5.0 = 6.0) wins!
        let mut logits_ext = vec![-1.0f32; 64];
        logits_ext[5] = 4.0;
        logits_ext[20] = 1.0;
        transport
            .invoke(
                ROAR_DSP_METHOD_SELFTEST,
                &[as_bytes(&sin_eos), f32_slice_as_bytes(&logits_ext), &wire_bytes],
                &mut [as_bytes_mut(&mut sout), f32_slice_as_bytes_mut(&mut out_logits)],
            )
            .expect("selftest phrase_boost extend");
        assert_eq!(sout.status, 0);
        assert_eq!(sout.out_i32, 20);
        assert_eq!(sout.out_u32 as usize, boost.next(s1 as usize, 20));
    }

    // 7. ROAR_SELFTEST_UDMA_COPY
    {
        let src: Vec<u8> = (0..65536usize).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
        let mut dst = vec![0u8; src.len()];
        let sin = RoarSelftestIn {
            op: ROAR_SELFTEST_UDMA_COPY,
            m: src.len() as u32,
            ..Default::default()
        };
        let mut sout = RoarSelftestOut::default();
        transport
            .invoke(
                ROAR_DSP_METHOD_SELFTEST,
                &[as_bytes(&sin), &src],
                &mut [as_bytes_mut(&mut sout), &mut dst],
            )
            .expect("selftest udma");
        assert_eq!(sout.status, 0);
        assert_eq!(src, dst);
    }

    transport.shutdown_dsp().expect("shutdown_dsp");
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-hexagon --test host_sim_oracle"
)]
fn host_sim_cohere_nano_jfk_54_layer_oracle_and_cancel() {
    let _guard = HOST_SIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(model_path), Some(jfk_wav), Some(oracle_dir)) = (
        find_local_fixture(MODEL_REL),
        find_local_fixture(JFK_REL),
        find_local_fixture(ORACLE_REL),
    ) else {
        eprintln!("skipping host_sim_cohere_nano_jfk_54_layer_oracle_and_cancel: missing fixtures");
        return;
    };

    let wav_bytes = std::fs::read(&jfk_wav).expect("read jfk.wav");
    let samples = read_wav_all(&wav_bytes).expect("parse jfk.wav");

    let gguf = GgufFile::open(&model_path).expect("open cohere nano gguf");
    let transport = HostSimTransport::open_default().expect("open HostSimTransport");
    let mut model =
        CohereDspModel::load(gguf, std::sync::Arc::new(transport), 4).expect("load CohereDspModel");

    assert_eq!(model.arch_name(), "cohere_v2");
    assert_eq!(model.backend(), BackendKind::Hexagon);
    assert_eq!(model.decoder_backend(), BackendKind::Hexagon);

    // 1. Full JFK transcription with 54-layer LayerObserver capture.
    let mut observer = VecLayerObserver::new();
    let mut opts = RunOptions {
        observer: Some(&mut observer),
        ..RunOptions::default()
    };
    let out = model
        .transcribe(&samples, &mut opts)
        .expect("transcribe jfk on host-sim");

    eprintln!(
        "HOST-SIM Cohere Nano JFK: mel={:.1}ms enc={:.1}ms dec={:.1}ms total={:.1}ms tokens={}",
        out.timings.mel_ms,
        out.timings.encode_ms,
        out.timings.decode_ms,
        out.timings.total_ms,
        out.token_ids.len()
    );
    eprintln!("transcript: {:?}", out.text);
    assert_eq!(out.detail, DetailCode::Ok);
    assert_eq!(out.text, EXPECTED_JFK);

    // 2. Compare ALL 54 captured layers against Slice 1 golden oracle!
    let mut expected_files: Vec<(String, String)> = vec![
        ("mel".into(), "0_mel.bin".into()),
        ("encoder_stem".into(), "1_encoder_stem.bin".into()),
    ];
    for i in 0..24 {
        expected_files.push((format!("encoder_layer_{i}"), format!("{}_encoder_layer_{i}.bin", i + 2)));
    }
    expected_files.push(("encoder_out".into(), "26_encoder_out.bin".into()));
    for s in 0..27 {
        expected_files.push((
            format!("decoder_logits_step_{s}"),
            format!("{}_decoder_logits_step_{s}.bin", 27 + s),
        ));
    }

    assert_eq!(
        observer.dumps.len(),
        expected_files.len(),
        "expected {} layer dumps, got {}",
        expected_files.len(),
        observer.dumps.len()
    );

    let mut worst_enc_corr = 1.0f64;
    let mut worst_dec_corr = 1.0f64;
    for (dump, (exp_name, file_name)) in observer.dumps.iter().zip(expected_files.iter()) {
        assert_eq!(&dump.name, exp_name);
        let gold = read_f32_bin(&oracle_dir.join(file_name));
        assert_eq!(
            dump.data.len(),
            gold.len(),
            "layer {exp_name}: len mismatch {} vs {}",
            dump.data.len(),
            gold.len()
        );
        let corr = pearson_corr(&dump.data, &gold);
        let rl2 = rel_l2(&dump.data, &gold);
        if exp_name.starts_with("decoder_logits_step_") {
            worst_dec_corr = worst_dec_corr.min(corr);
            let argmax_dsp = dump
                .data
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let argmax_gold = gold
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(
                argmax_dsp, argmax_gold,
                "{exp_name}: top-1 mismatch dsp={argmax_dsp} vs gold={argmax_gold} (corr={corr:.6}, rl2={rl2:.5})"
            );
            assert!(
                corr > 0.995,
                "{exp_name}: decoder logits corr={corr:.6} rl2={rl2:.5}"
            );
        } else {
            worst_enc_corr = worst_enc_corr.min(corr);
            assert!(
                corr > 0.998,
                "{exp_name}: encoder corr={corr:.6} rl2={rl2:.5}"
            );
        }
    }
    eprintln!(
        "54-LAYER GOLDEN ORACLE PASS: worst_enc_corr={worst_enc_corr:.6}, worst_dec_corr={worst_dec_corr:.6}"
    );

    // 3. PhraseBoost test on host-sim (verify in-DSP AC trie runs cleanly & preserves JFK).
    let hints = vec!["Americans".to_string(), "country".to_string()];
    let mut boost_opts = RunOptions {
        vocabulary: &hints,
        ..RunOptions::default()
    };
    let boost_out = model
        .transcribe(&samples, &mut boost_opts)
        .expect("transcribe jfk with PhraseBoost");
    assert_eq!(boost_out.detail, DetailCode::Ok);
    assert_eq!(boost_out.text, EXPECTED_JFK);

    // 4. Clean cancellation check + drop (op_shutdown) + re-open check.
    let canceller = Canceller::new();
    canceller.cancel(42);
    let mut cancel_opts = RunOptions {
        cancel: CancelCheck::new(Some(&canceller), 42),
        ..RunOptions::default()
    };
    let err = model
        .transcribe(&samples, &mut cancel_opts)
        .expect_err("cancelled run should abort");
    assert_eq!(err.detail, DetailCode::Cancelled);

    drop(model);

    // Re-open after clean op_shutdown to verify zero leaked DSP state.
    let gguf2 = GgufFile::open(&model_path).expect("reopen gguf");
    let transport2 = HostSimTransport::open_default().expect("reopen HostSimTransport");
    let mut model2 =
        CohereDspModel::load(gguf2, std::sync::Arc::new(transport2), 4).expect("reload CohereDspModel");
    let mut opts2 = RunOptions::default();
    let out2 = model2
        .transcribe(&samples, &mut opts2)
        .expect("second run after shutdown+reopen");
    assert_eq!(out2.text, EXPECTED_JFK);
}
