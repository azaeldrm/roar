//! Full 54-layer Cohere Nano Golden Oracle for clean-room W8A8 (`U8 × S8`) HMX encoder kernels,
//! plus A/B verification against FP16 HMX (`ROAR_HEXAGON_HMX_MODE=f16`) and Method 7 selftests
//! `ROAR_SELFTEST_HMX_W8A8_GEMM` (9) and `ROAR_SELFTEST_HMX_W8A8_SWIGLU` (10).

#![cfg(all(unix, not(target_os = "android")))]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

static W8A8_LOCK: Mutex<()> = Mutex::new(());

use roar_core::audio::read_wav_all;
use roar_core::gguf::quant::{dequantize_q8_0, f32_to_f16};
use roar_core::gguf::GgufFile;
use roar_core::{DetailCode, RunOptions, SpeechModel, VecLayerObserver};
use roar_hexagon::cohere_dsp::CohereDspModel;
use roar_hexagon::fastrpc::{as_bytes, as_bytes_mut, DspTransport};
use roar_hexagon::host_sim::HostSimTransport;
use roar_hexagon::wire::{
    RoarDspInitIn, RoarMatDesc, RoarSelftestIn, RoarSelftestOut, ROAR_DSP_METHOD_SELFTEST,
    ROAR_DTYPE_Q8_0, ROAR_ENC_FLAG_FORCE_F16_HMX, ROAR_INIT_HMX_ENABLE,
    ROAR_SELFTEST_HMX_W8A8_GEMM, ROAR_SELFTEST_HMX_W8A8_SWIGLU,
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

fn make_q8_planar(
    rows: usize,
    cols: usize,
    seed: u32,
) -> (Vec<u8>, Vec<u16>, usize, usize, Vec<f32>) {
    assert_eq!(cols % 32, 0);
    let row_stride = align_up(cols, 128);
    let sc_bytes = (cols / 32) * 2;
    let sc_stride = align_up(sc_bytes, 128);
    let mut qs = vec![0u8; rows * row_stride];
    let mut sc = vec![0u16; rows * (sc_stride / 2)];
    let mut wf = vec![0.0f32; rows * cols];

    let mut st = seed.max(1);
    let mut next_u32 = || {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        st
    };

    for r in 0..rows {
        let mut raw = Vec::with_capacity((cols / 32) * 34);
        for g in 0..(cols / 32) {
            let s_f32 = if (r + g) % 5 < 2 {
                2.0f32.powi(-17) * (1.0 + (next_u32() % 100) as f32 / 100.0)
            } else {
                0.002 + ((next_u32() % 1000) as f32 / 1000.0) * 0.015
            };
            let s_u16 = f32_to_f16(s_f32);
            sc[r * (sc_stride / 2) + g] = s_u16;
            raw.extend_from_slice(&s_u16.to_le_bytes());
            for j in 0..32 {
                let q = ((next_u32() % 255) as i32 - 127) as i8;
                qs[r * row_stride + g * 32 + j] = q as u8;
                raw.push(q as u8);
            }
        }
        dequantize_q8_0(&raw, &mut wf[r * cols..(r + 1) * cols]).expect("dequantize_q8_0");
    }
    (qs, sc, row_stride, sc_stride, wf)
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        num += d * d;
        den += f64::from(y) * f64::from(y);
    }
    if den == 0.0 { num.sqrt() } else { (num / den).sqrt() }
}

fn pearson_corr(a: &[f32], b: &[f32]) -> f64 {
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
    if va == 0.0 || vb == 0.0 { 0.0 } else { cov / (va.sqrt() * vb.sqrt()) }
}

fn read_f32_bin(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
}

fn f32_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn f32_bytes_mut(s: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

fn u16_bytes(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

#[test]
fn w8a8_method7_gemm_and_swiglu_and_outlier_fallback() {
    let _g = W8A8_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let transport = HostSimTransport::open_default().expect("open HostSimTransport");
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

    // 1. ROAR_SELFTEST_HMX_W8A8_GEMM (9) on normal input -> out_u32 == 1
    let (batch, n, k) = (32usize, 128usize, 256usize);
    let (qs, sc, rs, ss, wf) = make_q8_planar(n, k, 909);
    let mut x: Vec<f32> = (0..batch * k).map(|i| ((i as f32) * 0.019).sin()).collect();
    let mut y = vec![0.0f32; batch * n];
    let sin = RoarSelftestIn {
        op: ROAR_SELFTEST_HMX_W8A8_GEMM,
        m: batch as u32,
        n: n as u32,
        k: k as u32,
        row_stride: rs as u32,
        sc_stride: ss as u32,
        ..Default::default()
    };
    let mut sout = RoarSelftestOut::default();
    transport
        .invoke(
            ROAR_DSP_METHOD_SELFTEST,
            &[as_bytes(&sin), &qs, u16_bytes(&sc), f32_bytes(&x)],
            &mut [as_bytes_mut(&mut sout), f32_bytes_mut(&mut y)],
        )
        .expect("selftest w8a8 gemm");
    assert_eq!(sout.status, 0);
    assert_eq!(sout.out_u32, 1, "W8A8 GEMM must execute (out_u32 == 1) on normal input");

    let mut y_ref = vec![0.0f32; batch * n];
    for m in 0..batch {
        for r in 0..n {
            let mut acc = 0.0f64;
            for c in 0..k {
                acc += f64::from(wf[r * k + c]) * f64::from(x[m * k + c]);
            }
            y_ref[m * n + r] = acc as f32;
        }
    }
    let rl2 = rel_l2(&y, &y_ref);
    let cc = pearson_corr(&y, &y_ref);
    eprintln!("METHOD7 W8A8_GEMM normal: out_u32={} rel_l2={rl2:.5} corr={cc:.6}", sout.out_u32);
    assert!(rl2 < 0.02 && cc >= 0.999);

    // 2. Same op with 29,000 Layer-45 outlier -> out_u32 == 0 (clean fallback to FP16 HMX!)
    x[7 * k + 11] = 29_000.0;
    y.fill(0.0);
    sout = RoarSelftestOut::default();
    transport
        .invoke(
            ROAR_DSP_METHOD_SELFTEST,
            &[as_bytes(&sin), &qs, u16_bytes(&sc), f32_bytes(&x)],
            &mut [as_bytes_mut(&mut sout), f32_bytes_mut(&mut y)],
        )
        .expect("selftest w8a8 gemm outlier");
    assert_eq!(sout.status, 0);
    assert_eq!(sout.out_u32, 0, "W8A8 GEMM must fall back (out_u32 == 0) on 29k outlier");
    y_ref.fill(0.0);
    for m in 0..batch {
        for r in 0..n {
            let mut acc = 0.0f64;
            for c in 0..k {
                acc += f64::from(wf[r * k + c]) * f64::from(x[m * k + c]);
            }
            y_ref[m * n + r] = acc as f32;
        }
    }
    let fb_rl2 = rel_l2(&y, &y_ref);
    eprintln!("METHOD7 W8A8_GEMM outlier: out_u32={} fp16_rel_l2={fb_rl2:.5}", sout.out_u32);
    assert!(fb_rl2 < 0.002);

    // 3. ROAR_SELFTEST_HMX_W8A8_SWIGLU (10) -> out_u32 == 1
    let (d_model, d_ff) = (256usize, 128usize);
    let (gqs, gsc, grs, gss, gwf) = make_q8_planar(d_ff, d_model, 11);
    let (uqs, usc, urs, uss, uwf) = make_q8_planar(d_ff, d_model, 22);
    let (dqs, dsc, drs, dss, dwf) = make_q8_planar(d_model, d_ff, 33);
    let gsc_off = align_up(gqs.len(), 128);
    let uqs_off = align_up(gsc_off + gsc.len() * 2, 128);
    let usc_off = align_up(uqs_off + uqs.len(), 128);
    let dqs_off = align_up(usc_off + usc.len() * 2, 128);
    let dsc_off = align_up(dqs_off + dqs.len(), 128);
    let mut slab = vec![0u8; dsc_off + dsc.len() * 2];
    slab[0..gqs.len()].copy_from_slice(&gqs);
    slab[gsc_off..gsc_off + gsc.len() * 2].copy_from_slice(u16_bytes(&gsc));
    slab[uqs_off..uqs_off + uqs.len()].copy_from_slice(&uqs);
    slab[usc_off..usc_off + usc.len() * 2].copy_from_slice(u16_bytes(&usc));
    slab[dqs_off..dqs_off + dqs.len()].copy_from_slice(&dqs);
    slab[dsc_off..dsc_off + dsc.len() * 2].copy_from_slice(u16_bytes(&dsc));
    let slab_va = [slab.as_ptr() as u64];
    let mats = [
        RoarMatDesc { slab_id: 0, qs_off: 0, sc_off: gsc_off as u32, rows: d_ff as u32, cols: d_model as u32, row_stride: grs as u32, sc_stride: gss as u32, dtype: ROAR_DTYPE_Q8_0 },
        RoarMatDesc { slab_id: 0, qs_off: uqs_off as u32, sc_off: usc_off as u32, rows: d_ff as u32, cols: d_model as u32, row_stride: urs as u32, sc_stride: uss as u32, dtype: ROAR_DTYPE_Q8_0 },
        RoarMatDesc { slab_id: 0, qs_off: dqs_off as u32, sc_off: dsc_off as u32, rows: d_model as u32, cols: d_ff as u32, row_stride: drs as u32, sc_stride: dss as u32, dtype: ROAR_DTYPE_Q8_0 },
    ];
    let mats_bytes = unsafe {
        std::slice::from_raw_parts(mats.as_ptr() as *const u8, std::mem::size_of_val(&mats))
    };
    let sx: Vec<f32> = (0..batch * d_model).map(|i| ((i as f32) * 0.031).cos()).collect();
    let mut sy = vec![0.0f32; batch * d_model];
    let mut scratch = vec![0.0f32; 2 * batch * d_ff];
    let sin_s = RoarSelftestIn {
        op: ROAR_SELFTEST_HMX_W8A8_SWIGLU,
        m: batch as u32,
        aux_va: slab_va.as_ptr() as u64,
        aux_u32: 1,
        ..Default::default()
    };
    sout = RoarSelftestOut::default();
    transport
        .invoke(
            ROAR_DSP_METHOD_SELFTEST,
            &[as_bytes(&sin_s), f32_bytes(&sx), mats_bytes],
            &mut [as_bytes_mut(&mut sout), f32_bytes_mut(&mut sy), f32_bytes_mut(&mut scratch)],
        )
        .expect("selftest w8a8 swiglu");
    assert_eq!(sout.status, 0);
    assert_eq!(sout.out_u32, 1, "W8A8 SwiGLU must execute (out_u32 == 1)");

    let mut mid = vec![0.0f64; batch * d_ff];
    for m in 0..batch {
        for r in 0..d_ff {
            let mut g = 0.0f64;
            let mut u = 0.0f64;
            for c in 0..d_model {
                let xv = f64::from(sx[m * d_model + c]);
                g += f64::from(gwf[r * d_model + c]) * xv;
                u += f64::from(uwf[r * d_model + c]) * xv;
            }
            let sig = 1.0 / (1.0 + (-g).exp());
            mid[m * d_ff + r] = g * sig * u;
        }
    }
    let mut sy_ref = vec![0.0f32; batch * d_model];
    for m in 0..batch {
        for r in 0..d_model {
            let mut acc = 0.0f64;
            for c in 0..d_ff {
                acc += f64::from(dwf[r * d_ff + c]) * mid[m * d_ff + c];
            }
            sy_ref[m * d_model + r] = acc as f32;
        }
    }
    let s_rl2 = rel_l2(&sy, &sy_ref);
    let s_cc = pearson_corr(&sy, &sy_ref);
    eprintln!("METHOD7 W8A8_SWIGLU normal: out_u32={} rel_l2={s_rl2:.5} corr={s_cc:.6}", sout.out_u32);
    assert!(s_rl2 < 0.02 && s_cc >= 0.999);

    let _ = ROAR_ENC_FLAG_FORCE_F16_HMX;
    transport.shutdown_dsp();
}

fn run_oracle(mode: Option<&str>) -> (f64, f64, String, Vec<Vec<f32>>) {
    let model_path = find_local_fixture(MODEL_REL).expect("cohere nano gguf");
    let jfk_wav = find_local_fixture(JFK_REL).expect("jfk.wav");
    let oracle_dir = find_local_fixture(ORACLE_REL).expect("cohere-nano-jfk oracle");

    // SAFETY: serialized by W8A8_LOCK across tests in this integration binary.
    unsafe {
        match mode {
            Some(v) => std::env::set_var("ROAR_HEXAGON_HMX_MODE", v),
            None => std::env::remove_var("ROAR_HEXAGON_HMX_MODE"),
        }
    }

    let wav_bytes = std::fs::read(&jfk_wav).expect("read jfk.wav");
    let samples = read_wav_all(&wav_bytes).expect("parse jfk.wav");
    let gguf = GgufFile::open(&model_path).expect("open gguf");
    let transport = HostSimTransport::open_default().expect("open HostSimTransport");
    let mut model = CohereDspModel::load(gguf, Box::new(transport), 4).expect("load model");

    let mut observer = VecLayerObserver::new();
    let mut opts = RunOptions {
        observer: Some(&mut observer),
        ..RunOptions::default()
    };
    let out = model.transcribe(&samples, &mut opts).expect("transcribe");
    assert_eq!(out.detail, DetailCode::Ok);
    assert_eq!(out.text, EXPECTED_JFK);

    let mut expected_files: Vec<(String, String)> = vec![
        ("mel".into(), "0_mel.bin".into()),
        ("encoder_stem".into(), "1_encoder_stem.bin".into()),
    ];
    for i in 0..24 {
        expected_files.push((format!("encoder_layer_{i}"), format!("{}_encoder_layer_{i}.bin", i + 2)));
    }
    expected_files.push(("encoder_out".into(), "26_encoder_out.bin".into()));
    for s in 0..27 {
        expected_files.push((format!("decoder_logits_step_{s}"), format!("{}_decoder_logits_step_{s}.bin", 27 + s)));
    }
    assert_eq!(observer.dumps.len(), expected_files.len());

    let mut worst_enc = 1.0f64;
    let mut worst_dec = 1.0f64;
    let mut all_layers = Vec::with_capacity(observer.dumps.len());
    for (dump, (exp_name, file_name)) in observer.dumps.iter().zip(expected_files.iter()) {
        assert_eq!(&dump.name, exp_name);
        let gold = read_f32_bin(&oracle_dir.join(file_name));
        let corr = pearson_corr(&dump.data, &gold);
        let rl2 = rel_l2(&dump.data, &gold);
        if exp_name.starts_with("decoder_logits_step_") {
            worst_dec = worst_dec.min(corr);
            let a_dsp = dump.data.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            let a_gold = gold.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            assert_eq!(a_dsp, a_gold, "{exp_name} argmax mismatch: {a_dsp} vs {a_gold}");
        } else {
            worst_enc = worst_enc.min(corr);
            if corr < 0.9999 || rl2 > 0.01 {
                eprintln!("  [mode={mode:?}] {exp_name}: corr={corr:.6} rl2={rl2:.5}");
            }
        }
        all_layers.push(dump.data.clone());
    }
    // SAFETY: serialized by W8A8_LOCK across tests in this integration binary.
    unsafe { std::env::remove_var("ROAR_HEXAGON_HMX_MODE"); }
    (worst_enc, worst_dec, out.text, all_layers)
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "run with --release"
)]
fn w8a8_cohere_nano_54_layer_oracle_vs_f16() {
    let _g = W8A8_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(_), Some(_), Some(_)) = (
        find_local_fixture(MODEL_REL),
        find_local_fixture(JFK_REL),
        find_local_fixture(ORACLE_REL),
    ) else {
        eprintln!("skipping w8a8_cohere_nano_54_layer_oracle_vs_f16: missing fixtures");
        return;
    };

    let (w8_enc, w8_dec, w8_text, w8_layers) = run_oracle(Some("i8"));
    eprintln!("OPT-IN (W8A8 i8) 54-layer oracle: worst_enc_corr={w8_enc:.6} worst_dec_corr={w8_dec:.6} text={w8_text:?}");

    let (f16_enc, f16_dec, f16_text, f16_layers) = run_oracle(None);
    eprintln!("DEFAULT (FP16)   54-layer oracle: worst_enc_corr={f16_enc:.6} worst_dec_corr={f16_dec:.6} text={f16_text:?}");

    // Prove W8A8 actually executed (not silently identical to FP16 on every encoder layer!).
    let mut max_layer_diff = 0.0f64;
    let mut layers_active = 0usize;
    for i in 2..27 {
        let d = rel_l2(&w8_layers[i], &f16_layers[i]);
        if d > 1e-4 {
            layers_active += 1;
        }
        if (2..=25).contains(&i) {
            eprintln!("  enc_layer_{:2}: w8_vs_f16_rl2={d:.6}", i - 2);
        } else {
            eprintln!("  encoder_out : w8_vs_f16_rl2={d:.6}");
        }
        max_layer_diff = max_layer_diff.max(d);
    }
    eprintln!("W8A8 vs F16 max encoder layer rel_l2 delta = {max_layer_diff:.6} (active_layers={layers_active}/25)");
    assert!(
        max_layer_diff > 1e-4,
        "W8A8 output was identical to F16 (delta={max_layer_diff}); W8A8 may have silently fallen back everywhere!"
    );
    assert!(w8_enc >= 0.999, "W8A8 worst_enc_corr={w8_enc:.6} < 0.999");
    assert!(w8_dec >= 0.999, "W8A8 worst_dec_corr={w8_dec:.6} < 0.999");
    assert!(f16_enc >= 0.999, "F16 worst_enc_corr={f16_enc:.6} < 0.999");
    assert!(f16_dec >= 0.999, "F16 worst_dec_corr={f16_dec:.6} < 0.999");
}
