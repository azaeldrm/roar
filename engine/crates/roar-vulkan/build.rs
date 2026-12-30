use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const VK11_SHADERS: &[&str] = &[
    "rk_conv2d_sub",
    "rk_pw_conv2d",
    "rk_dw_conv1d",
    "rk_norm",
    "rk_norm_sg",
    "rk_elem",
    "rk_rope",
    "rk_q8_gemm_f32",
    "rk_q8_gemm_f32_64",
    "rk_q8_gemm_smallm",
    "rk_q8_gemv",
    "rk_q8_gemv_sg",
    "rk_q8_gemv_sg_small",
    "rk_f32_gemm",
    "rk_f16_gemm",
    "rk_enc_attn",
    "rk_enc_attn_hd64",
    "rk_enc_attn_hd64_sg",
    "rk_enc_attn_hd128_sg",
    "rk_rel_pos_shift",
    "rk_rel_pos_shift_sg",
    "rk_dec_attn",
    "rk_dec_attn_sg",
    "rk_kv_write",
    "rk_kv_write_f16",
    "rk_argmax_s1",
    "rk_argmax_s2",
    "rk_whisper_pick_s1",
    "rk_whisper_pick_s2",
    "rk_q8_gemm_mali",
    "rk_quant_act",
];

const VK12_F16_SHADERS: &[&str] = &["rk_enc_attn_hd64_f16"];

const DP4A_SHADERS: &[&str] = &["rk_q8_gemm_dp4a", "rk_q8_gemm_dp4a_64"];

fn host_shader_tools_tag() -> &'static str {
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "linux-x86_64"
    } else if cfg!(target_os = "macos") {
        "darwin-x86_64"
    } else if cfg!(target_os = "windows") {
        "windows-x86_64"
    } else {
        "linux-x86_64"
    }
}

fn glslc_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "glslc.exe"
    } else {
        "glslc"
    }
}

fn find_ndk_shader_tools_dir(ndk_root: &Path) -> Option<PathBuf> {
    let base = ndk_root.join("shader-tools");
    let preferred = base.join(host_shader_tools_tag());
    if preferred.join(glslc_name()).is_file() {
        return Some(preferred);
    }
    if let Ok(entries) = fs::read_dir(&base) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() && p.join(glslc_name()).is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn find_glslc() -> (PathBuf, Option<PathBuf>) {
    if let Ok(p) = env::var("ROAR_GLSLC") {
        let pb = PathBuf::from(&p);
        if pb.is_file() {
            let dir = pb.parent().map(Path::to_path_buf);
            return (pb, dir);
        }
        panic!("ROAR_GLSLC={p} does not exist");
    }

    for var in ["ANDROID_NDK_HOME", "ANDROID_NDK_ROOT"] {
        if let Ok(ndk) = env::var(var)
            && let Some(dir) = find_ndk_shader_tools_dir(Path::new(&ndk))
        {
            return (dir.join(glslc_name()), Some(dir));
        }
    }

    let mut sdk_roots: Vec<PathBuf> = Vec::new();
    for var in ["ANDROID_HOME", "ANDROID_SDK_ROOT"] {
        if let Ok(sdk) = env::var(var) {
            sdk_roots.push(PathBuf::from(sdk));
        }
    }
    if let Ok(home) = env::var("HOME") {
        sdk_roots.push(PathBuf::from(home).join("Android/Sdk"));
    }
    for sdk in sdk_roots {
        let ndk_parent = sdk.join("ndk");
        if let Ok(entries) = fs::read_dir(&ndk_parent) {
            let mut versions: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            versions.sort();
            versions.reverse();
            for v in versions {
                if let Some(dir) = find_ndk_shader_tools_dir(&v) {
                    return (dir.join(glslc_name()), Some(dir));
                }
            }
        }
    }

    // Fallback to PATH.
    let path_bin = PathBuf::from(glslc_name());
    if Command::new(&path_bin).arg("--version").output().is_ok() {
        return (path_bin, None);
    }

    panic!(
        "Could not locate glslc. Set ROAR_GLSLC or ANDROID_NDK_HOME / ANDROID_NDK_ROOT \
         (or install Android NDK under $HOME/Android/Sdk/ndk)."
    );
}

fn tool_in_dir(dir: &Option<PathBuf>, name: &str) -> Option<PathBuf> {
    let fname = if cfg!(target_os = "windows") {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    if let Some(d) = dir {
        let p = d.join(&fname);
        if p.is_file() {
            return Some(p);
        }
    }
    if Command::new(&fname).arg("--version").output().is_ok() {
        return Some(PathBuf::from(fname));
    }
    None
}

fn run_checked(cmd: &mut Command, label: &str) {
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {label}: {e}"));
    if !out.status.success() {
        panic!(
            "{label} failed ({}):\nstdout:\n{}\nstderr:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn patch_dp4a_spvasm(asm: &str, fn_needle: &str) -> String {
    let lines: Vec<&str> = asm.lines().collect();

    // Find the function id for `rk_sdot4_acc` via OpName.
    let mut fn_id: Option<String> = None;
    let mut int_ty: Option<String> = None;
    let mut uint_ty: Option<String> = None;
    let mut has_cap_dot = false;
    let mut has_cap_dot_4x8 = false;

    for line in &lines {
        let t = line.trim();
        if t.contains("OpCapability DotProduct") && !t.contains("Input4x8") {
            has_cap_dot = true;
        }
        if t.contains("OpCapability DotProductInput4x8BitPacked") {
            has_cap_dot_4x8 = true;
        }
        if t.starts_with("OpName ") && t.contains(fn_needle) {
            let parts: Vec<&str> = t.split_whitespace().collect();
            if parts.len() >= 3 {
                fn_id = Some(parts[1].to_string());
            }
        }
        if t.ends_with("= OpTypeInt 32 1") {
            int_ty = t.split_whitespace().next().map(str::to_string);
        }
        if t.ends_with("= OpTypeInt 32 0") {
            uint_ty = t.split_whitespace().next().map(str::to_string);
        }
    }

    let fn_id = fn_id.unwrap_or_else(|| panic!("OpName containing '{fn_needle}' not found"));
    let int_ty = int_ty.unwrap_or_else(|| panic!("OpTypeInt 32 1 not found in SPIR-V"));
    let uint_ty = uint_ty.unwrap_or_else(|| panic!("OpTypeInt 32 0 not found in SPIR-V"));

    // Extract parameter (id, type_name) inside `fn_id = OpFunction ...`.
    let mut in_fn = false;
    let mut params: Vec<(String, String)> = Vec::new();
    let mut fn_start_idx = 0usize;
    let mut fn_end_idx = 0usize;
    for (idx, line) in lines.iter().enumerate() {
        let t = line.trim();
        if t.starts_with(&format!("{fn_id} = OpFunction ")) {
            in_fn = true;
            fn_start_idx = idx;
            continue;
        }
        if in_fn {
            if t.contains("= OpFunctionParameter ") {
                let parts: Vec<&str> = t.split_whitespace().collect();
                params.push((parts[0].to_string(), parts[3].to_string()));
            }
            if t == "OpFunctionEnd" {
                fn_end_idx = idx;
                break;
            }
        }
    }
    assert!(
        params.len() == 3 && fn_end_idx > fn_start_idx,
        "unexpected parameter layout for {fn_needle}: params={params:?}"
    );
    let (p_a, ty_a) = &params[0];
    let (p_b, ty_b) = &params[1];
    let (p_acc, ty_acc) = &params[2];

    let mut out = String::with_capacity(asm.len() + 256);
    let mut caps_inserted = false;
    let mut idx = 0usize;
    while idx < lines.len() {
        let line = lines[idx];
        let t = line.trim();
        if !caps_inserted && t.starts_with("OpCapability ") {
            if !has_cap_dot {
                out.push_str("               OpCapability DotProduct\n");
            }
            if !has_cap_dot_4x8 {
                out.push_str("               OpCapability DotProductInput4x8BitPacked\n");
            }
            caps_inserted = true;
        }
        if idx == fn_start_idx {
            // Emit OpFunction + OpFunctionParameter lines, then load pointer params if needed
            // and execute OpSDotAccSat PackedVectorFormat4x8Bit.
            let mut j = fn_start_idx;
            while j <= fn_end_idx {
                let lt = lines[j].trim();
                if lt.starts_with(&format!("{fn_id} = OpFunction "))
                    || lt.contains("= OpFunctionParameter ")
                {
                    out.push_str(lines[j]);
                    out.push('\n');
                } else if lt.ends_with("= OpLabel") {
                    out.push_str(lines[j]);
                    out.push('\n');
                    let val_a = if ty_a.contains("_ptr_") {
                        out.push_str(&format!("%rk_dp4a_a = OpLoad {uint_ty} {p_a}\n"));
                        "%rk_dp4a_a".to_string()
                    } else {
                        p_a.clone()
                    };
                    let val_b = if ty_b.contains("_ptr_") {
                        out.push_str(&format!("%rk_dp4a_b = OpLoad {uint_ty} {p_b}\n"));
                        "%rk_dp4a_b".to_string()
                    } else {
                        p_b.clone()
                    };
                    let val_acc = if ty_acc.contains("_ptr_") {
                        out.push_str(&format!("%rk_dp4a_acc = OpLoad {int_ty} {p_acc}\n"));
                        "%rk_dp4a_acc".to_string()
                    } else {
                        p_acc.clone()
                    };
                    out.push_str(&format!(
                        "%rk_dp4a_res = OpSDotAccSat {int_ty} {val_a} {val_b} {val_acc} PackedVectorFormat4x8Bit\n"
                    ));
                    out.push_str("               OpReturnValue %rk_dp4a_res\n");
                    out.push_str("               OpFunctionEnd\n");
                    break;
                }
                j += 1;
            }
            idx = fn_end_idx + 1;
            continue;
        }
        out.push_str(line);
        out.push('\n');
        idx += 1;
    }
    out
}

fn main() {
    println!("cargo:rerun-if-env-changed=ROAR_GLSLC");
    println!("cargo:rerun-if-env-changed=ANDROID_NDK_HOME");
    println!("cargo:rerun-if-env-changed=ANDROID_NDK_ROOT");
    println!("cargo:rerun-if-env-changed=ANDROID_HOME");
    println!("cargo:rerun-if-env-changed=ANDROID_SDK_ROOT");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shaders_dir = manifest_dir.join("../../shaders").canonicalize().unwrap_or_else(|_| {
        manifest_dir.join("../../shaders")
    });
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!(
        "cargo:rerun-if-changed={}",
        shaders_dir.join("rk_common.glsl").display()
    );

    let (glslc, tools_dir) = find_glslc();
    let spirv_val = tool_in_dir(&tools_dir, "spirv-val");
    let spirv_dis = tool_in_dir(&tools_dir, "spirv-dis");
    let spirv_as = tool_in_dir(&tools_dir, "spirv-as");
    let spirv_opt = tool_in_dir(&tools_dir, "spirv-opt");

    for name in VK11_SHADERS {
        let src = shaders_dir.join(format!("{name}.comp"));
        let dst = out_dir.join(format!("{name}.spv"));
        println!("cargo:rerun-if-changed={}", src.display());

        run_checked(
            Command::new(&glslc)
                .arg("-O")
                .arg("--target-env=vulkan1.1")
                .arg("-I")
                .arg(&shaders_dir)
                .arg(&src)
                .arg("-o")
                .arg(&dst),
            &format!("glslc {name}.comp"),
        );

        if let Some(ref val) = spirv_val {
            run_checked(
                Command::new(val)
                    .arg("--target-env")
                    .arg("vulkan1.1")
                    .arg(&dst),
                &format!("spirv-val {name}.spv"),
            );
        }
    }

    for name in VK12_F16_SHADERS {
        let src = shaders_dir.join(format!("{name}.comp"));
        let dst = out_dir.join(format!("{name}.spv"));
        println!("cargo:rerun-if-changed={}", src.display());

        run_checked(
            Command::new(&glslc)
                .arg("-O")
                .arg("--target-env=vulkan1.2")
                .arg("-I")
                .arg(&shaders_dir)
                .arg(&src)
                .arg("-o")
                .arg(&dst),
            &format!("glslc {name}.comp"),
        );

        if let Some(ref val) = spirv_val {
            run_checked(
                Command::new(val)
                    .arg("--target-env")
                    .arg("vulkan1.2")
                    .arg(&dst),
                &format!("spirv-val {name}.spv"),
            );
        }
    }

    for name in DP4A_SHADERS {
        let src = shaders_dir.join(format!("{name}.comp"));
        let dst = out_dir.join(format!("{name}.spv"));
        println!("cargo:rerun-if-changed={}", src.display());

        if let (Some(dis), Some(assembler), Some(opt)) = (&spirv_dis, &spirv_as, &spirv_opt) {
            let raw_spv = out_dir.join(format!("{name}.raw.spv"));
            let dis_asm = out_dir.join(format!("{name}.raw.spvasm"));
            let patched_asm = out_dir.join(format!("{name}.patched.spvasm"));
            let patched_spv = out_dir.join(format!("{name}.patched.spv"));

            run_checked(
                Command::new(&glslc)
                    .arg("-O0")
                    .arg("--target-env=vulkan1.3")
                    .arg("-I")
                    .arg(&shaders_dir)
                    .arg(&src)
                    .arg("-o")
                    .arg(&raw_spv),
                &format!("glslc -O0 {name}.comp"),
            );
            run_checked(
                Command::new(dis).arg(&raw_spv).arg("-o").arg(&dis_asm),
                &format!("spirv-dis {name}"),
            );
            let asm_text = fs::read_to_string(&dis_asm).expect("read spvasm");
            let patched = patch_dp4a_spvasm(&asm_text, "rk_sdot4_acc");
            fs::write(&patched_asm, patched).expect("write patched spvasm");

            run_checked(
                Command::new(assembler)
                    .arg("--target-env")
                    .arg("vulkan1.3")
                    .arg(&patched_asm)
                    .arg("-o")
                    .arg(&patched_spv),
                &format!("spirv-as {name}"),
            );
            run_checked(
                Command::new(opt).arg("-O").arg(&patched_spv).arg("-o").arg(&dst),
                &format!("spirv-opt {name}"),
            );
            if let Some(ref val) = spirv_val {
                run_checked(
                    Command::new(val)
                        .arg("--target-env")
                        .arg("vulkan1.3")
                        .arg(&dst),
                    &format!("spirv-val {name}.spv"),
                );
            }
            println!("cargo:rustc-cfg=roar_has_dp4a");
        } else {
            // Fallback dummy empty file if spirv-tools absent (should not happen with NDK).
            fs::write(&dst, []).expect("write empty dp4a spv");
        }
    }
    println!("cargo::rustc-check-cfg=cfg(roar_has_dp4a)");
}
