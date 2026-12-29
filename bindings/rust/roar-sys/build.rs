use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    emit_rerun_env_vars();

    // docs.rs builds run in a sandbox without native libraries.
    if env::var_os("DOCS_RS").is_some() {
        return;
    }

    let want_static = env_flag("ROAR_STATIC");

    // 1. Explicit library directory via ROAR_LIB_DIR.
    if let Some(lib_dir) = non_empty_env("ROAR_LIB_DIR") {
        let dir = PathBuf::from(&lib_dir);
        if !dir.is_dir() {
            panic!(
                "ROAR_LIB_DIR points to '{}' which is not an existing directory",
                dir.display()
            );
        }
        if want_static {
            link_static_from_dir(&dir);
        } else {
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-lib=dylib=roar");
        }
        return;
    }

    // 2. System discovery via pkg-config (`roar`).
    if try_pkg_config(want_static) {
        return;
    }

    // 3. Vendored build of the pure-Rust `engine/` (`roar-abi`) crate when enabled.
    #[cfg(feature = "vendored")]
    {
        build_vendored();
    }

    #[cfg(not(feature = "vendored"))]
    panic!(
        "Could not locate the native `roar` library. Choose one of:\n\
         1. Set ROAR_LIB_DIR to a directory containing libroar (add ROAR_STATIC=1 for static libroar.a).\n\
         2. Install `roar` with a pkg-config `roar.pc` file discoverable via `pkg-config`.\n\
         3. Enable the `vendored` Cargo feature (optionally setting ROAR_SOURCE_DIR to Roar's `engine/` directory) to build `roar-abi` from source with Cargo."
    );
}

fn emit_rerun_env_vars() {
    for var in [
        "DOCS_RS",
        "ROAR_LIB_DIR",
        "ROAR_STATIC",
        "ROAR_SOURCE_DIR",
        "ROAR_VULKAN",
        "ROAR_HEXAGON",
        "CARGO",
        "PKG_CONFIG",
        "PKG_CONFIG_PATH",
        "PKG_CONFIG_LIBDIR",
        "PKG_CONFIG_SYSROOT_DIR",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
}

fn non_empty_env(name: &str) -> Option<String> {
    env::var(name).ok().filter(|v| !v.trim().is_empty())
}

fn env_flag(name: &str) -> bool {
    non_empty_env(name).is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

fn try_pkg_config(want_static: bool) -> bool {
    let pkg_config = non_empty_env("PKG_CONFIG").unwrap_or_else(|| "pkg-config".to_owned());
    let mut cmd = Command::new(&pkg_config);
    cmd.arg("--libs");
    if want_static {
        cmd.arg("--static");
    }
    cmd.arg("roar");

    let output = match cmd.output() {
        Ok(out) if out.status.success() => out,
        _ => return false,
    };

    let flags = String::from_utf8_lossy(&output.stdout);
    let mut tokens = flags.split_whitespace().peekable();
    while let Some(tok) = tokens.next() {
        if let Some(dir) = tok.strip_prefix("-L") {
            if !dir.is_empty() {
                println!("cargo:rustc-link-search=native={dir}");
            } else if let Some(next_dir) = tokens.next() {
                println!("cargo:rustc-link-search=native={next_dir}");
            }
        } else if let Some(lib) = tok.strip_prefix("-l") {
            let name = if !lib.is_empty() {
                lib
            } else if let Some(next_lib) = tokens.next() {
                next_lib
            } else {
                continue;
            };
            if let Some(verbatim) = name.strip_prefix(':') {
                println!("cargo:rustc-link-lib=static:+verbatim={verbatim}");
            } else {
                println!("cargo:rustc-link-lib={name}");
            }
        } else if tok == "-framework" {
            if let Some(fw) = tokens.next() {
                println!("cargo:rustc-link-lib=framework={fw}");
            }
        } else if tok == "-pthread" {
            println!("cargo:rustc-link-lib=pthread");
        }
    }
    true
}

fn static_archive_name() -> &'static str {
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_env == "msvc" {
        "roar.lib"
    } else {
        "libroar.a"
    }
}

fn link_static_from_dir(root: &Path) {
    let archive_name = static_archive_name();
    let Some(archive_dir) = find_archive_dir(root, 0, archive_name) else {
        panic!(
            "Static linking requested, but required archive '{archive_name}' was not found under '{}'",
            root.display()
        );
    };

    println!("cargo:rustc-link-search=native={}", archive_dir.display());
    println!("cargo:rustc-link-lib=static=roar");
    link_system_libs();
}

fn find_archive_dir(dir: &Path, depth: usize, archive_name: &str) -> Option<PathBuf> {
    if depth > 4 {
        return None;
    }
    let candidate = dir.join(archive_name);
    if candidate.is_file() {
        return Some(dir.to_path_buf());
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return None;
    };
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_dir() {
            subdirs.push(path);
        }
    }
    subdirs.sort();
    for sub in subdirs {
        if let Some(found) = find_archive_dir(&sub, depth + 1, archive_name) {
            return Some(found);
        }
    }
    None
}

fn link_system_libs() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    match target_os.as_str() {
        "android" => {
            println!("cargo:rustc-link-lib=dylib=log");
            println!("cargo:rustc-link-lib=dylib=dl");
            println!("cargo:rustc-link-lib=dylib=m");
        }
        "linux" => {
            println!("cargo:rustc-link-lib=dylib=pthread");
            println!("cargo:rustc-link-lib=dylib=dl");
            println!("cargo:rustc-link-lib=dylib=m");
        }
        _ => {}
    }
}

#[cfg(feature = "vendored")]
fn build_vendored() {
    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set by Cargo"),
    );
    let source_path = non_empty_env("ROAR_SOURCE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.join("../../../engine"));

    let engine_manifest = if source_path.is_file() {
        source_path
    } else {
        source_path.join("Cargo.toml")
    };
    if !engine_manifest.is_file() {
        panic!(
            "vendored build could not find '{}'. Set ROAR_SOURCE_DIR to Roar's `engine/` directory.",
            engine_manifest.display()
        );
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is set by Cargo"));
    let target_dir = out_dir.join("roar-engine-target");
    fs::create_dir_all(&target_dir).expect("create cargo target directory in OUT_DIR");

    let cargo = non_empty_env("CARGO").unwrap_or_else(|| "cargo".to_owned());
    let target = non_empty_env("TARGET");
    let host = non_empty_env("HOST");
    let cross_target = match (&target, &host) {
        (Some(t), Some(h)) if t != h => Some(t.as_str()),
        _ => None,
    };

    let mut features = Vec::new();
    if env_flag("ROAR_VULKAN") {
        features.push("vulkan");
    }
    if env_flag("ROAR_HEXAGON") {
        features.push("hexagon");
    }

    let mut build = Command::new(&cargo);
    build
        .arg("build")
        .arg("--manifest-path")
        .arg(&engine_manifest)
        .arg("-p")
        .arg("roar-abi")
        .arg("--release")
        .arg("--target-dir")
        .arg(&target_dir);

    if let Some(triple) = cross_target {
        build.arg("--target").arg(triple);
    }
    if !features.is_empty() {
        build.arg("--features").arg(features.join(","));
    }
    if let Ok(panic_strategy) = env::var("CARGO_CFG_PANIC") {
        if panic_strategy == "unwind" || panic_strategy == "abort" {
            build.env("CARGO_PROFILE_RELEASE_PANIC", panic_strategy);
        }
    }

    let status = build
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke `{cargo}`: {e}"));
    assert!(
        status.success(),
        "Cargo build of pure-Rust `roar-abi` failed for '{}'",
        engine_manifest.display()
    );

    let artifact_dir = match cross_target {
        Some(triple) => target_dir.join(triple).join("release"),
        None => target_dir.join("release"),
    };
    link_static_from_dir(&artifact_dir);
}
