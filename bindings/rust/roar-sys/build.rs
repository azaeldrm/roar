use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const REQUIRED_STATIC_LIBS: &[&str] = &[
    "roar_core",
    "roar_audio",
    "transcribe",
    "ggml",
    "ggml-cpu",
    "ggml-base",
];

const OPTIONAL_STATIC_LIBS: &[&str] = &["ggml-vulkan"];

fn main() {
    emit_rerun_env_vars();

    // docs.rs builds run in a sandbox without native C/C++ libraries.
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

    // 3. Vendored out-of-tree CMake build when the `vendored` feature is enabled.
    #[cfg(feature = "vendored")]
    {
        build_vendored();
    }

    #[cfg(not(feature = "vendored"))]
    panic!(
        "Could not locate the native `roar` library. Choose one of:\n\
         1. Set ROAR_LIB_DIR to a directory containing libroar (add ROAR_STATIC=1 for static archives).\n\
         2. Install `roar` with a pkg-config `roar.pc` file discoverable via `pkg-config`.\n\
         3. Enable the `vendored` Cargo feature (optionally setting ROAR_SOURCE_DIR to Roar's `core/` directory) to build from source with CMake."
    );
}

fn emit_rerun_env_vars() {
    for var in [
        "DOCS_RS",
        "ROAR_LIB_DIR",
        "ROAR_STATIC",
        "ROAR_SOURCE_DIR",
        "ROAR_TRANSCRIBE_URL",
        "ROAR_VULKAN",
        "CMAKE",
        "CMAKE_GENERATOR",
        "CMAKE_BUILD_PARALLEL_LEVEL",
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

fn link_static_from_dir(root: &Path) {
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let is_msvc = target_env == "msvc";

    let mut wanted: BTreeSet<&'static str> = BTreeSet::new();
    for &lib in REQUIRED_STATIC_LIBS {
        wanted.insert(lib);
    }
    for &lib in OPTIONAL_STATIC_LIBS {
        wanted.insert(lib);
    }

    let mut found: BTreeMap<&'static str, PathBuf> = BTreeMap::new();
    find_archives(root, 0, is_msvc, &wanted, &mut found);

    let missing: Vec<&str> = REQUIRED_STATIC_LIBS
        .iter()
        .copied()
        .filter(|lib| !found.contains_key(lib))
        .collect();

    if !missing.is_empty() {
        panic!(
            "Static linking requested, but required archive(s) [{}] were not found under '{}'",
            missing.join(", "),
            root.display()
        );
    }

    let mut search_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    for dir in found.values() {
        search_dirs.insert(dir.clone());
    }
    for dir in &search_dirs {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }

    let has_vulkan = found.contains_key("ggml-vulkan");

    println!("cargo:rustc-link-lib=static=roar_core");
    println!("cargo:rustc-link-lib=static=roar_audio");
    println!("cargo:rustc-link-lib=static=transcribe");
    println!("cargo:rustc-link-lib=static=ggml");
    println!("cargo:rustc-link-lib=static=ggml-cpu");
    if has_vulkan {
        println!("cargo:rustc-link-lib=static=ggml-vulkan");
    }
    println!("cargo:rustc-link-lib=static=ggml-base");

    link_cpp_runtime(has_vulkan);
}

fn find_archives(
    dir: &Path,
    depth: usize,
    is_msvc: bool,
    wanted: &BTreeSet<&'static str>,
    found: &mut BTreeMap<&'static str, PathBuf>,
) {
    if depth > 6 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_dir() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name != "CMakeFiles" && name != "transcribe_src" {
                subdirs.push(path);
            }
            continue;
        }
        if !file_type.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lib_name = if is_msvc {
            fname.strip_suffix(".lib")
        } else {
            fname.strip_prefix("lib").and_then(|s| s.strip_suffix(".a"))
        };
        if let Some(stem) = lib_name {
            if let Some(&key) = wanted.get(stem) {
                found.entry(key).or_insert_with(|| dir.to_path_buf());
            }
        }
    }
    subdirs.sort();
    for sub in subdirs {
        find_archives(&sub, depth + 1, is_msvc, wanted, found);
    }
}

fn link_cpp_runtime(has_vulkan: bool) {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    match target_os.as_str() {
        "macos" | "ios" | "freebsd" | "openbsd" | "netbsd" => {
            println!("cargo:rustc-link-lib=dylib=c++");
        }
        "android" => {
            println!("cargo:rustc-link-lib=dylib=c++_shared");
            println!("cargo:rustc-link-lib=dylib=log");
        }
        "windows" => {
            if target_env == "gnu" {
                println!("cargo:rustc-link-lib=dylib=stdc++");
            }
            if has_vulkan {
                println!("cargo:rustc-link-lib=dylib=vulkan-1");
            }
        }
        _ => {
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-link-lib=dylib=pthread");
            println!("cargo:rustc-link-lib=dylib=dl");
            println!("cargo:rustc-link-lib=dylib=m");
            if has_vulkan {
                println!("cargo:rustc-link-lib=dylib=vulkan");
            }
        }
    }
}

#[cfg(feature = "vendored")]
fn build_vendored() {
    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set by Cargo"),
    );
    let source_dir = non_empty_env("ROAR_SOURCE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.join("../../../core"));

    let cmake_lists = source_dir.join("CMakeLists.txt");
    if !cmake_lists.is_file() {
        panic!(
            "vendored build could not find '{}'. Set ROAR_SOURCE_DIR to Roar's `core/` directory.",
            cmake_lists.display()
        );
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is set by Cargo"));
    let build_dir = out_dir.join("roar-cmake-build");
    fs::create_dir_all(&build_dir).expect("create CMake build directory in OUT_DIR");

    let cmake = non_empty_env("CMAKE").unwrap_or_else(|| "cmake".to_owned());
    let jobs = non_empty_env("CMAKE_BUILD_PARALLEL_LEVEL")
        .or_else(|| non_empty_env("NUM_JOBS"))
        .unwrap_or_else(|| "8".to_owned());

    let mut configure = Command::new(&cmake);
    configure
        .arg("-S")
        .arg(&source_dir)
        .arg("-B")
        .arg(&build_dir)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .arg("-DROAR_BUILD_ENGINE=ON")
        .arg("-DROAR_BUILD_TESTS=OFF")
        .arg("-DROAR_BUILD_JVM=OFF");

    if non_empty_env("CMAKE_GENERATOR").is_none() && has_ninja() {
        configure.arg("-GNinja");
    }
    if let Some(tc_url) = non_empty_env("ROAR_TRANSCRIBE_URL") {
        configure.arg(format!("-DROAR_TRANSCRIBE_URL={tc_url}"));
    }
    if env_flag("ROAR_VULKAN") {
        configure.arg("-DROAR_VULKAN=ON");
    }

    let status = configure
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke `{cmake}`: {e}"));
    assert!(
        status.success(),
        "CMake configure failed for '{}'",
        source_dir.display()
    );

    let mut build = Command::new(&cmake);
    build
        .arg("--build")
        .arg(&build_dir)
        .arg("--target")
        .arg("roar_core")
        .arg("--parallel")
        .arg(&jobs)
        .env("CMAKE_BUILD_PARALLEL_LEVEL", &jobs);

    let status = build
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke `{cmake} --build`: {e}"));
    assert!(status.success(), "CMake build of `roar_core` failed");

    link_static_from_dir(&build_dir);
}

#[cfg(feature = "vendored")]
fn has_ninja() -> bool {
    Command::new("ninja")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}
