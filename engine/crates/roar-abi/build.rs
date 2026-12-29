use std::env;
use std::path::PathBuf;

fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" || target_os == "android" {
        let manifest_dir =
            PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR missing"));
        let jni_enabled = env::var_os("CARGO_FEATURE_JNI").is_some();
        let map_name = if jni_enabled {
            "roar_jni.map"
        } else {
            "roar.map"
        };
        let map_path = manifest_dir
            .join(map_name)
            .canonicalize()
            .unwrap_or_else(|e| panic!("failed to locate {map_name}: {e}"));
        println!("cargo:rerun-if-changed={}", map_path.display());
        println!(
            "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
            map_path.display()
        );
        println!("cargo:rustc-cdylib-link-arg=-Wl,-Bsymbolic");
        if target_os == "android" {
            println!("cargo:rustc-cdylib-link-arg=-Wl,-z,max-page-size=16384");
            println!("cargo:rustc-cdylib-link-arg=-Wl,-z,common-page-size=16384");
        }
    }
}
