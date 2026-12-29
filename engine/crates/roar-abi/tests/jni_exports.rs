//! Verifies the pure-Rust JNI vtable layout against real JDK/NDK `jni.h` and checks
//! `libroar.so` exported symbols with and without `--features jni`.

#[cfg(feature = "jni")]
mod jni_tests {
    use std::collections::BTreeSet;
    use std::mem::{offset_of, size_of};
    use std::path::PathBuf;
    use std::process::Command;

    use roar::jni::sys::{JNINativeInterface, JNI_ABORT, JNI_FALSE, JNI_TRUE, JNI_VERSION_1_6};

    fn find_libroar_so() -> Option<PathBuf> {
        let exe = std::env::current_exe().ok()?;
        let mut dir = exe.parent();
        while let Some(d) = dir {
            let candidate = d.join("libroar.so");
            if candidate.exists() {
                return Some(candidate);
            }
            if d.file_name().is_some_and(|n| n == "target" || n == "tmp") {
                break;
            }
            dir = d.parent();
        }
        None
    }

    fn verify_against_header(
        cc_bin: &str,
        include_dirs: &[PathBuf],
        label: &str,
        ndk_struct: bool,
        compile_only: bool,
    ) {
        let out_dir =
            PathBuf::from(std::env::var("CARGO_TARGET_TMPDIR").unwrap_or_else(|_| "/tmp".into()));
        let c_src = out_dir.join(format!("roar_jni_layout_{label}.c"));
        let c_out = out_dir.join(if compile_only {
            format!("roar_jni_layout_{label}.o")
        } else {
            format!("roar_jni_layout_{label}")
        });

        let typedef_line = if ndk_struct {
            "typedef struct JNINativeInterface NativeIface;"
        } else {
            "typedef struct JNINativeInterface_ NativeIface;"
        };

        let size_check = if ndk_struct {
            format!(
                "_Static_assert(sizeof(NativeIface) == {sz}, \"sizeof(JNINativeInterface) mismatch\");",
                sz = size_of::<JNINativeInterface>()
            )
        } else {
            // JDK 9+ appends GetModule after GetObjectRefType; verify prefix ends cleanly.
            format!(
                "_Static_assert(sizeof(NativeIface) >= {sz}, \"sizeof(JNINativeInterface_) too small\");",
                sz = size_of::<JNINativeInterface>()
            )
        };

        let program = format!(
            r#"
#include <stddef.h>
#include <jni.h>

{typedef_line}

#define CHECK_OFF(f, expected) _Static_assert(offsetof(NativeIface, f) == (expected), "offsetof(" #f ") mismatch")
#define CHECK_CONST(name, expected) _Static_assert((name) == (expected), #name " mismatch")

CHECK_CONST(JNI_VERSION_1_6, {jni_ver});
CHECK_CONST(JNI_FALSE, {jni_false});
CHECK_CONST(JNI_TRUE, {jni_true});
CHECK_CONST(JNI_ABORT, {jni_abort});

CHECK_OFF(reserved0, {off_reserved0});
CHECK_OFF(GetVersion, {off_get_version});
CHECK_OFF(FindClass, {off_find_class});
CHECK_OFF(ThrowNew, {off_throw_new});
CHECK_OFF(NewGlobalRef, {off_new_global_ref});
CHECK_OFF(DeleteLocalRef, {off_delete_local_ref});
CHECK_OFF(NewStringUTF, {off_new_string_utf});
CHECK_OFF(GetStringUTFChars, {off_get_string_utf_chars});
CHECK_OFF(ReleaseStringUTFChars, {off_release_string_utf_chars});
CHECK_OFF(GetArrayLength, {off_get_array_length});
CHECK_OFF(NewObjectArray, {off_new_object_array});
CHECK_OFF(SetObjectArrayElement, {off_set_object_array_element});
CHECK_OFF(NewByteArray, {off_new_byte_array});
CHECK_OFF(NewIntArray, {off_new_int_array});
CHECK_OFF(GetByteArrayElements, {off_get_byte_array_elements});
CHECK_OFF(GetShortArrayElements, {off_get_short_array_elements});
CHECK_OFF(GetFloatArrayElements, {off_get_float_array_elements});
CHECK_OFF(ReleaseByteArrayElements, {off_release_byte_array_elements});
CHECK_OFF(ReleaseShortArrayElements, {off_release_short_array_elements});
CHECK_OFF(ReleaseFloatArrayElements, {off_release_float_array_elements});
CHECK_OFF(GetByteArrayRegion, {off_get_byte_array_region});
CHECK_OFF(GetLongArrayRegion, {off_get_long_array_region});
CHECK_OFF(SetByteArrayRegion, {off_set_byte_array_region});
CHECK_OFF(SetIntArrayRegion, {off_set_int_array_region});
CHECK_OFF(SetLongArrayRegion, {off_set_long_array_region});
CHECK_OFF(SetFloatArrayRegion, {off_set_float_array_region});
CHECK_OFF(ExceptionCheck, {off_exception_check});
CHECK_OFF(GetDirectBufferAddress, {off_get_direct_buffer_address});
CHECK_OFF(GetDirectBufferCapacity, {off_get_direct_buffer_capacity});
CHECK_OFF(GetObjectRefType, {off_get_object_ref_type});

{size_check}

int main(void) {{ return 0; }}
"#,
            jni_ver = JNI_VERSION_1_6,
            jni_false = JNI_FALSE,
            jni_true = JNI_TRUE,
            jni_abort = JNI_ABORT,
            off_reserved0 = offset_of!(JNINativeInterface, reserved0),
            off_get_version = offset_of!(JNINativeInterface, GetVersion),
            off_find_class = offset_of!(JNINativeInterface, FindClass),
            off_throw_new = offset_of!(JNINativeInterface, ThrowNew),
            off_new_global_ref = offset_of!(JNINativeInterface, NewGlobalRef),
            off_delete_local_ref = offset_of!(JNINativeInterface, DeleteLocalRef),
            off_new_string_utf = offset_of!(JNINativeInterface, NewStringUTF),
            off_get_string_utf_chars = offset_of!(JNINativeInterface, GetStringUTFChars),
            off_release_string_utf_chars = offset_of!(JNINativeInterface, ReleaseStringUTFChars),
            off_get_array_length = offset_of!(JNINativeInterface, GetArrayLength),
            off_new_object_array = offset_of!(JNINativeInterface, NewObjectArray),
            off_set_object_array_element = offset_of!(JNINativeInterface, SetObjectArrayElement),
            off_new_byte_array = offset_of!(JNINativeInterface, NewByteArray),
            off_new_int_array = offset_of!(JNINativeInterface, NewIntArray),
            off_get_byte_array_elements = offset_of!(JNINativeInterface, GetByteArrayElements),
            off_get_short_array_elements = offset_of!(JNINativeInterface, GetShortArrayElements),
            off_get_float_array_elements = offset_of!(JNINativeInterface, GetFloatArrayElements),
            off_release_byte_array_elements =
                offset_of!(JNINativeInterface, ReleaseByteArrayElements),
            off_release_short_array_elements =
                offset_of!(JNINativeInterface, ReleaseShortArrayElements),
            off_release_float_array_elements =
                offset_of!(JNINativeInterface, ReleaseFloatArrayElements),
            off_get_byte_array_region = offset_of!(JNINativeInterface, GetByteArrayRegion),
            off_get_long_array_region = offset_of!(JNINativeInterface, GetLongArrayRegion),
            off_set_byte_array_region = offset_of!(JNINativeInterface, SetByteArrayRegion),
            off_set_int_array_region = offset_of!(JNINativeInterface, SetIntArrayRegion),
            off_set_long_array_region = offset_of!(JNINativeInterface, SetLongArrayRegion),
            off_set_float_array_region = offset_of!(JNINativeInterface, SetFloatArrayRegion),
            off_exception_check = offset_of!(JNINativeInterface, ExceptionCheck),
            off_get_direct_buffer_address = offset_of!(JNINativeInterface, GetDirectBufferAddress),
            off_get_direct_buffer_capacity = offset_of!(JNINativeInterface, GetDirectBufferCapacity),
            off_get_object_ref_type = offset_of!(JNINativeInterface, GetObjectRefType),
            size_check = size_check,
        );

        std::fs::write(&c_src, program).expect("write JNI layout check C source");
        let mut cmd = Command::new(cc_bin);
        cmd.arg("-std=c11");
        for dir in include_dirs {
            cmd.arg("-I").arg(dir);
        }
        if compile_only {
            cmd.arg("-c");
        }
        cmd.arg("-o").arg(&c_out).arg(&c_src);
        let cc_out = cmd.output().expect("run C compiler");
        assert!(
            cc_out.status.success(),
            "cc ({label}) failed: {}",
            String::from_utf8_lossy(&cc_out.stderr)
        );
        if !compile_only {
            let run_out = Command::new(&c_out).output().expect("run JNI layout check");
            assert!(
                run_out.status.success(),
                "JNI layout mismatch ({label}): {}",
                String::from_utf8_lossy(&run_out.stderr)
            );
        }
        let _ = std::fs::remove_file(&c_src);
        let _ = std::fs::remove_file(&c_out);
    }

    #[test]
    fn jni_vtable_offsets_match_system_jdk_header() {
        let jdk_root = PathBuf::from("/usr/lib/jvm/java-17-openjdk-amd64/include");
        let jdk_dirs = if jdk_root.join("jni.h").exists() {
            vec![jdk_root.clone(), jdk_root.join("linux")]
        } else if let Ok(java_home) = std::env::var("JAVA_HOME") {
            let p = PathBuf::from(java_home).join("include");
            vec![p.clone(), p.join("linux")]
        } else {
            panic!("no JDK jni.h found for JNI vtable verification");
        };
        verify_against_header("cc", &jdk_dirs, "jdk", false, false);

        // Also check against Android NDK jni.h via its own aarch64 clang when installed locally.
        if let Ok(home) = std::env::var("HOME") {
            let ndk_clang = PathBuf::from(home).join(
                "Android/Sdk/ndk/27.1.12297006/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang",
            );
            if ndk_clang.exists() {
                verify_against_header(ndk_clang.to_str().unwrap(), &[], "ndk", true, true);
            }
        }
    }

    #[test]
    fn jni_on_load_returns_version_1_6() {
        let ver = unsafe { roar::jni::JNI_OnLoad(std::ptr::null_mut(), std::ptr::null_mut()) };
        assert_eq!(ver, JNI_VERSION_1_6);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cdylib_exports_exact_jni_and_roar_symbols() {
        let so_path = find_libroar_so().expect(
            "expected cdylib libroar.so (build with cargo build -p roar-abi --features jni)",
        );

        let nm_out = Command::new("nm")
            .args(["-D", "--defined-only"])
            .arg(&so_path)
            .output()
            .expect("run nm");
        assert!(nm_out.status.success(), "nm failed");

        let mut jni_exported = BTreeSet::new();
        for line in String::from_utf8_lossy(&nm_out.stdout).lines() {
            let mut parts = line.split_whitespace();
            let Some(_addr) = parts.next() else { continue };
            let Some(kind) = parts.next() else { continue };
            let Some(sym) = parts.next() else { continue };
            if kind == "T" {
                assert!(
                    sym.starts_with("roar_")
                        || sym.starts_with("Java_dev_azaeldrm_roar_")
                        || sym == "JNI_OnLoad",
                    "unexpected exported text symbol in {}: {sym}",
                    so_path.display()
                );
                if sym == "JNI_OnLoad" || sym.starts_with("Java_") {
                    jni_exported.insert(sym.to_string());
                }
            }
        }

        let expected_jni: BTreeSet<String> = [
            "JNI_OnLoad",
            // Core (28)
            "Java_dev_azaeldrm_roar_Core_chunkerCreate",
            "Java_dev_azaeldrm_roar_Core_chunkerFree",
            "Java_dev_azaeldrm_roar_Core_chunkerFeed",
            "Java_dev_azaeldrm_roar_Core_chunkerCapture",
            "Java_dev_azaeldrm_roar_Core_chunkerFinish",
            "Java_dev_azaeldrm_roar_Core_chunkerSpeechSpan",
            "Java_dev_azaeldrm_roar_Core_chunkerDescribe",
            "Java_dev_azaeldrm_roar_Core_pcmToFloat",
            "Java_dev_azaeldrm_roar_Core_split",
            "Java_dev_azaeldrm_roar_Core_piecesCount",
            "Java_dev_azaeldrm_roar_Core_piecesGet",
            "Java_dev_azaeldrm_roar_Core_piecesCopy",
            "Java_dev_azaeldrm_roar_Core_piecesFree",
            "Java_dev_azaeldrm_roar_Core_mergeTexts",
            "Java_dev_azaeldrm_roar_Core_wavSamples",
            "Java_dev_azaeldrm_roar_Core_wavRead",
            "Java_dev_azaeldrm_roar_Core_wavEncode",
            "Java_dev_azaeldrm_roar_Core_threadsFor",
            "Java_dev_azaeldrm_roar_Core_liveCreate",
            "Java_dev_azaeldrm_roar_Core_liveFree",
            "Java_dev_azaeldrm_roar_Core_liveFeed",
            "Java_dev_azaeldrm_roar_Core_liveFeedFloat",
            "Java_dev_azaeldrm_roar_Core_liveFeedBuffer",
            "Java_dev_azaeldrm_roar_Core_liveFinish",
            "Java_dev_azaeldrm_roar_Core_liveNext",
            "Java_dev_azaeldrm_roar_Core_liveAudio",
            "Java_dev_azaeldrm_roar_Core_liveAccept",
            "Java_dev_azaeldrm_roar_Core_liveText",
            // SpeechCpu (9)
            "Java_dev_azaeldrm_roar_SpeechCpu_nativeLoad",
            "Java_dev_azaeldrm_roar_SpeechCpu_nativeOutOfMemory",
            "Java_dev_azaeldrm_roar_SpeechCpu_nativeFree",
            "Java_dev_azaeldrm_roar_SpeechCpu_nativeTranscribe",
            "Java_dev_azaeldrm_roar_SpeechCpu_nativeLastDetectedLanguage",
            "Java_dev_azaeldrm_roar_SpeechCpu_nativeLastEncMs",
            "Java_dev_azaeldrm_roar_SpeechCpu_nativeLastDecMs",
            "Java_dev_azaeldrm_roar_SpeechCpu_abort",
            "Java_dev_azaeldrm_roar_SpeechCpu_lastStatus",
            // SpeechVulkan (10)
            "Java_dev_azaeldrm_roar_SpeechVulkan_nativeProbeGpu",
            "Java_dev_azaeldrm_roar_SpeechVulkan_nativeLoad",
            "Java_dev_azaeldrm_roar_SpeechVulkan_nativeOutOfMemory",
            "Java_dev_azaeldrm_roar_SpeechVulkan_nativeFree",
            "Java_dev_azaeldrm_roar_SpeechVulkan_nativeTranscribe",
            "Java_dev_azaeldrm_roar_SpeechVulkan_nativeLastDetectedLanguage",
            "Java_dev_azaeldrm_roar_SpeechVulkan_nativeLastEncMs",
            "Java_dev_azaeldrm_roar_SpeechVulkan_nativeLastDecMs",
            "Java_dev_azaeldrm_roar_SpeechVulkan_abort",
            "Java_dev_azaeldrm_roar_SpeechVulkan_lastStatus",
            // SpeechHexagon (9)
            "Java_dev_azaeldrm_roar_SpeechHexagon_nativeLoad",
            "Java_dev_azaeldrm_roar_SpeechHexagon_nativeOutOfMemory",
            "Java_dev_azaeldrm_roar_SpeechHexagon_nativeFree",
            "Java_dev_azaeldrm_roar_SpeechHexagon_nativeTranscribe",
            "Java_dev_azaeldrm_roar_SpeechHexagon_nativeLastDetectedLanguage",
            "Java_dev_azaeldrm_roar_SpeechHexagon_nativeLastEncMs",
            "Java_dev_azaeldrm_roar_SpeechHexagon_nativeLastDecMs",
            "Java_dev_azaeldrm_roar_SpeechHexagon_abort",
            "Java_dev_azaeldrm_roar_SpeechHexagon_lastStatus",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let missing: Vec<_> = expected_jni.difference(&jni_exported).collect();
        let extra: Vec<_> = jni_exported.difference(&expected_jni).collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "JNI export mismatch in {}: missing={missing:?} extra={extra:?}",
            so_path.display()
        );
    }

    #[test]
    fn fake_env_round_trip_chunker_and_cpu_state() {
        use std::ffi::{c_char, CStr};
        use std::ptr;

        use roar::jni::core::{
            Java_dev_azaeldrm_roar_Core_chunkerCreate,
            Java_dev_azaeldrm_roar_Core_chunkerDescribe,
            Java_dev_azaeldrm_roar_Core_chunkerFree,
        };
        use roar::jni::engine::{
            Java_dev_azaeldrm_roar_SpeechCpu_lastStatus,
            Java_dev_azaeldrm_roar_SpeechCpu_nativeOutOfMemory,
        };
        use roar::jni::sys::{jobject, jstring, JNIEnv};

        use std::sync::{Mutex, OnceLock};

        fn last_str() -> &'static Mutex<String> {
            static LAST: OnceLock<Mutex<String>> = OnceLock::new();
            LAST.get_or_init(|| Mutex::new(String::new()))
        }

        unsafe extern "system" fn fake_new_string_utf(_env: JNIEnv, utf: *const c_char) -> jstring {
            unsafe {
                let s = CStr::from_ptr(utf).to_string_lossy().into_owned();
                *last_str().lock().unwrap() = s;
                std::ptr::dangling_mut()
            }
        }
        unsafe extern "system" fn fake_exception_check(_env: JNIEnv) -> u8 {
            JNI_FALSE
        }
        unsafe extern "system" fn fake_find_class(
            _env: JNIEnv,
            _name: *const c_char,
        ) -> jobject {
            ptr::null_mut()
        }
        unsafe extern "system" fn fake_throw_new(
            _env: JNIEnv,
            _cls: jobject,
            _msg: *const c_char,
        ) -> i32 {
            0
        }
        unsafe extern "system" fn fake_delete_local_ref(_env: JNIEnv, _obj: jobject) {}
        unsafe extern "system" fn fake_new_global_ref(_env: JNIEnv, obj: jobject) -> jobject {
            obj
        }
        unsafe extern "system" fn fake_get_str_utf(
            _env: JNIEnv,
            _s: jstring,
            _c: *mut u8,
        ) -> *const c_char {
            ptr::null()
        }
        unsafe extern "system" fn fake_rel_str_utf(
            _env: JNIEnv,
            _s: jstring,
            _c: *const c_char,
        ) {
        }
        unsafe extern "system" fn fake_get_arr_len(_env: JNIEnv, _a: jobject) -> i32 {
            0
        }
        unsafe extern "system" fn fake_new_obj_arr(
            _env: JNIEnv,
            _l: i32,
            _c: jobject,
            _i: jobject,
        ) -> jobject {
            ptr::null_mut()
        }
        unsafe extern "system" fn fake_set_obj_elem(
            _env: JNIEnv,
            _a: jobject,
            _i: i32,
            _v: jobject,
        ) {
        }
        unsafe extern "system" fn fake_new_prim_arr(_env: JNIEnv, _l: i32) -> jobject {
            ptr::null_mut()
        }
        unsafe extern "system" fn fake_get_byte_elems(
            _env: JNIEnv,
            _a: jobject,
            _c: *mut u8,
        ) -> *mut i8 {
            ptr::null_mut()
        }
        unsafe extern "system" fn fake_get_short_elems(
            _env: JNIEnv,
            _a: jobject,
            _c: *mut u8,
        ) -> *mut i16 {
            ptr::null_mut()
        }
        unsafe extern "system" fn fake_get_float_elems(
            _env: JNIEnv,
            _a: jobject,
            _c: *mut u8,
        ) -> *mut f32 {
            ptr::null_mut()
        }
        unsafe extern "system" fn fake_rel_byte_elems(
            _env: JNIEnv,
            _a: jobject,
            _e: *mut i8,
            _m: i32,
        ) {
        }
        unsafe extern "system" fn fake_rel_short_elems(
            _env: JNIEnv,
            _a: jobject,
            _e: *mut i16,
            _m: i32,
        ) {
        }
        unsafe extern "system" fn fake_rel_float_elems(
            _env: JNIEnv,
            _a: jobject,
            _e: *mut f32,
            _m: i32,
        ) {
        }
        unsafe extern "system" fn fake_get_byte_reg(
            _env: JNIEnv,
            _a: jobject,
            _s: i32,
            _l: i32,
            _b: *mut i8,
        ) {
        }
        unsafe extern "system" fn fake_get_long_reg(
            _env: JNIEnv,
            _a: jobject,
            _s: i32,
            _l: i32,
            _b: *mut i64,
        ) {
        }
        unsafe extern "system" fn fake_set_byte_reg(
            _env: JNIEnv,
            _a: jobject,
            _s: i32,
            _l: i32,
            _b: *const i8,
        ) {
        }
        unsafe extern "system" fn fake_set_int_reg(
            _env: JNIEnv,
            _a: jobject,
            _s: i32,
            _l: i32,
            _b: *const i32,
        ) {
        }
        unsafe extern "system" fn fake_set_long_reg(
            _env: JNIEnv,
            _a: jobject,
            _s: i32,
            _l: i32,
            _b: *const i64,
        ) {
        }
        unsafe extern "system" fn fake_set_float_reg(
            _env: JNIEnv,
            _a: jobject,
            _s: i32,
            _l: i32,
            _b: *const f32,
        ) {
        }
        unsafe extern "system" fn fake_get_buf_addr(
            _env: JNIEnv,
            _b: jobject,
        ) -> *mut std::ffi::c_void {
            ptr::null_mut()
        }
        unsafe extern "system" fn fake_get_buf_cap(_env: JNIEnv, _b: jobject) -> i64 {
            -1
        }

        let mut table_uninit = std::mem::MaybeUninit::<JNINativeInterface>::zeroed();
        let table = unsafe {
            let p = table_uninit.as_mut_ptr();
            (*p).FindClass = fake_find_class;
            (*p).ThrowNew = fake_throw_new;
            (*p).NewGlobalRef = fake_new_global_ref;
            (*p).DeleteLocalRef = fake_delete_local_ref;
            (*p).NewStringUTF = fake_new_string_utf;
            (*p).GetStringUTFChars = fake_get_str_utf;
            (*p).ReleaseStringUTFChars = fake_rel_str_utf;
            (*p).GetArrayLength = fake_get_arr_len;
            (*p).NewObjectArray = fake_new_obj_arr;
            (*p).SetObjectArrayElement = fake_set_obj_elem;
            (*p).NewByteArray = fake_new_prim_arr;
            (*p).NewIntArray = fake_new_prim_arr;
            (*p).GetByteArrayElements = fake_get_byte_elems;
            (*p).GetShortArrayElements = fake_get_short_elems;
            (*p).GetFloatArrayElements = fake_get_float_elems;
            (*p).ReleaseByteArrayElements = fake_rel_byte_elems;
            (*p).ReleaseShortArrayElements = fake_rel_short_elems;
            (*p).ReleaseFloatArrayElements = fake_rel_float_elems;
            (*p).GetByteArrayRegion = fake_get_byte_reg;
            (*p).GetLongArrayRegion = fake_get_long_reg;
            (*p).SetByteArrayRegion = fake_set_byte_reg;
            (*p).SetIntArrayRegion = fake_set_int_reg;
            (*p).SetLongArrayRegion = fake_set_long_reg;
            (*p).SetFloatArrayRegion = fake_set_float_reg;
            (*p).ExceptionCheck = fake_exception_check;
            (*p).GetDirectBufferAddress = fake_get_buf_addr;
            (*p).GetDirectBufferCapacity = fake_get_buf_cap;
            table_uninit.assume_init()
        };

        let mut fn_ptr: *const JNINativeInterface = &table;
        let env: JNIEnv = &mut fn_ptr;

        unsafe {
            let handle = Java_dev_azaeldrm_roar_Core_chunkerCreate(env, ptr::null_mut(), 2000);
            assert_ne!(handle, 0);
            let desc = Java_dev_azaeldrm_roar_Core_chunkerDescribe(env, ptr::null_mut(), handle);
            assert!(!desc.is_null());
            assert!(
                !last_str().lock().unwrap().is_empty(),
                "expected non-empty chunker description"
            );
            Java_dev_azaeldrm_roar_Core_chunkerFree(env, ptr::null_mut(), handle);

            let oom = Java_dev_azaeldrm_roar_SpeechCpu_nativeOutOfMemory(env, ptr::null_mut());
            assert_eq!(oom, JNI_FALSE);
            let st = Java_dev_azaeldrm_roar_SpeechCpu_lastStatus(env, ptr::null_mut());
            assert!(!st.is_null());
            assert_eq!(last_str().lock().unwrap().as_str(), "ok");
        }
    }
}

#[cfg(all(not(feature = "jni"), target_os = "linux"))]
#[test]
fn non_jni_cdylib_exports_zero_jni_symbols() {
    use std::path::PathBuf;
    use std::process::Command;

    let exe = std::env::current_exe().expect("current_exe");
    let mut so_path: Option<PathBuf> = None;
    let mut dir = exe.parent();
    while let Some(d) = dir {
        let candidate = d.join("libroar.so");
        if candidate.exists() {
            so_path = Some(candidate);
            break;
        }
        if d.file_name().is_some_and(|n| n == "target" || n == "tmp") {
            break;
        }
        dir = d.parent();
    }
    let Some(so_path) = so_path else {
        eprintln!("skipping non-JNI nm check: libroar.so not found");
        return;
    };

    let nm_out = Command::new("nm")
        .args(["-D", "--defined-only"])
        .arg(&so_path)
        .output()
        .expect("run nm");
    assert!(nm_out.status.success(), "nm failed");

    for line in String::from_utf8_lossy(&nm_out.stdout).lines() {
        let mut parts = line.split_whitespace();
        let Some(_addr) = parts.next() else { continue };
        let Some(kind) = parts.next() else { continue };
        let Some(sym) = parts.next() else { continue };
        if kind == "T" {
            assert!(
                sym != "JNI_OnLoad" && !sym.starts_with("Java_"),
                "JNI symbol leaked into non-JNI build {}: {sym}",
                so_path.display()
            );
        }
    }
}
