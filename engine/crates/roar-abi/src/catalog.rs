use std::ffi::{c_char, CStr, CString};
use std::mem::size_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::OnceLock;

use roar_core::catalog::MODELS;

use crate::types::{
    write_sized_struct, RoarModelInfo, MODEL_INFO_V010_SIZE, ROAR_ERR_INVALID_ARG,
};

struct ModelCStrings {
    id: CString,
    name: CString,
    file_name: CString,
    sha256: CString,
    url: CString,
}

fn catalog_cstrings() -> &'static [ModelCStrings] {
    static CACHE: OnceLock<Box<[ModelCStrings]>> = OnceLock::new();
    CACHE.get_or_init(|| {
        MODELS
            .iter()
            .map(|m| ModelCStrings {
                id: CString::new(m.id).expect("catalog id contains NUL"),
                name: CString::new(m.name).expect("catalog name contains NUL"),
                file_name: CString::new(m.file_name).expect("catalog file_name contains NUL"),
                sha256: CString::new(m.sha256).expect("catalog sha256 contains NUL"),
                url: CString::new(m.url).expect("catalog url contains NUL"),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice()
    })
}

fn build_model_info(index: usize) -> RoarModelInfo {
    let entry = &MODELS[index];
    let cstrs = &catalog_cstrings()[index];
    RoarModelInfo {
        struct_size: size_of::<RoarModelInfo>(),
        id: cstrs.id.as_ptr(),
        name: cstrs.name.as_ptr(),
        file_name: cstrs.file_name.as_ptr(),
        size: entry.size,
        sha256: cstrs.sha256.as_ptr(),
        url: cstrs.url.as_ptr(),
        gpu: entry.gpu,
        hints: entry.hints,
        strict: entry.strict,
        npu: entry.npu,
        npu_decoder: entry.npu_decoder as i32,
        gpu_backend: entry.gpu_backend as i32,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_model_info_init_sized(info: *mut RoarModelInfo, struct_size: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if info.is_null() || struct_size == 0 {
            return;
        }
        unsafe {
            ptr::write_bytes(info as *mut u8, 0, struct_size);
            if struct_size >= size_of::<usize>() {
                *(info as *mut usize) = struct_size;
            }
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_model_info_init(info: *mut RoarModelInfo) {
    unsafe {
        roar_model_info_init_sized(info, MODEL_INFO_V010_SIZE);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_model_count() -> i32 {
    catch_unwind(AssertUnwindSafe(|| MODELS.len() as i32)).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_model_at(index: i32, out: *mut RoarModelInfo) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if index < 0 || (index as usize) >= MODELS.len() {
            return ROAR_ERR_INVALID_ARG;
        }
        let info = build_model_info(index as usize);
        unsafe { write_sized_struct(&info, out) }
    }))
    .unwrap_or(ROAR_ERR_INVALID_ARG)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_model_find(id: *const c_char, out: *mut RoarModelInfo) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if id.is_null() || out.is_null() {
            return ROAR_ERR_INVALID_ARG;
        }
        let caller_size = unsafe { *(out as *const usize) };
        if caller_size < size_of::<usize>() {
            return ROAR_ERR_INVALID_ARG;
        }
        let target = unsafe { CStr::from_ptr(id) };
        for (i, entry) in MODELS.iter().enumerate() {
            if entry.id.as_bytes() == target.to_bytes() {
                let info = build_model_info(i);
                return unsafe { write_sized_struct(&info, out) };
            }
        }
        ROAR_ERR_INVALID_ARG
    }))
    .unwrap_or(ROAR_ERR_INVALID_ARG)
}
