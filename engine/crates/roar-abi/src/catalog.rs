use std::ffi::{c_char, CStr, CString};
use std::mem::size_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::OnceLock;

use roar_core::catalog::MODELS;

use crate::types::{
    init_sized_with_default, write_sized_struct, RoarModelInfo, ROAR_ERR_INVALID_USE,
};
use crate::{clear_last_error, set_last_error};

struct ModelCStrings {
    id: CString,
    name: CString,
    family: CString,
    license: CString,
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
                family: CString::new(m.family).expect("catalog family contains NUL"),
                license: CString::new(m.license).expect("catalog license contains NUL"),
                file_name: CString::new(m.file_name).expect("catalog file_name contains NUL"),
                sha256: CString::new(m.sha256).expect("catalog sha256 contains NUL"),
                url: CString::new(m.url).expect("catalog url contains NUL"),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice()
    })
}

pub(crate) fn build_catalog_model_info(index: usize) -> RoarModelInfo {
    let entry = &MODELS[index];
    let cstrs = &catalog_cstrings()[index];
    RoarModelInfo {
        struct_size: size_of::<RoarModelInfo>(),
        id: cstrs.id.as_ptr(),
        name: cstrs.name.as_ptr(),
        family: cstrs.family.as_ptr(),
        license: cstrs.license.as_ptr(),
        memory_bytes: 0,
        file_name: cstrs.file_name.as_ptr(),
        size: entry.size,
        sha256: cstrs.sha256.as_ptr(),
        url: cstrs.url.as_ptr(),
        gpu: entry.gpu,
        hints: entry.hints,
        strict: entry.strict,
        npu: entry.npu,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_model_info_init(p: *mut RoarModelInfo, struct_size: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let defaults = RoarModelInfo::default();
        unsafe { init_sized_with_default(p, struct_size, &defaults) };
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_model_count() -> i32 {
    catch_unwind(AssertUnwindSafe(|| MODELS.len() as i32)).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_model_at(index: i32, out: *mut RoarModelInfo) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if index < 0 || (index as usize) >= MODELS.len() {
            set_last_error("model index out of range");
            return ROAR_ERR_INVALID_USE;
        }
        let info = build_catalog_model_info(index as usize);
        let st = unsafe { write_sized_struct(&info, out) };
        if st == 0 {
            clear_last_error();
        } else {
            set_last_error("invalid model_info output buffer");
        }
        st
    }))
    .unwrap_or_else(|_| {
        set_last_error("unexpected internal error in roar_model_at");
        crate::types::ROAR_ERR_INTERNAL
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_model_find(id: *const c_char, out: *mut RoarModelInfo) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if id.is_null() || out.is_null() {
            set_last_error("null id or output buffer");
            return ROAR_ERR_INVALID_USE;
        }
        let caller_size = unsafe { *(out as *const usize) };
        if caller_size < size_of::<usize>() {
            set_last_error("invalid model_info struct_size");
            return ROAR_ERR_INVALID_USE;
        }
        let target = unsafe { CStr::from_ptr(id) };
        for (i, entry) in MODELS.iter().enumerate() {
            if entry.id.as_bytes() == target.to_bytes() {
                let info = build_catalog_model_info(i);
                let st = unsafe { write_sized_struct(&info, out) };
                if st == 0 {
                    clear_last_error();
                } else {
                    set_last_error("invalid model_info output buffer");
                }
                return st;
            }
        }
        set_last_error("model id not found");
        ROAR_ERR_INVALID_USE
    }))
    .unwrap_or_else(|_| {
        set_last_error("unexpected internal error in roar_model_find");
        crate::types::ROAR_ERR_INTERNAL
    })
}
