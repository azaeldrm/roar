//! x86_64 PC host-simulation transport that compiles and `dlopen`s `roar_dsp_skel.c`.
//!
//! Strictly excluded from Android builds so release `libroar.so` never contains `cc` logic.

#[cfg(all(unix, not(target_os = "android")))]
mod imp {
    use std::alloc::{alloc_zeroed, dealloc, Layout};
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::ptr::NonNull;
    use std::sync::{Arc, OnceLock};

    use roar_core::{RoarError, RoarResult};

    use crate::fastrpc::{remote_scalars_make, DspSlab, DspTransport, RemoteArg, RemoteBuf};

    const RTLD_NOW: c_int = 2;
    const RTLD_LOCAL: c_int = 0;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }

    type FnSkelInvoke = unsafe extern "C" fn(u64, u32, *mut RemoteArg) -> c_int;

    static COMPILED_SIM_SO: OnceLock<Result<PathBuf, String>> = OnceLock::new();

    struct SimHandle {
        invoke: FnSkelInvoke,
        handle: u64,
    }

    unsafe impl Send for SimHandle {}
    unsafe impl Sync for SimHandle {}

    struct HostSimSlab {
        _keep_alive: Arc<SimHandle>,
        ptr: NonNull<u8>,
        layout: Layout,
    }

    unsafe impl Send for HostSimSlab {}

    impl DspSlab for HostSimSlab {
        fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.size()) }
        }

        fn as_mut_slice(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
        }

        fn dsp_va(&self) -> u64 {
            self.ptr.as_ptr() as u64
        }

        fn len(&self) -> usize {
            self.layout.size()
        }
    }

    impl Drop for HostSimSlab {
        fn drop(&mut self) {
            unsafe {
                dealloc(self.ptr.as_ptr(), self.layout);
            }
        }
    }

    /// Compiles `engine/dsp/roar_dsp/roar_dsp_skel.c` once per process and drives it via `DspTransport`.
    pub struct HostSimTransport {
        inner: Arc<SimHandle>,
    }

    impl HostSimTransport {
        pub fn default_dsp_dir() -> PathBuf {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("..")
                .join("dsp")
                .join("roar_dsp")
        }

        pub fn open_default() -> RoarResult<Self> {
            Self::open(&Self::default_dsp_dir())
        }

        pub fn open(dsp_dir: &Path) -> RoarResult<Self> {
            let so_path = COMPILED_SIM_SO
                .get_or_init(|| compile_host_sim_so(dsp_dir))
                .as_ref()
                .map_err(|e| RoarError::backend(format!("host-sim compile failed: {e}")))?;

            let c_path = CString::new(so_path.to_string_lossy().as_bytes())
                .map_err(|_| RoarError::invalid_arg("host-sim: invalid .so path"))?;
            let lib = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if lib.is_null() {
                let err = unsafe { dlerror() };
                let msg = if err.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned()
                };
                return Err(RoarError::backend(format!(
                    "host-sim: dlopen({}) failed: {msg}",
                    so_path.display()
                )));
            }

            let sym = CString::new("roar_dsp_skel_handle_invoke").unwrap();
            let raw = unsafe { dlsym(lib, sym.as_ptr()) };
            if raw.is_null() {
                return Err(RoarError::backend(
                    "host-sim: missing symbol roar_dsp_skel_handle_invoke",
                ));
            }
            let invoke: FnSkelInvoke =
                unsafe { std::mem::transmute_copy::<*mut c_void, FnSkelInvoke>(&raw) };

            Ok(Self {
                inner: Arc::new(SimHandle { invoke, handle: 1 }),
            })
        }
    }

    fn compile_host_sim_so(dsp_dir: &Path) -> Result<PathBuf, String> {
        let src = dsp_dir.join("roar_dsp_skel.c");
        if !src.is_file() {
            return Err(format!("missing {}", src.display()));
        }
        let so_path =
            std::env::temp_dir().join(format!("libroar_dsp_skel_host_sim_{}.so", std::process::id()));
        let mut cmd = Command::new("cc");
        cmd.args([
            "-O2",
            "-shared",
            "-fPIC",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Wno-unused-function",
            "-Wno-psabi",
            "-Werror",
            "-DROAR_HMX_HOST_SIM=1",
            "-DROAR_HOST_UDMA_EMU=1",
        ]);
        if let Ok(extra) = std::env::var("ROAR_HOST_SIM_CFLAGS") {
            for tok in extra.split_whitespace() {
                cmd.arg(tok);
            }
        }
        let output = cmd
            .arg("-I")
            .arg(dsp_dir)
            .arg(&src)
            .arg("-o")
            .arg(&so_path)
            .arg("-lm")
            .output()
            .map_err(|e| format!("failed to spawn cc: {e}"))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("cc exited with {}:\n{stderr}", output.status));
        }
        Ok(so_path)
    }

    impl DspTransport for HostSimTransport {
        fn alloc_slab(&self, bytes: usize) -> RoarResult<Box<dyn DspSlab>> {
            let aligned = bytes.max(128).next_multiple_of(128);
            let layout = Layout::from_size_align(aligned, 128)
                .map_err(|_| RoarError::invalid_arg("host-sim: invalid slab layout"))?;
            let raw = unsafe { alloc_zeroed(layout) };
            let ptr = NonNull::new(raw).ok_or_else(|| {
                RoarError::new(
                    roar_core::DetailCode::OutOfMemory,
                    format!("host-sim: slab alloc({aligned}) failed"),
                )
            })?;
            Ok(Box::new(HostSimSlab {
                _keep_alive: Arc::clone(&self.inner),
                ptr,
                layout,
            }))
        }

        fn invoke(&self, method: u32, ins: &[&[u8]], outs: &mut [&mut [u8]]) -> RoarResult<()> {
            if method > 0x1f {
                return Err(RoarError::invalid_arg(format!(
                    "host-sim: method {method} exceeds 5-bit scalar limit"
                )));
            }
            if ins.len() > 0xff || outs.len() > 0xff {
                return Err(RoarError::invalid_arg("host-sim: too many FastRPC buffers"));
            }
            let mut args = Vec::with_capacity(ins.len() + outs.len());
            for buf in ins {
                args.push(RemoteArg {
                    buf: RemoteBuf {
                        pv: buf.as_ptr() as *mut c_void,
                        n_len: buf.len(),
                    },
                });
            }
            for buf in outs.iter_mut() {
                args.push(RemoteArg {
                    buf: RemoteBuf {
                        pv: buf.as_mut_ptr().cast(),
                        n_len: buf.len(),
                    },
                });
            }
            let sc = remote_scalars_make(method, ins.len() as u32, outs.len() as u32);
            let rc = unsafe { (self.inner.invoke)(self.inner.handle, sc, args.as_mut_ptr()) };
            if rc == 0 {
                Ok(())
            } else {
                Err(RoarError::backend(format!(
                    "host-sim: roar_dsp_skel_handle_invoke(method={method}) failed: {rc}"
                )))
            }
        }

        fn is_host_sim(&self) -> bool {
            true
        }

        fn is_process_shared(&self) -> bool {
            true
        }

        fn dsp_arch(&self) -> u32 {
            75
        }
    }
}

#[cfg(all(unix, not(target_os = "android")))]
pub use imp::HostSimTransport;
