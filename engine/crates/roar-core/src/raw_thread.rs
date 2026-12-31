//! Lightweight joinable thread helper using `pthread_create`/`pthread_join` on Unix.
//!
//! Calling Rust's `std::thread::spawn` / `std::thread::scope` pulls in `libstd`'s
//! `Thread::new::thread_start`, which unconditionally references `prctl(PR_SET_NAME)` on Android.
//! Roar's AAR policy bans `prctl` from `libroar.so` dynamic imports, so production code uses this
//! minimal POSIX wrapper on Unix (and falls back to `std::thread` on non-Unix hosts).

#[cfg(unix)]
use std::ffi::{c_int, c_void};
#[cfg(unix)]
use std::panic::{catch_unwind, AssertUnwindSafe};

#[cfg(unix)]
unsafe extern "C" {
    fn pthread_create(
        thread: *mut usize,
        attr: *const c_void,
        start_routine: extern "C" fn(*mut c_void) -> *mut c_void,
        arg: *mut c_void,
    ) -> c_int;
    fn pthread_join(thread: usize, retval: *mut *mut c_void) -> c_int;
    fn pthread_detach(thread: usize) -> c_int;
}

/// Joinable OS thread handle that does not import `prctl` on Android.
pub struct RawThread {
    #[cfg(unix)]
    handle: Option<usize>,
    #[cfg(not(unix))]
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(unix)]
extern "C" fn trampoline(arg: *mut c_void) -> *mut c_void {
    let boxed: Box<Box<dyn FnOnce() + Send>> = unsafe { Box::from_raw(arg.cast()) };
    let _ = catch_unwind(AssertUnwindSafe(move || {
        boxed();
    }));
    std::ptr::null_mut()
}

impl RawThread {
    /// Spawns a new OS thread executing `f`.
    pub fn spawn<F>(f: F) -> std::io::Result<Self>
    where
        F: FnOnce() + Send + 'static,
    {
        #[cfg(unix)]
        {
            let closure: Box<dyn FnOnce() + Send> = Box::new(f);
            let raw = Box::into_raw(Box::new(closure)).cast::<c_void>();
            let mut tid: usize = 0;
            let rc = unsafe { pthread_create(&mut tid, std::ptr::null(), trampoline, raw) };
            if rc != 0 {
                // Reclaim closure allocation if thread creation failed.
                let _ = unsafe { Box::from_raw(raw.cast::<Box<dyn FnOnce() + Send>>()) };
                return Err(std::io::Error::from_raw_os_error(rc));
            }
            Ok(Self { handle: Some(tid) })
        }
        #[cfg(not(unix))]
        {
            Ok(Self {
                handle: Some(std::thread::spawn(f)),
            })
        }
    }

    /// Spawns a detached OS thread executing `f` (never imports `prctl` on Android).
    pub fn spawn_detached<F>(f: F) -> std::io::Result<()>
    where
        F: FnOnce() + Send + 'static,
    {
        let h = Self::spawn(f)?;
        h.detach();
        Ok(())
    }

    /// Detaches the thread so `Drop` will not block in `pthread_join`.
    pub fn detach(mut self) {
        #[cfg(unix)]
        if let Some(tid) = self.handle.take() {
            unsafe {
                let _ = pthread_detach(tid);
            }
        }
        #[cfg(not(unix))]
        {
            let _ = self.handle.take();
        }
    }

    /// Waits for the thread to finish.
    pub fn join(mut self) {
        self.join_inner();
    }

    fn join_inner(&mut self) {
        #[cfg(unix)]
        if let Some(tid) = self.handle.take() {
            unsafe {
                let _ = pthread_join(tid, std::ptr::null_mut());
            }
        }
        #[cfg(not(unix))]
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for RawThread {
    fn drop(&mut self) {
        self.join_inner();
    }
}

/// Runs `f` over each item in `items` in parallel using `RawThread`s (running item 0 on the
/// calling thread and spawning threads for items `1..`), joining all spawned threads before return.
pub fn scoped_for_each<T, F>(items: &mut [T], f: F)
where
    T: Send,
    F: Fn(&mut T) + Sync,
{
    if items.is_empty() {
        return;
    }
    if items.len() == 1 {
        f(&mut items[0]);
        return;
    }

    #[cfg(unix)]
    {
        struct Task<'a, T, F> {
            item: *mut T,
            func: *const F,
            _marker: std::marker::PhantomData<&'a mut T>,
        }
        // Safety: each task receives a disjoint `&mut T` element from `items` and a shared `&F`
        // (`F: Sync`), and every spawned thread is joined before `scoped_for_each` returns.
        unsafe impl<T: Send, F: Sync> Send for Task<'_, T, F> {}

        let (first, rest) = items.split_at_mut(1);
        let mut threads: Vec<RawThread> = Vec::with_capacity(rest.len());
        let mut inline_fallback: Vec<usize> = Vec::new();
        for (idx, item) in rest.iter_mut().enumerate() {
            let task = Task {
                item: item as *mut T,
                func: &f as *const F,
                _marker: std::marker::PhantomData,
            };
            // Erase lifetime for `RawThread::spawn` — safe because `threads` (and its Drop impl)
            // unconditionally joins every thread before this stack frame exits.
            let erased: Box<dyn FnOnce() + Send> = Box::new(move || unsafe {
                let t = task;
                (&*t.func)(&mut *t.item);
            });
            let static_fn: Box<dyn FnOnce() + Send + 'static> =
                unsafe { std::mem::transmute(erased) };
            match RawThread::spawn(static_fn) {
                Ok(handle) => threads.push(handle),
                Err(_) => inline_fallback.push(idx),
            }
        }

        // Run first item (and any item whose thread failed to spawn) inline.
        f(&mut first[0]);
        for idx in inline_fallback {
            f(&mut rest[idx]);
        }
        for handle in threads {
            handle.join();
        }
    }
    #[cfg(not(unix))]
    {
        std::thread::scope(|scope| {
            let (first, rest) = items.split_at_mut(1);
            for item in rest.iter_mut() {
                let func = &f;
                scope.spawn(move || func(item));
            }
            f(&mut first[0]);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn raw_thread_spawn_and_join() {
        let counter = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&counter);
        let handle = RawThread::spawn(move || {
            c.fetch_add(42, Ordering::SeqCst);
        })
        .expect("spawn");
        handle.join();
        assert_eq!(counter.load(Ordering::SeqCst), 42);
    }

    #[test]
    fn scoped_for_each_processes_all_items() {
        let mut data: Vec<usize> = (0..8).collect();
        scoped_for_each(&mut data, |x| {
            *x = *x * 3 + 1;
        });
        assert_eq!(data, vec![1, 4, 7, 10, 13, 16, 19, 22]);
    }
}
