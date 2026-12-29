use std::cell::Cell;
use std::hint::spin_loop;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use roar_core::raw_thread::RawThread;

const WORKER_SPIN_ITERS: usize = 100_000;
const WAIT_SPIN_ITERS: usize = 1_500;

thread_local! {
    static IN_POOL_WORKER: Cell<bool> = const { Cell::new(false) };
}

#[derive(Clone, Copy)]
struct Job {
    call: unsafe fn(*const (), usize, usize),
    data: *const (),
    total: usize,
    n_threads: usize,
    min_chunk: usize,
}

// Safety: `Job` is only published while `parallel_for` is blocked waiting for
// all workers to finish, and the closure `F` passed to `parallel_for` is `Sync`.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct Shared {
    n_threads: usize,
    epoch: AtomicUsize,
    remaining: AtomicUsize,
    sleeping: AtomicUsize,
    stop: AtomicBool,
    job: std::cell::UnsafeCell<Option<Job>>,
    wake_lock: Mutex<()>,
    wake_cv: Condvar,
    panicked: AtomicBool,
    first_panic: Mutex<Option<Box<dyn std::any::Any + Send + 'static>>>,
}

unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    fn record_panic(&self, payload: Box<dyn std::any::Any + Send + 'static>) {
        if !self.panicked.swap(true, Ordering::AcqRel)
            && let Ok(mut slot) = self.first_panic.lock()
        {
            *slot = Some(payload);
        }
    }

    #[inline]
    fn wait_remaining(&self) {
        let mut spins = 0usize;
        while self.remaining.load(Ordering::Acquire) != 0 {
            if spins < WAIT_SPIN_ITERS {
                spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
    }
}

/// Range assigned to `tid` in `0..n_threads`. Returns `(0, 0)` if `tid` has no work.
#[inline]
fn chunk_for_thread(tid: usize, total: usize, n_threads: usize, min_chunk: usize) -> (usize, usize) {
    if total == 0 {
        return (0, 0);
    }
    let eff_min = min_chunk.max(1);
    let max_chunks = total.div_ceil(eff_min);
    let active = n_threads.min(max_chunks).max(1);
    if tid >= active {
        return (0, 0);
    }
    let base = total / active;
    let rem = total % active;
    let start = tid * base + tid.min(rem);
    let end = start + base + usize::from(tid < rem);
    (start, end)
}

unsafe fn call_closure<F: Fn(usize, usize) + Sync>(data: *const (), start: usize, end: usize) {
    // Safety: `data` points to `f: F` on the caller stack, kept alive until all
    // workers finish this epoch.
    let f = unsafe { &*(data as *const F) };
    f(start, end);
}

struct RemainingGuard<'a> {
    shared: &'a Shared,
}

impl Drop for RemainingGuard<'_> {
    fn drop(&mut self) {
        self.shared.remaining.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Guard on the calling thread that guarantees all workers have finished
/// reading `shared.job` before `parallel_for` unwinds or returns.
struct CallerWaitGuard<'a> {
    shared: &'a Shared,
    done: bool,
}

impl Drop for CallerWaitGuard<'_> {
    fn drop(&mut self) {
        if !self.done {
            self.shared.wait_remaining();
            // Safety: all workers finished this epoch.
            unsafe {
                *self.shared.job.get() = None;
            }
        }
    }
}

struct InPoolGuard(bool);

impl InPoolGuard {
    #[inline]
    fn enter() -> Self {
        let prev = IN_POOL_WORKER.with(|flag| {
            let p = flag.get();
            flag.set(true);
            p
        });
        Self(prev)
    }
}

impl Drop for InPoolGuard {
    #[inline]
    fn drop(&mut self) {
        let prev = self.0;
        IN_POOL_WORKER.with(|flag| flag.set(prev));
    }
}

fn worker_loop(tid: usize, shared: Arc<Shared>) {
    let _in_pool = InPoolGuard::enter();
    let mut seen_epoch = 0usize;

    loop {
        let mut spins = 0usize;
        let cur_epoch = loop {
            if shared.stop.load(Ordering::Acquire) {
                return;
            }
            let e = shared.epoch.load(Ordering::Acquire);
            if e != seen_epoch {
                break e;
            }
            if spins < WORKER_SPIN_ITERS {
                spin_loop();
                spins += 1;
            } else {
                let guard = shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
                shared.sleeping.fetch_add(1, Ordering::SeqCst);
                if shared.stop.load(Ordering::Acquire)
                    || shared.epoch.load(Ordering::Acquire) != seen_epoch
                {
                    shared.sleeping.fetch_sub(1, Ordering::SeqCst);
                    drop(guard);
                    spins = 0;
                    continue;
                }
                let _guard = shared.wake_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                shared.sleeping.fetch_sub(1, Ordering::SeqCst);
                spins = 0;
            }
        };

        seen_epoch = cur_epoch;

        // Safety: caller published `job` with SeqCst epoch increment and will
        // not overwrite or return until every worker drops its `RemainingGuard`.
        let job = unsafe { (*shared.job.get()).expect("worker woke with empty job") };

        {
            let _done = RemainingGuard { shared: &shared };
            let (start, end) = chunk_for_thread(tid, job.total, job.n_threads, job.min_chunk);
            if start < end {
                let res = catch_unwind(AssertUnwindSafe(|| unsafe {
                    (job.call)(job.data, start, end);
                }));
                if let Err(payload) = res {
                    shared.record_panic(payload);
                }
            }
        }
    }
}

/// Lightweight zero-dependency spin+condvar thread pool for CPU kernels.
///
/// When `num_threads == 1`, spawns zero background threads and executes all
/// work inline on the caller thread.
pub struct CpuPool {
    shared: Arc<Shared>,
    dispatch_lock: Mutex<()>,
    workers: Vec<RawThread>,
}

impl CpuPool {
    pub fn new(num_threads: usize) -> Self {
        let n_threads = num_threads.max(1);
        let shared = Arc::new(Shared {
            n_threads,
            epoch: AtomicUsize::new(0),
            remaining: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            job: std::cell::UnsafeCell::new(None),
            wake_lock: Mutex::new(()),
            wake_cv: Condvar::new(),
            panicked: AtomicBool::new(false),
            first_panic: Mutex::new(None),
        });

        let mut workers = Vec::with_capacity(n_threads - 1);
        for tid in 1..n_threads {
            let s = Arc::clone(&shared);
            let handle = RawThread::spawn(move || worker_loop(tid, s))
                .expect("failed to spawn roar-cpu worker thread");
            workers.push(handle);
        }

        Self {
            shared,
            dispatch_lock: Mutex::new(()),
            workers,
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.shared.n_threads
    }

    /// Execute `f(start, end)` over disjoint sub-ranges partitioning `0..total`.
    ///
    /// Runs inline with zero lock overhead when `total <= min_chunk`,
    /// `num_threads == 1`, or when called recursively from inside a worker.
    pub fn parallel_for<F>(&self, total: usize, min_chunk: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total == 0 {
            return;
        }
        let n = self.shared.n_threads;
        if n == 1 || total <= min_chunk || IN_POOL_WORKER.with(Cell::get) {
            f(0, total);
            return;
        }

        let _dispatch_guard = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        let shared = &self.shared;
        shared.panicked.store(false, Ordering::Release);
        if let Ok(mut slot) = shared.first_panic.lock() {
            *slot = None;
        }

        let job = Job {
            call: call_closure::<F>,
            data: (&f as *const F).cast::<()>(),
            total,
            n_threads: n,
            min_chunk,
        };

        // Safety: `_dispatch_guard` serializes dispatchers and the previous
        // epoch already waited for all workers to finish.
        unsafe {
            *shared.job.get() = Some(job);
        }
        shared.remaining.store(n - 1, Ordering::Release);

        // Publish epoch with SeqCst so it strictly orders against workers'
        // `sleeping.fetch_add(1, SeqCst)` check.
        shared.epoch.fetch_add(1, Ordering::SeqCst);

        if shared.sleeping.load(Ordering::SeqCst) > 0 {
            let _wg = shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            shared.wake_cv.notify_all();
        }

        let mut wait_guard = CallerWaitGuard { shared, done: false };

        let (start0, end0) = chunk_for_thread(0, total, n, min_chunk);
        if start0 < end0 {
            let _in_pool = InPoolGuard::enter();
            let res = catch_unwind(AssertUnwindSafe(|| {
                f(start0, end0);
            }));
            if let Err(payload) = res {
                shared.record_panic(payload);
            }
        }

        shared.wait_remaining();
        // Safety: all workers finished this epoch.
        unsafe {
            *shared.job.get() = None;
        }
        wait_guard.done = true;

        if shared.panicked.load(Ordering::Acquire)
            && let Some(payload) = shared
                .first_panic
                .lock()
                .ok()
                .and_then(|mut slot| slot.take())
        {
            resume_unwind(payload);
        }
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        let _dispatch_guard = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.shared.stop.store(true, Ordering::SeqCst);
        {
            let _wg = self
                .shared
                .wake_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.wake_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn pool_edge_cases_and_thread_counts() {
        for &threads in &[1usize, 2, 4, 8] {
            let pool = CpuPool::new(threads);
            assert_eq!(pool.num_threads(), threads);

            // total == 0
            pool.parallel_for(0, 1, |_, _| panic!("should not run"));

            // total < threads and repeated dispatches
            for total in [1usize, 2, 3, 7, 15, 64, 1000] {
                let mut counts = vec![0usize; total];
                let counts_ptr = counts.as_mut_ptr() as usize;
                pool.parallel_for(total, 1, |s, e| {
                    assert!(s < e && e <= total);
                    for i in s..e {
                        unsafe {
                            let p = (counts_ptr as *mut usize).add(i);
                            *p += 1;
                        }
                    }
                });
                assert!(
                    counts.iter().all(|&c| c == 1),
                    "threads={threads} total={total}: bad coverage"
                );
            }

            // Respect min_chunk inline path
            let hit = AtomicUsize::new(0);
            pool.parallel_for(8, 16, |s, e| {
                assert_eq!((s, e), (0, 8));
                hit.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(hit.load(Ordering::Relaxed), 1);

            // Nested parallel_for must not deadlock
            let sum = AtomicUsize::new(0);
            pool.parallel_for(16, 1, |s, e| {
                for _ in s..e {
                    pool.parallel_for(4, 1, |is, ie| {
                        sum.fetch_add(ie - is, Ordering::Relaxed);
                    });
                }
            });
            assert_eq!(sum.load(Ordering::Relaxed), 64);
        }
    }

    #[test]
    fn pool_zero_threads_clamps_to_one() {
        let pool = CpuPool::new(0);
        assert_eq!(pool.num_threads(), 1);
        let out = AtomicUsize::new(0);
        pool.parallel_for(10, 1, |s, e| {
            out.fetch_add(e - s, Ordering::Relaxed);
        });
        assert_eq!(out.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn pool_propagates_worker_panic() {
        let pool = CpuPool::new(4);
        let res = catch_unwind(AssertUnwindSafe(|| {
            pool.parallel_for(16, 1, |s, _| {
                if s > 0 {
                    panic!("worker boom");
                }
            });
        }));
        assert!(res.is_err());

        // Pool remains usable after panic.
        let acc = AtomicUsize::new(0);
        pool.parallel_for(8, 1, |s, e| {
            acc.fetch_add(e - s, Ordering::Relaxed);
        });
        assert_eq!(acc.load(Ordering::Relaxed), 8);
    }
}
