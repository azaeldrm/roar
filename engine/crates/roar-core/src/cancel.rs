use std::sync::Mutex;

const MAX_CANCELLED_JOBS: usize = 256;

/// Thread-safe multi-slot job canceller matching `roar_canceller` in `core/include/roar.h`.
/// Job numbers are caller-assigned and never 0; cancelling a stale job id never clobbers
/// an active job's cancellation mark.
#[derive(Debug)]
pub struct Canceller {
    cancelled_jobs: Mutex<Vec<i64>>,
}

impl Default for Canceller {
    fn default() -> Self {
        Self::new()
    }
}

impl Canceller {
    pub const fn new() -> Self {
        Self {
            cancelled_jobs: Mutex::new(Vec::new()),
        }
    }

    pub fn cancel(&self, job: i64) {
        if job == 0 {
            return;
        }
        let mut jobs = self.cancelled_jobs.lock().unwrap_or_else(|p| p.into_inner());
        if jobs.contains(&job) {
            return;
        }
        if jobs.len() >= MAX_CANCELLED_JOBS {
            jobs.remove(0);
        }
        jobs.push(job);
    }

    pub fn is_cancelled(&self, job: i64) -> bool {
        if job == 0 {
            return false;
        }
        let jobs = self.cancelled_jobs.lock().unwrap_or_else(|p| p.into_inner());
        jobs.contains(&job)
    }

    pub fn clear(&self, job: i64) {
        if job == 0 {
            return;
        }
        let mut jobs = self.cancelled_jobs.lock().unwrap_or_else(|p| p.into_inner());
        jobs.retain(|&id| id != job);
    }

    pub fn clear_all(&self) {
        let mut jobs = self.cancelled_jobs.lock().unwrap_or_else(|p| p.into_inner());
        jobs.clear();
    }
}

/// Optional cancel token passed into inference loops.
#[derive(Default, Clone, Copy)]
pub struct CancelCheck<'a> {
    canceller: Option<&'a Canceller>,
    job: i64,
}

impl<'a> CancelCheck<'a> {
    pub const fn none() -> Self {
        Self {
            canceller: None,
            job: 0,
        }
    }

    pub const fn new(canceller: Option<&'a Canceller>, job: i64) -> Self {
        Self { canceller, job }
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        match self.canceller {
            Some(c) => c.is_cancelled(self.job),
            None => false,
        }
    }

    #[inline]
    pub fn canceller_ptr(&self) -> Option<*const Canceller> {
        self.canceller.map(|c| c as *const Canceller)
    }

    #[inline]
    pub fn job(&self) -> i64 {
        self.job
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canceller_tracks_multiple_jobs_without_clobbering_and_clears() {
        let c = Canceller::new();
        assert!(!c.is_cancelled(0));
        assert!(!c.is_cancelled(1));
        c.cancel(0);
        assert!(!c.is_cancelled(0));
        c.cancel(42);
        assert!(c.is_cancelled(42));
        assert!(!c.is_cancelled(41));
        c.cancel(43);
        assert!(c.is_cancelled(42));
        assert!(c.is_cancelled(43));
        // Duplicate cancel is idempotent.
        c.cancel(42);
        assert!(c.is_cancelled(42));
        c.clear(42);
        assert!(!c.is_cancelled(42));
        assert!(c.is_cancelled(43));
        c.clear_all();
        assert!(!c.is_cancelled(43));
    }

    #[test]
    fn canceller_is_bounded() {
        let c = Canceller::new();
        for id in 1..=(MAX_CANCELLED_JOBS as i64 + 5) {
            c.cancel(id);
        }
        assert!(!c.is_cancelled(1));
        assert!(!c.is_cancelled(5));
        assert!(c.is_cancelled(6));
        assert!(c.is_cancelled(MAX_CANCELLED_JOBS as i64 + 5));
    }
}
