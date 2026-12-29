//! Lightweight debug-only barrier & lifetime tracker to catch missing compute/transfer
//! barriers and premature buffer frees while a command buffer is still in flight.

#[cfg(debug_assertions)]
use std::collections::{HashMap, HashSet};

use super::ffi::VkBuffer;

#[derive(Debug, Default)]
pub struct SyncTracker {
    #[cfg(debug_assertions)]
    written_compute: HashSet<VkBuffer>,
    #[cfg(debug_assertions)]
    written_transfer: HashSet<VkBuffer>,
    #[cfg(debug_assertions)]
    in_flight: HashMap<VkBuffer, u32>,
    #[cfg(debug_assertions)]
    batch_active: bool,
}

impl SyncTracker {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn begin_batch(&mut self) {
        #[cfg(debug_assertions)]
        {
            self.written_compute.clear();
            self.written_transfer.clear();
            self.batch_active = true;
        }
    }

    #[inline]
    pub fn end_batch_and_wait(&mut self) {
        #[cfg(debug_assertions)]
        {
            self.written_compute.clear();
            self.written_transfer.clear();
            self.in_flight.clear();
            self.batch_active = false;
        }
    }

    #[inline]
    pub fn on_barrier_compute(&mut self) {
        #[cfg(debug_assertions)]
        {
            self.written_compute.clear();
        }
    }

    #[inline]
    pub fn on_barrier_transfer(&mut self) {
        #[cfg(debug_assertions)]
        {
            self.written_compute.clear();
            self.written_transfer.clear();
        }
    }

    #[inline]
    #[allow(unused_variables)]
    pub fn record_dispatch(&mut self, buffers: &[VkBuffer], writes: &[bool]) {
        #[cfg(debug_assertions)]
        {
            for (&buf, &is_w) in buffers.iter().zip(writes.iter()) {
                if buf == 0 {
                    continue;
                }
                debug_assert!(
                    !self.written_transfer.contains(&buf),
                    "roar-vulkan sync hazard: buffer {buf:#x} written by transfer used in compute without barrier_transfer()"
                );
                if is_w {
                    self.written_compute.insert(buf);
                }
                *self.in_flight.entry(buf).or_insert(0) += 1;
            }
        }
    }

    #[inline]
    #[allow(unused_variables)]
    pub fn check_free(&self, buf: VkBuffer) {
        #[cfg(debug_assertions)]
        {
            if self.batch_active && buf != 0 {
                debug_assert!(
                    !self.in_flight.contains_key(&buf),
                    "roar-vulkan sync hazard: freeing buffer {buf:#x} while still referenced by active batch"
                );
            }
        }
    }
}
