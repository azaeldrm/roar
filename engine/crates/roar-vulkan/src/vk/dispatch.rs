use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use roar_core::{RoarError, RoarResult};

use super::ffi::{
    VkBuffer, VkCommandBufferBeginInfo, VkDescriptorBufferInfo, VkDescriptorSet,
    VkDescriptorSetAllocateInfo, VkMemoryBarrier, VkPipeline, VkResult, VkSubmitInfo,
    VkWriteDescriptorSet, VK_ACCESS_HOST_READ_BIT, VK_ACCESS_HOST_WRITE_BIT,
    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_ERROR_DEVICE_LOST, VK_NULL_HANDLE,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    VK_STRUCTURE_TYPE_SUBMIT_INFO, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, VK_SUCCESS,
    VK_TIMEOUT, VK_WHOLE_SIZE,
};
use super::{VkContext, CMD_BUF_RING, MAX_DESC_BINDINGS, VK_FENCE_POLL_SLICE};

#[allow(clippy::too_many_arguments)]
pub(crate) fn wait_fence_loop(
    op: &str,
    timeout: Duration,
    poll_slice: Duration,
    submission_in_flight: &AtomicBool,
    timed_out: &AtomicBool,
    device_lost: &AtomicBool,
    mut wait_slice: impl FnMut(Duration) -> VkResult,
    mut is_cancelled: impl FnMut() -> bool,
) -> RoarResult<()> {
    let start = Instant::now();
    let slice_cap = if poll_slice.is_zero() {
        VK_FENCE_POLL_SLICE
    } else {
        poll_slice
    };

    let mut cancelled_seen = false;
    loop {
        if !cancelled_seen && is_cancelled() {
            cancelled_seen = true;
        }

        let elapsed = start.elapsed();
        if elapsed >= timeout {
            timed_out.store(true, Ordering::Release);
            device_lost.store(true, Ordering::Release);
            // Leave submission_in_flight = true for strict zero-UAF.
            return Err(RoarError::timeout(format!(
                "vulkan: {op} timed out after {} ms",
                timeout.as_millis()
            )));
        }

        let remaining = timeout - elapsed;
        let slice = remaining.min(slice_cap);
        match wait_slice(slice) {
            VK_SUCCESS => {
                submission_in_flight.store(false, Ordering::Release);
                if cancelled_seen || is_cancelled() {
                    return Err(RoarError::cancelled());
                }
                return Ok(());
            }
            VK_TIMEOUT => continue,
            VK_ERROR_DEVICE_LOST => {
                submission_in_flight.store(false, Ordering::Release);
                device_lost.store(true, Ordering::Release);
                return Err(RoarError::backend(format!(
                    "vulkan: device lost during {op}"
                )));
            }
            other => {
                device_lost.store(true, Ordering::Release);
                // Conservative zero-UAF: leave submission_in_flight = true.
                return Err(RoarError::backend(format!("{op} failed: {other}")));
            }
        }
    }
}

impl VkContext {
    pub(crate) fn wait_for_fence_sliced(&mut self, op: &str) -> RoarResult<()> {
        let device = self.device;
        let fence = self.fence;
        let wait_fn = self.fns.wait_for_fences;
        let cancel_ptr = self.active_cancel_ptr.load(Ordering::Acquire);
        let cancel_job = self.active_cancel_job.load(Ordering::Acquire);
        wait_fence_loop(
            op,
            self.fence_timeout,
            VK_FENCE_POLL_SLICE,
            &self.submission_in_flight,
            &self.timed_out,
            &self.device_lost,
            |slice| {
                let slice_ns = slice.as_nanos().min(u64::MAX as u128) as u64;
                unsafe { wait_fn(device, 1, &fence, 1, slice_ns) }
            },
            || {
                if cancel_ptr.is_null() {
                    false
                } else {
                    // SAFETY: `active_cancel_ptr` is scoped to `with_cancel`.
                    unsafe { (*cancel_ptr).is_cancelled(cancel_job) }
                }
            },
        )
    }

    /// Start a new command batch. Resets the transient descriptor pool (safe because the
    /// previous batch has finished before `begin_batch()` is called).
    pub fn begin_batch(&mut self) -> RoarResult<()> {
        self.check_not_lost()?;
        if self.is_submission_in_flight() {
            return Err(RoarError::backend(
                "vulkan: previous submission still in flight",
            ));
        }
        if self.batch_open {
            return Ok(());
        }
        let rc = unsafe { (self.fns.reset_descriptor_pool)(self.device, self.desc_pool, 0) };
        self.check_vk_rc("vkResetDescriptorPool", rc)?;

        self.active_cb_idx = 0;
        self.pending_macs = 0;
        self.last_pipeline = VK_NULL_HANDLE;

        let cb = self.active_cb();
        let rc2 = unsafe { (self.fns.reset_command_buffer)(cb, 0) };
        self.check_vk_rc("vkResetCommandBuffer", rc2)?;

        let bi = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: std::ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: std::ptr::null(),
        };
        let rc3 = unsafe { (self.fns.begin_command_buffer)(cb, &bi) };
        self.check_vk_rc("vkBeginCommandBuffer", rc3)?;

        // Ensure prior host writes are visible to compute & transfer.
        let barrier = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: std::ptr::null(),
            src_access_mask: VK_ACCESS_HOST_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT
                | VK_ACCESS_SHADER_WRITE_BIT
                | VK_ACCESS_TRANSFER_READ_BIT
                | VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        unsafe {
            (self.fns.cmd_pipeline_barrier)(
                cb,
                VK_PIPELINE_STAGE_HOST_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                1,
                &barrier,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
        }

        self.batch_open = true;
        self.sync.begin_batch();
        Ok(())
    }

    /// Strict COMPUTE -> COMPUTE memory barrier (no TRANSFER stage — 19% faster on Mali!).
    #[inline]
    pub fn barrier_compute(&mut self) {
        if !self.batch_open {
            return;
        }
        let barrier = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: std::ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        unsafe {
            (self.fns.cmd_pipeline_barrier)(
                self.active_cb(),
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &barrier,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
        }
        self.sync.on_barrier_compute();
    }

    /// TRANSFER <-> COMPUTE memory barrier (used around `vkCmdCopyBuffer` / host readback).
    #[inline]
    pub fn barrier_transfer(&mut self) {
        if !self.batch_open {
            return;
        }
        let barrier = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: std::ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT
                | VK_ACCESS_SHADER_WRITE_BIT
                | VK_ACCESS_TRANSFER_READ_BIT
                | VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        unsafe {
            (self.fns.cmd_pipeline_barrier)(
                self.active_cb(),
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                1,
                &barrier,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
        }
        self.sync.on_barrier_transfer();
    }

    /// Watchdog-safe mid-batch flush: submits the current CB with a fence wait AND emits a
    /// COMPUTE memory barrier at the start of the next CB.
    /// This eliminates cross-submit L2 cache / reordering hazards observed on Adreno 750
    /// (e.g. Parakeet Ultra non-deterministic corruption across split submits) while keeping
    /// each queue submission well under mobile GPU watchdog limits.
    pub fn split_submit(&mut self) -> RoarResult<()> {
        self.check_not_lost()?;
        if self.is_submission_in_flight() {
            return Err(RoarError::backend(
                "vulkan: previous submission still in flight",
            ));
        }
        if !self.batch_open {
            return Ok(());
        }
        self.barrier_compute();

        let cb = self.active_cb();
        let rc = unsafe { (self.fns.end_command_buffer)(cb) };
        self.check_vk_rc("vkEndCommandBuffer(split)", rc)?;

        let rrf = unsafe { (self.fns.reset_fences)(self.device, 1, &self.fence) };
        self.check_vk_rc("vkResetFences(split)", rrf)?;

        let si = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: std::ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: std::ptr::null(),
            p_wait_dst_stage_mask: std::ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cb,
            signal_semaphore_count: 0,
            p_signal_semaphores: std::ptr::null(),
        };
        self.submission_in_flight.store(true, Ordering::Release);
        let rc2 = unsafe { (self.fns.queue_submit)(self.queue, 1, &si, self.fence) };
        if rc2 != VK_SUCCESS {
            self.submission_in_flight.store(false, Ordering::Release);
            self.batch_open = false;
            return self.check_vk_rc("vkQueueSubmit(split)", rc2);
        }
        if let Err(err) = self.wait_for_fence_sliced("vkWaitForFences(split)") {
            self.batch_open = false;
            if !self.is_submission_in_flight() {
                self.active_cb_idx = 0;
                self.pending_macs = 0;
                self.last_pipeline = VK_NULL_HANDLE;
                self.sync.end_batch_and_wait();
            }
            return Err(err);
        }

        // All prior CBs on the queue have completed; safely advance CB index and reset next CB.
        self.active_cb_idx = (self.active_cb_idx + 1) % CMD_BUF_RING;
        self.pending_macs = 0;
        self.last_pipeline = VK_NULL_HANDLE;

        let next_cb = self.active_cb();
        let rc3 = unsafe { (self.fns.reset_command_buffer)(next_cb, 0) };
        self.check_vk_rc("vkResetCommandBuffer(split)", rc3)?;
        let bi = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: std::ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: std::ptr::null(),
        };
        let rc4 = unsafe { (self.fns.begin_command_buffer)(next_cb, &bi) };
        self.check_vk_rc("vkBeginCommandBuffer(split)", rc4)?;
        self.barrier_compute();
        Ok(())
    }

    #[inline]
    pub fn maybe_split_submit(&mut self, add_macs: u64) -> RoarResult<()> {
        self.pending_macs = self.pending_macs.saturating_add(add_macs);
        if self.pending_macs >= self.max_submit_macs {
            self.split_submit()?;
        }
        Ok(())
    }

    /// Record a compute dispatch with `1..=8` SSBO bindings and push constants (`<= 128 B`).
    pub fn dispatch(
        &mut self,
        pipeline: VkPipeline,
        bufs: &[VkBuffer],
        writes: &[bool],
        push_bytes: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> RoarResult<()> {
        let mut pairs = [(VK_NULL_HANDLE, 0u64); MAX_DESC_BINDINGS];
        for (i, &b) in bufs.iter().enumerate() {
            pairs[i] = (b, 0u64);
        }
        self.dispatch_off(pipeline, &pairs[..bufs.len()], writes, push_bytes, gx, gy, gz)
    }

    /// Record a compute dispatch with `1..=8` SSBO bindings with explicit byte offsets.
    /// Offsets must be aligned to `min_ssbo_offset_align`.
    pub fn dispatch_off(
        &mut self,
        pipeline: VkPipeline,
        bufs: &[(VkBuffer, u64)],
        writes: &[bool],
        push_bytes: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> RoarResult<()> {
        self.check_not_lost()?;
        if gx == 0 || gy == 0 || gz == 0 {
            return Ok(());
        }
        let n = bufs.len();
        if n == 0 || n > MAX_DESC_BINDINGS {
            return Err(RoarError::backend(format!(
                "invalid SSBO binding count {n} (expected 1..={MAX_DESC_BINDINGS})"
            )));
        }
        debug_assert!(push_bytes.len() <= self.max_push_constants_size);
        debug_assert!(push_bytes.len().is_multiple_of(4));

        let dsl = self.dsl[n - 1];
        let layout = self.pipe_layout[n - 1];

        let ai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: std::ptr::null(),
            descriptor_pool: self.desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &dsl,
        };
        let mut set: VkDescriptorSet = VK_NULL_HANDLE;
        let rc = unsafe { (self.fns.allocate_descriptor_sets)(self.device, &ai, &mut set) };
        if rc != VK_SUCCESS {
            // Transient pool exhausted mid-batch: flush synchronously and reopen.
            self.submit_and_wait()?;
            self.begin_batch()?;
            let rc2 = unsafe { (self.fns.allocate_descriptor_sets)(self.device, &ai, &mut set) };
            self.check_vk_rc("vkAllocateDescriptorSets(retry)", rc2)?;
        }

        let mut infos = [VkDescriptorBufferInfo::default(); MAX_DESC_BINDINGS];
        let mut raw_bufs = [VK_NULL_HANDLE; MAX_DESC_BINDINGS];
        for (i, &(b, off)) in bufs.iter().enumerate() {
            let actual = if b == VK_NULL_HANDLE {
                self.dummy_buf.buffer
            } else {
                b
            };
            infos[i] = VkDescriptorBufferInfo {
                buffer: actual,
                offset: if b == VK_NULL_HANDLE { 0 } else { off },
                range: VK_WHOLE_SIZE,
            };
            raw_bufs[i] = b;
        }
        let wd = VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: std::ptr::null(),
            dst_set: set,
            dst_binding: 0,
            dst_array_element: 0,
            descriptor_count: n as u32,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            p_image_info: std::ptr::null(),
            p_buffer_info: infos.as_ptr(),
            p_texel_buffer_view: std::ptr::null(),
        };
        unsafe { (self.fns.update_descriptor_sets)(self.device, 1, &wd, 0, std::ptr::null()) };

        let cb = self.active_cb();
        if self.last_pipeline != pipeline {
            unsafe { (self.fns.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline) };
            self.last_pipeline = pipeline;
        }
        unsafe {
            (self.fns.cmd_bind_descriptor_sets)(
                cb,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                layout,
                0,
                1,
                &set,
                0,
                std::ptr::null(),
            );
            if !push_bytes.is_empty() {
                (self.fns.cmd_push_constants)(
                    cb,
                    layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    push_bytes.len() as u32,
                    push_bytes.as_ptr().cast::<c_void>(),
                );
            }
            (self.fns.cmd_dispatch)(cb, gx, gy, gz);
        }

        self.sync.record_dispatch(&raw_bufs[..n], writes);
        Ok(())
    }

    /// End the active command buffer, submit with fence, and wait until all prior work finishes.
    pub fn submit_and_wait(&mut self) -> RoarResult<()> {
        if !self.batch_open {
            return Ok(());
        }
        if self.is_submission_in_flight() {
            self.batch_open = false;
            return Err(RoarError::backend(
                "vulkan: previous submission still in flight",
            ));
        }
        let cb = self.active_cb();
        let barrier = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: std::ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_HOST_READ_BIT
                | VK_ACCESS_SHADER_READ_BIT
                | VK_ACCESS_TRANSFER_READ_BIT,
        };
        unsafe {
            (self.fns.cmd_pipeline_barrier)(
                cb,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT
                    | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                    | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                1,
                &barrier,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
        }
        let rc = unsafe { (self.fns.end_command_buffer)(cb) };
        self.batch_open = false;
        self.check_vk_rc("vkEndCommandBuffer", rc)?;

        let rrf = unsafe { (self.fns.reset_fences)(self.device, 1, &self.fence) };
        self.check_vk_rc("vkResetFences", rrf)?;

        let si = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: std::ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: std::ptr::null(),
            p_wait_dst_stage_mask: std::ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cb,
            signal_semaphore_count: 0,
            p_signal_semaphores: std::ptr::null(),
        };
        self.submission_in_flight.store(true, Ordering::Release);
        let rc2 = unsafe { (self.fns.queue_submit)(self.queue, 1, &si, self.fence) };
        if rc2 != VK_SUCCESS {
            self.submission_in_flight.store(false, Ordering::Release);
            return self.check_vk_rc("vkQueueSubmit", rc2);
        }

        if let Err(err) = self.wait_for_fence_sliced("vkWaitForFences") {
            if !self.is_submission_in_flight() {
                self.active_cb_idx = 0;
                self.pending_macs = 0;
                self.last_pipeline = VK_NULL_HANDLE;
                self.sync.end_batch_and_wait();
            }
            return Err(err);
        }

        self.pending_macs = 0;
        self.last_pipeline = VK_NULL_HANDLE;
        self.sync.end_batch_and_wait();
        Ok(())
    }

    /// Discards an unsubmitted open command batch cleanly without submitting GPU work.
    /// Safe when `!submission_in_flight && !device_lost` because all prior split submits
    /// waited on their fences and the current command buffer was never submitted.
    pub fn abort_open_batch(&mut self) {
        if !self.batch_open || self.is_submission_in_flight() || self.is_device_lost() {
            return;
        }
        let cb = self.active_cb();
        unsafe {
            let _ = (self.fns.reset_command_buffer)(cb, 0);
            let _ = (self.fns.reset_descriptor_pool)(self.device, self.desc_pool, 0);
        }
        self.batch_open = false;
        self.active_cb_idx = 0;
        self.pending_macs = 0;
        self.last_pipeline = VK_NULL_HANDLE;
        self.sync.end_batch_and_wait();
    }
}
