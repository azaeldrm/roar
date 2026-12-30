use std::ffi::c_void;

use roar_core::{RoarError, RoarResult};

use super::ffi::{
    VkBuffer, VkBufferCopy, VkBufferCreateInfo, VkDevice, VkDeviceMemory, VkDeviceSize, VkFlags,
    VkFns, VkMappedMemoryRange, VkMemoryAllocateInfo, VkMemoryRequirements,
    VkPhysicalDeviceMemoryProperties, VK_BUFFER_TAIL_PAD, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE,
    VK_SHARING_MODE_EXCLUSIVE, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, VK_SUCCESS,
    VK_WHOLE_SIZE,
};
use super::VkContext;

#[derive(Debug)]
pub struct VkBuf {
    pub buffer: VkBuffer,
    pub memory: VkDeviceMemory,
    /// Usable requested size (excluding the 256 B spare tail padding).
    pub size: usize,
    /// Actual allocated buffer size (includes 256 B tail padding).
    pub alloc_size: usize,
    pub mapped: *mut u8,
    pub is_coherent: bool,
    pub is_host_cached: bool,
    pub is_device_local: bool,
}

unsafe impl Send for VkBuf {}
unsafe impl Sync for VkBuf {}

impl Default for VkBuf {
    fn default() -> Self {
        Self {
            buffer: VK_NULL_HANDLE,
            memory: VK_NULL_HANDLE,
            size: 0,
            alloc_size: 0,
            mapped: std::ptr::null_mut(),
            is_coherent: false,
            is_host_cached: false,
            is_device_local: false,
        }
    }
}

impl VkBuf {
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.buffer != VK_NULL_HANDLE
    }
}

#[derive(Clone, Copy, Debug)]
pub enum BufKind {
    /// Device-local storage buffer (zero-copy host-visible on UMA).
    Device,
    /// Host-visible staging buffer (excludes DEVICE_LOCAL on discrete GPUs to spare 256 MB BAR).
    Staging,
    /// Host-cached readback buffer (prefers DL|HV|HC|COH -> DL|HV|HC -> HV|HC|COH -> HV|HC).
    HostReadback,
}

fn find_mem_type(
    mem_props: &VkPhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: VkFlags,
    preferred: VkFlags,
) -> Option<(u32, VkFlags)> {
    // First pass: required + preferred.
    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1u32 << i)) == 0 {
            continue;
        }
        let flags = mem_props.memory_types[i as usize].property_flags;
        if (flags & required) == required && (flags & preferred) == preferred {
            return Some((i, flags));
        }
    }
    None
}

fn choose_mem_type(
    mem_props: &VkPhysicalDeviceMemoryProperties,
    type_bits: u32,
    kind: BufKind,
    is_uma: bool,
) -> Option<(u32, VkFlags)> {
    let dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    let hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    let coh = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    let hc = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

    match kind {
        BufKind::Device => {
            if is_uma {
                find_mem_type(mem_props, type_bits, dl | hv | coh, dl | hv | coh)
                    .or_else(|| find_mem_type(mem_props, type_bits, dl | hv, dl | hv))
                    .or_else(|| find_mem_type(mem_props, type_bits, dl, dl))
            } else {
                find_mem_type(mem_props, type_bits, dl, dl)
                    .or_else(|| find_mem_type(mem_props, type_bits, hv | coh, hv | coh))
            }
        }
        BufKind::Staging => {
            if is_uma {
                find_mem_type(mem_props, type_bits, hv | coh, dl | hv | coh)
                    .or_else(|| find_mem_type(mem_props, type_bits, hv | coh, hv | coh))
            } else {
                // On discrete GPUs, avoid DEVICE_LOCAL to preserve the 256 MB BAR.
                for i in 0..mem_props.memory_type_count {
                    if (type_bits & (1u32 << i)) == 0 {
                        continue;
                    }
                    let flags = mem_props.memory_types[i as usize].property_flags;
                    if (flags & (hv | coh)) == (hv | coh) && (flags & dl) == 0 {
                        return Some((i, flags));
                    }
                }
                find_mem_type(mem_props, type_bits, hv | coh, hv | coh)
            }
        }
        BufKind::HostReadback => {
            if is_uma {
                find_mem_type(mem_props, type_bits, dl | hv | hc | coh, 0)
                    .or_else(|| find_mem_type(mem_props, type_bits, dl | hv | hc, 0))
                    .or_else(|| find_mem_type(mem_props, type_bits, hv | hc | coh, 0))
                    .or_else(|| find_mem_type(mem_props, type_bits, hv | hc, 0))
                    .or_else(|| find_mem_type(mem_props, type_bits, hv | coh, 0))
            } else {
                find_mem_type(mem_props, type_bits, hv | hc | coh, 0)
                    .or_else(|| find_mem_type(mem_props, type_bits, hv | hc, 0))
                    .or_else(|| find_mem_type(mem_props, type_bits, hv | coh, 0))
            }
        }
    }
}

pub fn align_up_u64(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    val.div_ceil(align) * align
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn alloc_buffer_raw(
    fns: &VkFns,
    device: VkDevice,
    mem_props: &VkPhysicalDeviceMemoryProperties,
    is_uma: bool,
    size: usize,
    kind: BufKind,
) -> RoarResult<VkBuf> {
    let usable = size.max(4);
    // Always add 256 spare tail bytes because robustBufferAccess is disabled (Mali/Adreno safety).
    let alloc_size = usable + VK_BUFFER_TAIL_PAD;

    let bci = VkBufferCreateInfo {
        s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        p_next: std::ptr::null(),
        flags: 0,
        size: alloc_size as VkDeviceSize,
        usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
        queue_family_index_count: 0,
        p_queue_family_indices: std::ptr::null(),
    };
    let mut buffer: VkBuffer = VK_NULL_HANDLE;
    let rc = unsafe { (fns.create_buffer)(device, &bci, std::ptr::null(), &mut buffer) };
    if rc != VK_SUCCESS {
        return Err(RoarError::backend(format!(
            "vkCreateBuffer({alloc_size}) failed: {rc}"
        )));
    }

    let mut req = VkMemoryRequirements::default();
    unsafe { (fns.get_buffer_memory_requirements)(device, buffer, &mut req) };

    let Some((mem_idx, mem_flags)) = choose_mem_type(mem_props, req.memory_type_bits, kind, is_uma)
    else {
        unsafe { (fns.destroy_buffer)(device, buffer, std::ptr::null()) };
        return Err(RoarError::backend("no suitable Vulkan memory type"));
    };

    let mai = VkMemoryAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        p_next: std::ptr::null(),
        allocation_size: req.size,
        memory_type_index: mem_idx,
    };
    let mut memory: VkDeviceMemory = VK_NULL_HANDLE;
    let rc2 = unsafe { (fns.allocate_memory)(device, &mai, std::ptr::null(), &mut memory) };
    if rc2 != VK_SUCCESS {
        unsafe { (fns.destroy_buffer)(device, buffer, std::ptr::null()) };
        return Err(RoarError::backend(format!(
            "vkAllocateMemory({}) failed: {rc2}",
            req.size
        )));
    }

    let rc3 = unsafe { (fns.bind_buffer_memory)(device, buffer, memory, 0) };
    if rc3 != VK_SUCCESS {
        unsafe {
            (fns.free_memory)(device, memory, std::ptr::null());
            (fns.destroy_buffer)(device, buffer, std::ptr::null());
        }
        return Err(RoarError::backend(format!(
            "vkBindBufferMemory failed: {rc3}"
        )));
    }

    let is_host_visible = (mem_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    let is_coherent = (mem_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    let is_host_cached = (mem_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
    let is_device_local = (mem_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;

    let mut mapped = std::ptr::null_mut();
    if is_host_visible {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc4 =
            unsafe { (fns.map_memory)(device, memory, 0, VK_WHOLE_SIZE, 0, &mut ptr) };
        if rc4 != VK_SUCCESS || ptr.is_null() {
            unsafe {
                (fns.free_memory)(device, memory, std::ptr::null());
                (fns.destroy_buffer)(device, buffer, std::ptr::null());
            }
            return Err(RoarError::backend(format!("vkMapMemory failed: {rc4}")));
        }
        mapped = ptr.cast::<u8>();
    }

    Ok(VkBuf {
        buffer,
        memory,
        size: usable,
        alloc_size,
        mapped,
        is_coherent,
        is_host_cached,
        is_device_local,
    })
}

/// Pre-fault a non-coherent `HOST_CACHED` readback buffer using ONLY `read_volatile`
/// (never writes dirty CPU cache lines that could overwrite GPU output!).
pub fn prefault_read_volatile(buf: &VkBuf) {
    if buf.mapped.is_null() || buf.size == 0 {
        return;
    }
    let step = 4096usize;
    let mut off = 0usize;
    while off < buf.size {
        unsafe {
            let _ = std::ptr::read_volatile(buf.mapped.add(off));
        }
        off += step;
    }
    unsafe {
        let _ = std::ptr::read_volatile(buf.mapped.add(buf.size - 1));
    }
}

pub fn flush_host_buf(ctx: &VkContext, buf: &VkBuf, offset: usize, len: usize) -> RoarResult<()> {
    if buf.mapped.is_null() || buf.is_coherent || len == 0 {
        return Ok(());
    }
    let atom = ctx.non_coherent_atom_size.max(1);
    let start = (offset as u64 / atom) * atom;
    let end = align_up_u64((offset + len) as u64, atom).min(buf.alloc_size as u64);
    let range = VkMappedMemoryRange {
        s_type: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        p_next: std::ptr::null(),
        memory: buf.memory,
        offset: start,
        size: end - start,
    };
    let rc = unsafe { (ctx.fns.flush_mapped_memory_ranges)(ctx.device, 1, &range) };
    ctx.check_vk_rc("vkFlushMappedMemoryRanges", rc)
}

pub fn invalidate_host_buf(
    ctx: &VkContext,
    buf: &VkBuf,
    offset: usize,
    len: usize,
) -> RoarResult<()> {
    if buf.mapped.is_null() || buf.is_coherent || len == 0 {
        return Ok(());
    }
    let atom = ctx.non_coherent_atom_size.max(1);
    let start = (offset as u64 / atom) * atom;
    let end = align_up_u64((offset + len) as u64, atom).min(buf.alloc_size as u64);
    let range = VkMappedMemoryRange {
        s_type: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        p_next: std::ptr::null(),
        memory: buf.memory,
        offset: start,
        size: end - start,
    };
    let rc = unsafe { (ctx.fns.invalidate_mapped_memory_ranges)(ctx.device, 1, &range) };
    ctx.check_vk_rc("vkInvalidateMappedMemoryRanges", rc)
}

pub fn free_buffer(ctx: &VkContext, buf: &mut VkBuf) {
    if !buf.is_valid() {
        return;
    }
    unsafe {
        if !buf.mapped.is_null() && buf.memory != VK_NULL_HANDLE {
            (ctx.fns.unmap_memory)(ctx.device, buf.memory);
        }
        (ctx.fns.destroy_buffer)(ctx.device, buf.buffer, std::ptr::null());
        if buf.memory != VK_NULL_HANDLE {
            (ctx.fns.free_memory)(ctx.device, buf.memory, std::ptr::null());
        }
    }
    *buf = VkBuf::default();
}

/// Upload raw bytes into a `Device` buffer:
/// - UMA (`mapped != null`): zero-copy `memcpy` + optional flush.
/// - Discrete GPU: temporary host staging buffer + synchronous `vkCmdCopyBuffer`.
pub fn upload_device_buffer(ctx: &mut VkContext, bytes: &[u8]) -> RoarResult<VkBuf> {
    ctx.check_not_lost()?;
    let dst = alloc_buffer_raw(
        &ctx.fns,
        ctx.device,
        &ctx.mem_props,
        ctx.is_uma,
        bytes.len(),
        BufKind::Device,
    )?;
    if bytes.is_empty() {
        return Ok(dst);
    }

    if !dst.mapped.is_null() {
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.mapped, bytes.len());
        }
        flush_host_buf(ctx, &dst, 0, bytes.len())?;
        return Ok(dst);
    }

    let mut staging = alloc_buffer_raw(
        &ctx.fns,
        ctx.device,
        &ctx.mem_props,
        ctx.is_uma,
        bytes.len(),
        BufKind::Staging,
    )?;
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.mapped, bytes.len());
    }
    flush_host_buf(ctx, &staging, 0, bytes.len())?;

    ctx.begin_batch()?;
    let region = VkBufferCopy {
        src_offset: 0,
        dst_offset: 0,
        size: bytes.len() as VkDeviceSize,
    };
    unsafe {
        (ctx.fns.cmd_copy_buffer)(ctx.active_cb(), staging.buffer, dst.buffer, 1, &region);
    }
    ctx.barrier_transfer();
    let res = ctx.submit_and_wait();
    free_buffer(ctx, &mut staging);
    res?;
    Ok(dst)
}

/// Upload raw bytes into an existing `Device` buffer when large enough, otherwise (re)allocate.
pub fn upload_into_buf(ctx: &mut VkContext, buf: &mut VkBuf, bytes: &[u8]) -> RoarResult<()> {
    ctx.check_not_lost()?;
    let need = bytes.len().max(4);
    if !buf.is_valid() || buf.size < need {
        if buf.is_valid() {
            free_buffer(ctx, buf);
        }
        *buf = alloc_buffer_raw(
            &ctx.fns,
            ctx.device,
            &ctx.mem_props,
            ctx.is_uma,
            need,
            BufKind::Device,
        )?;
    }
    if bytes.is_empty() {
        return Ok(());
    }
    if !buf.mapped.is_null() {
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.mapped, bytes.len());
        }
        flush_host_buf(ctx, buf, 0, bytes.len())?;
        return Ok(());
    }

    let mut staging = alloc_buffer_raw(
        &ctx.fns,
        ctx.device,
        &ctx.mem_props,
        ctx.is_uma,
        bytes.len(),
        BufKind::Staging,
    )?;
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.mapped, bytes.len());
    }
    let res = (|| -> RoarResult<()> {
        flush_host_buf(ctx, &staging, 0, bytes.len())?;
        ctx.begin_batch()?;
        let region = VkBufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: bytes.len() as VkDeviceSize,
        };
        unsafe {
            (ctx.fns.cmd_copy_buffer)(ctx.active_cb(), staging.buffer, buf.buffer, 1, &region);
        }
        ctx.barrier_transfer();
        ctx.submit_and_wait()
    })();
    free_buffer(ctx, &mut staging);
    res
}

/// Read raw bytes from a `Device` buffer into `out`.
pub fn read_device_buffer(ctx: &mut VkContext, src: &VkBuf, out: &mut [u8]) -> RoarResult<()> {
    ctx.check_not_lost()?;
    if out.is_empty() {
        return Ok(());
    }
    debug_assert!(out.len() <= src.size);
    if !src.mapped.is_null() {
        invalidate_host_buf(ctx, src, 0, out.len())?;
        unsafe {
            std::ptr::copy_nonoverlapping(src.mapped, out.as_mut_ptr(), out.len());
        }
        return Ok(());
    }
    let mut rb = alloc_buffer_raw(
        &ctx.fns,
        ctx.device,
        &ctx.mem_props,
        ctx.is_uma,
        out.len(),
        BufKind::HostReadback,
    )?;
    prefault_read_volatile(&rb);
    ctx.begin_batch()?;
    let region = VkBufferCopy {
        src_offset: 0,
        dst_offset: 0,
        size: out.len() as VkDeviceSize,
    };
    unsafe {
        (ctx.fns.cmd_copy_buffer)(ctx.active_cb(), src.buffer, rb.buffer, 1, &region);
    }
    ctx.barrier_transfer();
    let res = ctx.submit_and_wait();
    if res.is_ok() {
        let _ = invalidate_host_buf(ctx, &rb, 0, out.len());
        unsafe {
            std::ptr::copy_nonoverlapping(rb.mapped, out.as_mut_ptr(), out.len());
        }
    }
    free_buffer(ctx, &mut rb);
    res
}

/// Release clean read-only file-backed mmap pages from RSS immediately after upload.
/// If `VK_ERROR_DEVICE_LOST` CPU fallback ever triggers, the OS transparently re-faults
/// the pages from the GGUF file.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn madvise_dontneed(slice: &[u8]) {
    use std::ffi::c_int;
    const MADV_DONTNEED: c_int = 4;
    const PAGE_4K: usize = 4096;
    unsafe extern "C" {
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
    let start = slice.as_ptr() as usize;
    let end = start.saturating_add(slice.len());
    let aligned_start = align_up_u64(start as u64, PAGE_4K as u64) as usize;
    let aligned_end = end & !(PAGE_4K - 1);
    if aligned_end > aligned_start {
        unsafe {
            let _ = madvise(
                aligned_start as *mut c_void,
                aligned_end - aligned_start,
                MADV_DONTNEED,
            );
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub fn madvise_dontneed(_slice: &[u8]) {}

/// Reference to an aligned sub-slice inside a slab buffer.
#[derive(Clone, Copy, Debug)]
pub struct SlabSlice {
    pub slab_idx: usize,
    pub word_off: u32,
}

/// Streaming slab allocator that eliminates the full-model host `Vec<Vec<u8>>` double-buffer:
/// - **Exact sizing**: given per-slab capacities computed from GGUF metadata (Pass 1, zero page
///   faults), every slab is allocated at its exact final size (capped at `<= 112 MiB`).
/// - **UMA zero-copy**: writes tensors straight into mapped `DEVICE_LOCAL | HOST_VISIBLE` memory.
/// - **Discrete GPU**: keeps at most one `<= 112 MiB` staging buffer and flushes each slab to
///   device memory as soon as it fills (then frees the staging buffer in `finish()`).
pub struct SlabWriter {
    caps: Vec<usize>,
    align_bytes: usize,
    cur_slab: usize,
    cur_off: usize,
    /// Active mapped destination pointer (UMA `VkBuf.mapped`, or discrete staging `VkBuf.mapped`).
    active_dst: Option<VkBuf>,
    /// Active staging buffer on discrete GPUs (transferred to `gpu_slabs` on flush).
    active_staging: Option<VkBuf>,
    gpu_slabs: Vec<VkBuf>,
    is_uma: bool,
}

impl SlabWriter {
    /// Pre-compute exact slab byte sizes (each `<= max_slab_bytes`) from tensor metadata.
    pub fn plan_slab_caps(
        tensor_sizes: &[usize],
        max_slab_bytes: usize,
        align_bytes: usize,
    ) -> Vec<usize> {
        let cap = max_slab_bytes.clamp(1024 * 1024, super::ffi::VK_SLAB_MAX_BYTES);
        let align = align_bytes.max(128);
        let mut caps = Vec::new();
        let mut cur = 0usize;
        for &sz in tensor_sizes {
            if sz == 0 {
                continue;
            }
            if cur == 0 {
                cur = sz;
            } else {
                let off = align_up_u64(cur as u64, align as u64) as usize;
                if off + sz <= cap {
                    cur = off + sz;
                } else {
                    caps.push(cur);
                    cur = sz;
                }
            }
        }
        if cur > 0 {
            caps.push(cur);
        }
        caps
    }

    pub fn new(ctx: &VkContext, caps: Vec<usize>, align_bytes: usize) -> Self {
        let cap_len = caps.len();
        Self {
            caps,
            align_bytes: align_bytes.max(128),
            cur_slab: 0,
            cur_off: 0,
            active_dst: None,
            active_staging: None,
            gpu_slabs: Vec::with_capacity(cap_len),
            is_uma: ctx.is_uma,
        }
    }

    fn flush_active(&mut self, ctx: &mut VkContext) -> RoarResult<()> {
        if let Some(mut dst) = self.active_dst.take() {
            if self.is_uma {
                flush_host_buf(ctx, &dst, 0, self.cur_off)?;
                self.gpu_slabs.push(dst);
            } else {
                let mut staging = self.active_staging.take().expect("staging paired with dst");
                flush_host_buf(ctx, &staging, 0, self.cur_off)?;
                let copy_len = self.cur_off;
                if copy_len > 0 {
                    ctx.begin_batch()?;
                    let region = VkBufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: copy_len as VkDeviceSize,
                    };
                    unsafe {
                        (ctx.fns.cmd_copy_buffer)(
                            ctx.active_cb(),
                            staging.buffer,
                            dst.buffer,
                            1,
                            &region,
                        );
                    }
                    ctx.barrier_transfer();
                    let res = ctx.submit_and_wait();
                    free_buffer(ctx, &mut staging);
                    if let Err(e) = res {
                        free_buffer(ctx, &mut dst);
                        return Err(e);
                    }
                } else {
                    free_buffer(ctx, &mut staging);
                }
                self.gpu_slabs.push(dst);
            }
            self.cur_slab += 1;
            self.cur_off = 0;
        }
        Ok(())
    }

    fn ensure_slot(&mut self, ctx: &mut VkContext, byte_len: usize) -> RoarResult<(usize, usize)> {
        if byte_len == 0 {
            return Ok((self.cur_slab, 0));
        }
        if self.active_dst.is_some() {
            let cap = self.caps[self.cur_slab];
            let off = align_up_u64(self.cur_off as u64, self.align_bytes as u64) as usize;
            if off + byte_len <= cap {
                return Ok((self.cur_slab, off));
            }
            self.flush_active(ctx)?;
        }

        let cap = self.caps.get(self.cur_slab).copied().ok_or_else(|| {
            RoarError::backend("SlabWriter: exhausted pre-planned slab capacity")
        })?;
        if byte_len > cap {
            return Err(RoarError::backend(format!(
                "SlabWriter: tensor ({byte_len} B) exceeds planned slab ({cap} B)"
            )));
        }

        let dst = alloc_buffer_raw(
            &ctx.fns,
            ctx.device,
            &ctx.mem_props,
            ctx.is_uma,
            cap,
            BufKind::Device,
        )?;
        if self.is_uma {
            if dst.mapped.is_null() {
                // Rare UMA fallback where driver returned non-host-visible DEVICE_LOCAL.
                let staging = alloc_buffer_raw(
                    &ctx.fns,
                    ctx.device,
                    &ctx.mem_props,
                    ctx.is_uma,
                    cap,
                    BufKind::Staging,
                )?;
                self.is_uma = false;
                self.active_staging = Some(staging);
            }
        } else {
            let staging = alloc_buffer_raw(
                &ctx.fns,
                ctx.device,
                &ctx.mem_props,
                ctx.is_uma,
                cap,
                BufKind::Staging,
            )?;
            self.active_staging = Some(staging);
        }
        self.active_dst = Some(dst);
        self.cur_off = 0;
        Ok((self.cur_slab, 0))
    }

    #[inline]
    fn write_ptr(&self) -> *mut u8 {
        if self.is_uma {
            self.active_dst.as_ref().expect("active dst").mapped
        } else {
            self.active_staging.as_ref().expect("active staging").mapped
        }
    }

    /// Reserve `byte_len` aligned bytes inside the current slab and return `(slice, mut_ptr)`.
    ///
    /// # Safety
    /// The returned pointer is valid for `byte_len` bytes until the next method call on `self`.
    pub unsafe fn reserve_ptr(
        &mut self,
        ctx: &mut VkContext,
        byte_len: usize,
    ) -> RoarResult<(SlabSlice, *mut u8)> {
        if byte_len == 0 {
            return Ok((
                SlabSlice {
                    slab_idx: 0,
                    word_off: 0,
                },
                std::ptr::null_mut(),
            ));
        }
        let (slab_idx, off) = self.ensure_slot(ctx, byte_len)?;
        let ptr = self.write_ptr();
        if off > self.cur_off {
            unsafe {
                std::ptr::write_bytes(ptr.add(self.cur_off), 0, off - self.cur_off);
            }
        }
        self.cur_off = off + byte_len;
        Ok((
            SlabSlice {
                slab_idx,
                word_off: (off / 4) as u32,
            },
            unsafe { ptr.add(off) },
        ))
    }

    /// Reserve `byte_len` aligned bytes inside the current slab and pass `&mut [u8]` to `fill`.
    pub fn write_with<F>(
        &mut self,
        ctx: &mut VkContext,
        byte_len: usize,
        fill: F,
    ) -> RoarResult<SlabSlice>
    where
        F: FnOnce(&mut [u8]),
    {
        if byte_len == 0 {
            return Ok(SlabSlice {
                slab_idx: 0,
                word_off: 0,
            });
        }
        let (sl, ptr) = unsafe { self.reserve_ptr(ctx, byte_len)? };
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr, byte_len) };
        fill(slice);
        Ok(sl)
    }

    /// Stream a GGUF `Q8_0` tensor `[n, k]` straight into `qs_w` and `sc_w` with zero intermediate
    /// `Vec` allocations, returning `(qs_slice, sc_slice, row_qs_words, row_sc_words)`.
    pub fn stream_q8_0(
        ctx: &mut VkContext,
        qs_w: &mut SlabWriter,
        sc_w: &mut SlabWriter,
        src_bytes: &[u8],
        rows: usize,
        cols: usize,
    ) -> RoarResult<(SlabSlice, SlabSlice, u32, u32)> {
        let (row_qs_words, row_sc_words) = super::matrix::q8_0_soa_strides(cols);
        let qs_len = rows * row_qs_words * 4;
        let sc_len = rows * row_sc_words * 4;
        let (q_sl, q_ptr) = unsafe { qs_w.reserve_ptr(ctx, qs_len)? };
        let (s_sl, s_ptr) = unsafe { sc_w.reserve_ptr(ctx, sc_len)? };
        unsafe {
            let q_dst = std::slice::from_raw_parts_mut(q_ptr, qs_len);
            let s_dst = std::slice::from_raw_parts_mut(s_ptr, sc_len);
            super::matrix::pack_q8_0_soa_into(src_bytes, rows, cols, q_dst, s_dst);
        }
        Ok((q_sl, s_sl, row_qs_words as u32, row_sc_words as u32))
    }

    pub fn push_bytes(&mut self, ctx: &mut VkContext, bytes: &[u8]) -> RoarResult<SlabSlice> {
        self.write_with(ctx, bytes.len(), |dst| {
            dst.copy_from_slice(bytes);
        })
    }

    pub fn push_f32(&mut self, ctx: &mut VkContext, data: &[f32]) -> RoarResult<SlabSlice> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
        };
        self.push_bytes(ctx, bytes)
    }

    /// Flush the final slab and return owned GPU buffers.
    pub fn finish(mut self, ctx: &mut VkContext) -> RoarResult<Vec<VkBuf>> {
        self.flush_active(ctx)?;
        Ok(self.gpu_slabs)
    }

    /// Cleanly free any already-allocated GPU slabs on early error.
    pub fn abort(mut self, ctx: &VkContext) {
        if let Some(mut s) = self.active_staging.take() {
            free_buffer(ctx, &mut s);
        }
        if let Some(mut d) = self.active_dst.take() {
            free_buffer(ctx, &mut d);
        }
        for mut b in self.gpu_slabs.drain(..) {
            free_buffer(ctx, &mut b);
        }
    }
}

/// Accumulates host-side data into slabs capped at `<= 112 MiB` (respecting Android
/// `maxMemoryAllocationCount` and `maxStorageBufferRange`), then uploads each slab once.
pub struct SlabBuilder {
    max_slab_bytes: usize,
    align_bytes: usize,
    slabs: Vec<Vec<u8>>,
}

impl SlabBuilder {
    pub fn new(max_storage_range: usize) -> Self {
        Self::new_aligned(max_storage_range, 128)
    }

    pub fn new_aligned(max_storage_range: usize, align_bytes: usize) -> Self {
        let cap = max_storage_range
            .clamp(1024 * 1024, super::ffi::VK_SLAB_MAX_BYTES);
        Self {
            max_slab_bytes: cap,
            align_bytes: align_bytes.max(128),
            slabs: Vec::new(),
        }
    }

    pub fn push_u32(&mut self, data: &[u32]) -> RoarResult<SlabSlice> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
        };
        self.push_bytes_aligned(bytes, self.align_bytes)
    }

    pub fn push_f32(&mut self, data: &[f32]) -> RoarResult<SlabSlice> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
        };
        self.push_bytes_aligned(bytes, self.align_bytes)
    }

    fn push_bytes_aligned(&mut self, bytes: &[u8], align: usize) -> RoarResult<SlabSlice> {
        if bytes.len() > self.max_slab_bytes {
            return Err(RoarError::backend(format!(
                "single weight tensor ({} B) exceeds slab cap ({} B)",
                bytes.len(),
                self.max_slab_bytes
            )));
        }

        if let Some(last) = self.slabs.last_mut() {
            let off = align_up_u64(last.len() as u64, align as u64) as usize;
            if off + bytes.len() <= self.max_slab_bytes {
                last.resize(off, 0);
                last.extend_from_slice(bytes);
                return Ok(SlabSlice {
                    slab_idx: self.slabs.len() - 1,
                    word_off: (off / 4) as u32,
                });
            }
        }

        let mut slab = Vec::with_capacity(bytes.len().max(4096));
        slab.extend_from_slice(bytes);
        let slab_idx = self.slabs.len();
        self.slabs.push(slab);
        Ok(SlabSlice {
            slab_idx,
            word_off: 0,
        })
    }

    pub fn upload(self, ctx: &mut VkContext) -> RoarResult<Vec<VkBuf>> {
        let mut out = Vec::with_capacity(self.slabs.len());
        for s in self.slabs {
            out.push(upload_device_buffer(ctx, &s)?);
        }
        Ok(out)
    }
}
