use super::*;
use bindings::Descriptors;
use draw::DrawState;
use memory::UploadArena;

pub(super) const FRAMES_IN_FLIGHT: usize = 2;

/// A slot is reused only after its submission completes. Transient descriptors,
/// mapped pages, command buffers and retired resources have the same lifetime.
pub(super) struct Frame {
    device: ash::Device,
    pool: vk::CommandPool,
    pub cmd: vk::CommandBuffer,
    fence: vk::Fence,
    submitted: bool,
    pub geometry: UploadArena,
    staging: UploadArena,
    pub descriptors: Descriptors,
    pub state: DrawState,
    images: Vec<Rc<Image>>,
    targets: Vec<Target>,
    variants: Vec<pipeline::Variant>,
}

impl Frame {
    pub fn new(device: &ash::Device, family: u32) -> Self {
        use vk::BufferUsageFlags as U;
        unsafe {
            let info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(family)
                .flags(vk::CommandPoolCreateFlags::TRANSIENT);
            let pool = device.create_command_pool(&info, None).expect("create command pool");
            let allocate = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
            let cmd = device.allocate_command_buffers(&allocate).expect("allocate frame commands")[0];
            let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).expect("frame fence");
            Self {
                device: device.clone(),
                pool,
                cmd,
                fence,
                submitted: false,
                geometry: UploadArena::new(U::VERTEX_BUFFER | U::INDEX_BUFFER | U::UNIFORM_BUFFER, 1 << 20),
                staging: UploadArena::new(U::TRANSFER_SRC, 256 << 10),
                descriptors: Descriptors::new(device),
                state: DrawState::default(),
                images: Vec::new(),
                targets: Vec::new(),
                variants: Vec::new(),
            }
        }
    }

    fn begin(&mut self) {
        unsafe {
            if self.submitted {
                self.device.wait_for_fences(&[self.fence], true, u64::MAX).expect("wait for Vulkan frame");
                self.device.reset_fences(&[self.fence]).expect("reset Vulkan fence");
                self.device
                    .reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())
                    .expect("reset frame commands");
                self.submitted = false;
                self.descriptors.reset();
                self.geometry.reset();
                self.staging.reset();
                self.targets.clear();
                self.images.clear();
                self.variants.clear();
            }
            let info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device.begin_command_buffer(self.cmd, &info).expect("begin frame");
        }
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_fence(self.fence, None);
        }
    }
}

impl Gpu {
    pub(super) fn prepare_frame(&mut self) -> usize {
        if !self.recording {
            self.frames[self.slot].begin();
            self.recording = true;
        }
        self.slot
    }

    pub(super) fn cmd(&mut self) -> vk::CommandBuffer {
        let slot = self.prepare_frame();
        self.frames[slot].cmd
    }

    pub(super) fn stage(&mut self, data: &[u8]) -> (vk::Buffer, vk::DeviceSize) {
        let slot = self.prepare_frame();
        self.frames[slot].staging.push(&self.device, &self.memory_properties, data, 4)
    }

    // All submissions use one queue. Waiting for the newest reference is
    // sufficient, including deletes between present and the next frame.
    fn last_frame(&mut self) -> Option<&mut Frame> {
        if self.recording {
            return Some(&mut self.frames[self.slot]);
        }
        let last = (self.slot + FRAMES_IN_FLIGHT - 1) % FRAMES_IN_FLIGHT;
        self.frames[last].submitted.then(move || &mut self.frames[last])
    }
    pub(super) fn retire(&mut self, image: Rc<Image>) {
        if let Some(f) = self.last_frame() {
            f.images.push(image);
        }
    }
    pub(super) fn retire_target(&mut self, target: Target) {
        if let Some(f) = self.last_frame() {
            f.targets.push(target);
        }
    }

    pub(super) fn retire_variants(&mut self, variants: Vec<pipeline::Variant>) {
        if let Some(f) = self.last_frame() {
            f.variants.extend(variants);
        }
    }

    pub(super) fn end_pass(&mut self) {
        if self.pass.take().is_some() {
            unsafe {
                self.device.cmd_end_render_pass(self.frames[self.slot].cmd);
            }
        }
    }

    pub(super) fn submit(&mut self, wait: vk::Semaphore, stage: vk::PipelineStageFlags, signal: vk::Semaphore) {
        self.end_pass();
        if !self.recording {
            return;
        }
        let frame = &mut self.frames[self.slot];
        let commands = [frame.cmd];
        let waits = [wait];
        let stages = [stage];
        let signals = [signal];
        let mut info = vk::SubmitInfo::default().command_buffers(&commands);
        if wait != vk::Semaphore::null() {
            info = info.wait_semaphores(&waits).wait_dst_stage_mask(&stages);
        }
        if signal != vk::Semaphore::null() {
            info = info.signal_semaphores(&signals);
        }
        unsafe {
            self.device.end_command_buffer(frame.cmd).expect("end Vulkan frame");
            frame.staging.flush();
            frame.geometry.flush();
            self.device.queue_submit(self.queue, &[info], frame.fence).expect("submit Vulkan frame");
        }
        frame.submitted = true;
        self.slot = (self.slot + 1) % FRAMES_IN_FLIGHT;
        self.recording = false;
    }

    pub(crate) fn flush(&mut self) {
        self.submit(vk::Semaphore::null(), vk::PipelineStageFlags::empty(), vk::Semaphore::null());
    }

    pub(crate) fn finish(&mut self) {
        self.flush();
        unsafe {
            self.device.device_wait_idle().expect("Vulkan completion");
        }
    }
}
