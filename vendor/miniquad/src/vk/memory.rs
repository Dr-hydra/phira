use super::*;
use gpu_alloc::{Config, GpuAllocator, MemoryBlock, Request, UsageFlags};
use gpu_alloc_ash::AshMemoryDevice;
use std::{cell::Cell, ptr::NonNull};

// Only optimal-tiled images share these blocks. Linear buffer memory is kept
// separate so adjacent allocations cannot alias a bufferImageGranularity page.
pub(super) struct ImageHeap {
    device: ash::Device,
    allocator: RefCell<GpuAllocator<vk::DeviceMemory>>,
}

impl ImageHeap {
    pub fn new(device: &ash::Device, instance: &ash::Instance, physical: vk::PhysicalDevice) -> Self {
        let properties = unsafe { gpu_alloc_ash::device_properties(instance, vk::API_VERSION_1_0, physical).expect("Vulkan memory properties") };
        let config = Config {
            dedicated_threshold: 8 << 20,
            preferred_dedicated_threshold: 1 << 20,
            transient_dedicated_threshold: 16 << 20,
            starting_free_list_chunk: 1 << 20,
            final_free_list_chunk: 8 << 20,
            minimal_buddy_size: 1024,
            initial_buddy_dedicated_size: 2 << 20,
        };
        Self {
            device: device.clone(),
            allocator: RefCell::new(GpuAllocator::new(config, properties)),
        }
    }

    pub fn cleanup(&self) {
        unsafe {
            self.allocator.borrow_mut().cleanup(AshMemoryDevice::wrap(&self.device));
        }
    }
}

pub(super) struct Image {
    pub handle: vk::Image,
    pub view: vk::ImageView,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    pub levels: u32,
    pub samples: vk::SampleCountFlags,
    pub aspect: vk::ImageAspectFlags,
    pub layout: Cell<vk::ImageLayout>,
    heap: Rc<ImageHeap>,
    memory: Option<MemoryBlock<vk::DeviceMemory>>,
}

impl Drop for Image {
    fn drop(&mut self) {
        let device = &self.heap.device;
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.handle, None);
            if let Some(memory) = self.memory.take() {
                self.heap.allocator.borrow_mut().dealloc(AshMemoryDevice::wrap(device), memory);
            }
        }
    }
}

impl Gpu {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_image(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
        levels: u32,
        samples: vk::SampleCountFlags,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> Rc<Image> {
        let (width, height) = (width.max(1), height.max(1));
        assert!(width <= self.limits.max_image_dimension2_d && height <= self.limits.max_image_dimension2_d);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(levels)
            .array_layers(1)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage);
        unsafe {
            let handle = self.device.create_image(&info, None).expect("create image");
            let mut image = Image {
                handle,
                view: vk::ImageView::null(),
                width,
                height,
                format,
                levels,
                samples,
                aspect,
                layout: Cell::new(vk::ImageLayout::UNDEFINED),
                heap: self.heap.clone(),
                memory: None,
            };
            let req = self.device.get_image_memory_requirements(handle);
            let block = self
                .heap
                .allocator
                .borrow_mut()
                .alloc(
                    AshMemoryDevice::wrap(&self.device),
                    Request {
                        size: req.size,
                        align_mask: req.alignment - 1,
                        memory_types: req.memory_type_bits,
                        usage: UsageFlags::FAST_DEVICE_ACCESS,
                    },
                )
                .expect("allocate image");
            let memory = image.memory.insert(block);
            self.device
                .bind_image_memory(handle, *memory.memory(), memory.offset())
                .expect("bind image memory");
            let view = vk::ImageViewCreateInfo::default()
                .image(handle)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(image.range());
            image.view = self.device.create_image_view(&view, None).expect("create image view");
            Rc::new(image)
        }
    }

    /// One graphics queue owns every image. The tracked state follows command
    /// order even across frame slots, including updates between two draws.
    pub(super) fn transition(&mut self, image: &Image, new: vk::ImageLayout) {
        // Preserve a queued fullscreen source if it is reused before present.
        if self.screen_source.as_ref().is_some_and(|src| src.handle == image.handle)
            && matches!(new, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL | vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        {
            self.materialize_screen();
        }
        let old = image.layout.get();
        if old == new && matches!(new, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL | vk::ImageLayout::TRANSFER_SRC_OPTIMAL) {
            return;
        }
        self.end_pass();
        let (from, src) = scope(old);
        let (to, dst) = scope(new);
        let barrier = vk::ImageMemoryBarrier::default()
            .old_layout(old)
            .new_layout(new)
            .src_access_mask(src)
            .dst_access_mask(dst)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image.handle)
            .subresource_range(image.range());
        let cmd = self.cmd();
        unsafe {
            self.device
                .cmd_pipeline_barrier(cmd, from, to, vk::DependencyFlags::empty(), &[], &[], &[barrier])
        };
        image.layout.set(new);
    }
    pub(super) fn readback_buffer(&self, size: usize) -> MappedBuffer {
        MappedBuffer::new(&self.device, &self.memory_properties, size, vk::BufferUsageFlags::TRANSFER_DST)
    }
}

impl Image {
    fn range(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(self.aspect)
            .layer_count(1)
            .level_count(self.levels)
    }
}

fn scope(layout: vk::ImageLayout) -> (vk::PipelineStageFlags, vk::AccessFlags) {
    use vk::{AccessFlags as A, ImageLayout as L, PipelineStageFlags as S};
    match layout {
        L::UNDEFINED => (S::TOP_OF_PIPE, A::empty()),
        L::COLOR_ATTACHMENT_OPTIMAL => (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE),
        L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => {
            (S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS, A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE)
        }
        L::TRANSFER_SRC_OPTIMAL => (S::TRANSFER, A::TRANSFER_READ),
        L::TRANSFER_DST_OPTIMAL => (S::TRANSFER, A::TRANSFER_WRITE),
        L::SHADER_READ_ONLY_OPTIMAL => (S::VERTEX_SHADER | S::FRAGMENT_SHADER, A::SHADER_READ),
        _ => unreachable!("untracked Vulkan layout {:?}", layout),
    }
}

/// Persistently mapped linear page. CPU writes are disjoint until its frame's
/// fence signals. Non-coherent memory uses one flush per used page on submit.
pub(super) struct MappedBuffer {
    device: ash::Device,
    pub handle: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: NonNull<u8>,
    size: usize,
    coherent: bool,
}

impl MappedBuffer {
    pub fn new(device: &ash::Device, props: &vk::PhysicalDeviceMemoryProperties, size: usize, usage: vk::BufferUsageFlags) -> Self {
        use vk::MemoryPropertyFlags as P;
        assert!(size > 0 && size <= isize::MAX as usize);
        unsafe {
            let handle = device
                .create_buffer(&vk::BufferCreateInfo::default().size(size as u64).usage(usage), None)
                .expect("create stream buffer");
            let requirements = device.get_buffer_memory_requirements(handle);
            let readback = usage.contains(vk::BufferUsageFlags::TRANSFER_DST);
            let mut candidates = props.memory_types[..props.memory_type_count as usize]
                .iter()
                .enumerate()
                .filter(|(i, t)| requirements.memory_type_bits & (1 << i) != 0 && t.property_flags.contains(P::HOST_VISIBLE))
                .collect::<Vec<_>>();
            candidates.sort_by_key(|(_, t)| {
                let flags = t.property_flags;
                (readback && flags.contains(P::HOST_CACHED), flags.contains(P::HOST_COHERENT), !readback && flags.contains(P::DEVICE_LOCAL))
            });
            // Some desktop GPUs expose only a small host-visible local heap.
            for (index, ty) in candidates.into_iter().rev() {
                let alloc = vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(index as u32);
                let Ok(memory) = device.allocate_memory(&alloc, None) else { continue };
                let Ok(mapped) = device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) else {
                    device.free_memory(memory, None);
                    continue;
                };
                device.bind_buffer_memory(handle, memory, 0).expect("bind stream buffer");
                return Self {
                    device: device.clone(),
                    handle,
                    memory,
                    ptr: NonNull::new(mapped.cast()).unwrap(),
                    size,
                    coherent: ty.property_flags.contains(P::HOST_COHERENT),
                };
            }
            device.destroy_buffer(handle, None);
            panic!("no host-visible memory for {} bytes", size);
        }
    }
    fn range(&self) -> vk::MappedMemoryRange<'_> {
        vk::MappedMemoryRange::default().memory(self.memory).size(vk::WHOLE_SIZE)
    }
    pub fn write(&mut self, offset: usize, data: &[u8]) {
        assert!(offset <= self.size && data.len() <= self.size - offset);
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.as_ptr().add(offset), data.len());
        }
    }
    pub fn flush(&self) {
        if !self.coherent {
            unsafe {
                self.device.flush_mapped_memory_ranges(&[self.range()]).expect("flush Vulkan upload");
            }
        }
    }
    /// Only read after the transfer fence has signalled.
    pub fn read(&self, dst: &mut [u8]) {
        assert!(dst.len() <= self.size);
        unsafe {
            if !self.coherent {
                self.device
                    .invalidate_mapped_memory_ranges(&[self.range()])
                    .expect("invalidate Vulkan readback");
            }
            std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), dst.as_mut_ptr(), dst.len());
        }
    }
}

impl Drop for MappedBuffer {
    fn drop(&mut self) {
        unsafe {
            self.device.unmap_memory(self.memory);
            self.device.destroy_buffer(self.handle, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

// Grow to a new page without breaking the render pass. Keep old pages alive
// until the fence, then reuse the largest ordinary page on the next frame.
pub(super) struct UploadArena {
    usage: vk::BufferUsageFlags,
    next_size: usize,
    pages: Vec<MappedBuffer>,
    used: usize,
}

impl UploadArena {
    pub fn new(usage: vk::BufferUsageFlags, initial: usize) -> Self {
        Self {
            usage,
            next_size: initial,
            pages: Vec::new(),
            used: 0,
        }
    }
    pub fn push(&mut self, device: &ash::Device, properties: &vk::PhysicalDeviceMemoryProperties, data: &[u8], align: usize) -> (vk::Buffer, u64) {
        let mut start = self.used.next_multiple_of(align);
        if self.pages.last().is_none_or(|p| start + data.len() > p.size) {
            let size = self.next_size.max(data.len().next_power_of_two());
            self.pages.push(MappedBuffer::new(device, properties, size, self.usage));
            self.next_size = (size * 2).min(16 << 20);
            start = 0;
        }
        let page = self.pages.last_mut().unwrap();
        page.write(start, data);
        self.used = start + data.len();
        (page.handle, start as u64)
    }
    pub fn flush(&self) {
        if self.used != 0 {
            for page in &self.pages {
                page.flush();
            }
        }
    }
    pub fn reset(&mut self) {
        if self.pages.len() > 1 || self.pages.last().is_some_and(|p| p.size > 16 << 20) {
            self.pages.retain(|p| p.size <= 16 << 20);
            if let Some(last) = self.pages.pop() {
                self.pages.clear();
                self.pages.push(last);
            } else {
                self.next_size = 1 << 20;
            }
        }
        self.used = 0;
    }
    #[cfg(test)]
    pub fn capacity(&self) -> usize {
        self.pages.last().map_or(0, |p| p.size)
    }
}
