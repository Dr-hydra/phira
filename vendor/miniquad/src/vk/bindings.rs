use super::*;

pub(super) type ImageKey = (vk::ImageView, vk::Sampler);
type UniformKey = (vk::Buffer, usize);
const SETS: u32 = 256;
const PAIRS: u32 = 512;

/// Pools are reset with their frame fence, never individually freed. All
/// programs declare the same set 0, and set 1 is determined by its slot count.
/// The actual image view + sampler disambiguate resizes and filtering changes.
pub(super) struct Descriptors {
    device: ash::Device,
    pools: Vec<vk::DescriptorPool>,
    current: usize,
    sets: u32,
    pairs: u32,
    uniforms: HashMap<UniformKey, vk::DescriptorSet>,
    single: HashMap<ImageKey, vk::DescriptorSet>,
    multiple: HashMap<Box<[ImageKey]>, vk::DescriptorSet>,
    infos: Vec<vk::DescriptorImageInfo>,
}

impl Descriptors {
    pub fn new(device: &ash::Device) -> Self {
        Self {
            device: device.clone(),
            pools: vec![],
            current: 0,
            sets: 0,
            pairs: 0,
            uniforms: HashMap::new(),
            single: HashMap::new(),
            multiple: HashMap::new(),
            infos: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        for &pool in self.pools.iter().take(self.current + 1) {
            unsafe {
                self.device
                    .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
                    .expect("reset descriptor pool");
            }
        }
        self.current = 0;
        self.sets = 0;
        self.pairs = 0;
        self.uniforms.clear();
        self.single.clear();
        self.multiple.clear();
    }

    fn alloc(&mut self, layout: vk::DescriptorSetLayout, pairs: u32) -> vk::DescriptorSet {
        use vk::DescriptorType as D;
        if self.sets == SETS || self.pairs + pairs > PAIRS {
            self.current += 1;
            self.sets = 0;
            self.pairs = 0;
        }
        if self.current == self.pools.len() {
            let sizes = [
                vk::DescriptorPoolSize {
                    ty: D::UNIFORM_BUFFER_DYNAMIC,
                    descriptor_count: SETS,
                },
                vk::DescriptorPoolSize {
                    ty: D::SAMPLED_IMAGE,
                    descriptor_count: PAIRS,
                },
                vk::DescriptorPoolSize {
                    ty: D::SAMPLER,
                    descriptor_count: PAIRS,
                },
            ];
            let info = vk::DescriptorPoolCreateInfo::default().max_sets(SETS).pool_sizes(&sizes);
            self.pools
                .push(unsafe { self.device.create_descriptor_pool(&info, None).expect("create Vulkan descriptor pool") });
        }
        self.sets += 1;
        self.pairs += pairs;
        let layouts = [layout];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.pools[self.current])
            .set_layouts(&layouts);
        unsafe { self.device.allocate_descriptor_sets(&info).expect("allocate Vulkan descriptor set")[0] }
    }

    pub fn uniform(&mut self, layout: vk::DescriptorSetLayout, buffer: vk::Buffer, size: usize) -> vk::DescriptorSet {
        if let Some(&set) = self.uniforms.get(&(buffer, size)) {
            return set;
        }
        let set = self.alloc(layout, 0);
        let data = [vk::DescriptorBufferInfo::default().buffer(buffer).range(size as u64)];
        let update = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .buffer_info(&data);
        unsafe {
            self.device.update_descriptor_sets(&[update], &[]);
        }
        self.uniforms.insert((buffer, size), set);
        set
    }

    pub fn images(&mut self, layout: vk::DescriptorSetLayout, keys: &[ImageKey]) -> vk::DescriptorSet {
        let cached = match keys {
            [key] => self.single.get(key),
            _ => self.multiple.get(keys),
        };
        if let Some(&set) = cached {
            return set;
        }
        let set = self.alloc(layout, keys.len() as u32);
        self.infos.clear();
        self.infos.extend(keys.iter().map(|&(view, sampler)| {
            vk::DescriptorImageInfo::default()
                .image_view(view)
                .sampler(sampler)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        }));
        for (index, image) in self.infos.iter().enumerate() {
            let data = std::slice::from_ref(image);
            let write = vk::WriteDescriptorSet::default().dst_set(set).image_info(data);
            let writes = [
                write.dst_binding(index as u32 * 2).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE),
                write.dst_binding(index as u32 * 2 + 1).descriptor_type(vk::DescriptorType::SAMPLER),
            ];
            unsafe {
                self.device.update_descriptor_sets(&writes, &[]);
            }
        }
        if let [key] = keys {
            self.single.insert(*key, set);
        } else {
            self.multiple.insert(keys.into(), set);
        }
        set
    }
}
impl Drop for Descriptors {
    fn drop(&mut self) {
        for pool in self.pools.drain(..) {
            unsafe {
                self.device.destroy_descriptor_pool(pool, None);
            }
        }
    }
}
