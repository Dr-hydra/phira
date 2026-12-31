use super::memory::MappedBuffer;
use super::*;
use std::{ffi::CStr, sync::mpsc, thread};

type Job = Box<dyn FnOnce() + Send>;

/// A single device worker overlaps driver compilation with chart parsing.
/// The render thread owns all handles and joins the worker before teardown.
pub(super) struct Compiler {
    jobs: mpsc::Sender<Job>,
    thread: thread::JoinHandle<()>,
}

impl Compiler {
    pub fn new() -> Option<Self> {
        let (jobs, rx) = mpsc::channel::<Job>();
        let thread = thread::Builder::new()
            .name("VK pipelines".into())
            .spawn(move || {
                for job in rx {
                    job();
                }
            })
            .ok()?;
        Some(Self { jobs, thread })
    }
    pub fn finish(self) {
        drop(self.jobs);
        let _ = self.thread.join();
    }
}

/// A miniquad pipeline can target both single-sample textures and the MSAA
/// chart pass. Render passes using the same sample count have compatible
/// attachments if depth/stencil usage also matches. Load operations and
/// target dimensions can vary freely.
pub(super) struct PipelineState {
    device: ash::Device,
    pub shader: Shader,
    buffers: Box<[BufferLayout]>,
    attributes: Box<[VertexAttribute]>,
    pub uniforms: vk::DescriptorSetLayout,
    pub images: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    pub lookup_set: Option<vk::DescriptorSet>,
    lookup_layout: vk::DescriptorSetLayout,
    lookup_pool: vk::DescriptorPool,
    lookup_buffer: Option<MappedBuffer>,
    inputs: VertexInputs,
    compiled: Vec<(PipelineKey, vk::Pipeline)>,
    pending: Option<(PipelineKey, mpsc::Receiver<vk::Pipeline>)>,
}

#[derive(Copy, Clone, PartialEq)]
struct PipelineKey {
    samples: vk::SampleCountFlags,
    depth_attached: bool,
    params: PipelineParams,
}

impl PipelineState {
    #[cfg(test)]
    pub fn is_preparing(&self) -> bool {
        self.pending.is_some()
    }

    pub fn matches(&self, shader: Shader, buffers: &[BufferLayout], attrs: &[VertexAttribute]) -> bool {
        self.shader.0 == shader.0 && self.buffers.as_ref() == buffers && self.attributes.as_ref() == attrs
    }

    pub fn new(
        device: &ash::Device,
        shader: Shader,
        program: &shader::Program,
        buffers: &[BufferLayout],
        attrs: &[VertexAttribute],
        props: &vk::PhysicalDeviceMemoryProperties,
    ) -> Self {
        let mut pipeline = Self {
            device: device.clone(),
            shader,
            buffers: buffers.into(),
            attributes: attrs.into(),
            uniforms: vk::DescriptorSetLayout::null(),
            images: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            lookup_set: None,
            lookup_layout: vk::DescriptorSetLayout::null(),
            lookup_pool: vk::DescriptorPool::null(),
            lookup_buffer: None,
            inputs: vertex_inputs(buffers, attrs, &program.attributes),
            compiled: Vec::new(),
            pending: None,
        };

        // Identical set layouts let draws reuse descriptors across materials.
        let binding = |index, ty| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(index)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        };
        let uniforms = [binding(0, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)];
        let mut images = Vec::with_capacity(2 * program.images.len());
        for slot in 0..program.images.len() as u32 {
            images.push(binding(slot * 2, vk::DescriptorType::SAMPLED_IMAGE));
            images.push(binding(slot * 2 + 1, vk::DescriptorType::SAMPLER));
        }
        unsafe {
            pipeline.uniforms = device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&uniforms), None)
                .expect("Vulkan material uniform layout");
            pipeline.images = device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&images), None)
                .expect("Vulkan material image layout");
            if !program.lookup.is_empty() {
                pipeline.upload_lookup(props, &program.lookup);
            }
            let sets = [pipeline.uniforms, pipeline.images, pipeline.lookup_layout];
            let count = if pipeline.lookup_set.is_some() { 3 } else { 2 };
            pipeline.layout = device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets[..count]), None)
                .expect("Vulkan material pipeline layout");
        }
        pipeline
    }

    // Set 2 is immutable for the pipeline's lifetime. A separate pool keeps
    // it alive across per-frame descriptor resets and stream buffer growth.
    fn upload_lookup(&mut self, props: &vk::PhysicalDeviceMemoryProperties, rows: &[[f32; 4]]) {
        let size = std::mem::size_of_val(rows);
        let device = &self.device;
        let mut buffer = MappedBuffer::new(device, props, size, vk::BufferUsageFlags::STORAGE_BUFFER);
        // Each [f32; 4] is a contiguous 16-byte std430 vec4 with no padding.
        buffer.write(0, unsafe { std::slice::from_raw_parts(rows.as_ptr().cast::<u8>(), size) });
        buffer.flush();
        let ty = vk::DescriptorType::STORAGE_BUFFER;
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(ty)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let sizes = [vk::DescriptorPoolSize::default().ty(ty).descriptor_count(1)];
        unsafe {
            self.lookup_layout = device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                .expect("Vulkan table layout");
            self.lookup_pool = device
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().pool_sizes(&sizes).max_sets(1), None)
                .expect("Vulkan table descriptor pool");
            let layouts = [self.lookup_layout];
            let alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.lookup_pool)
                .set_layouts(&layouts);
            let set = device.allocate_descriptor_sets(&alloc).expect("Vulkan table descriptor")[0];
            let buffers = [vk::DescriptorBufferInfo::default().buffer(buffer.handle).range(size as u64)];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(ty)
                .buffer_info(&buffers);
            device.update_descriptor_sets(&[write], &[]);
            self.lookup_set = Some(set);
        }
        self.lookup_buffer = Some(buffer);
    }

    /// A single interleaved vertex stream can use draw_indexed's base_vertex.
    /// Separate vertex and instance streams still need individual offsets.
    pub fn vertex_stride(&self) -> Option<usize> {
        match self.inputs.bindings.as_slice() {
            [b] if b.binding == 0 && b.input_rate == vk::VertexInputRate::VERTEX && b.stride != 0 => Some(b.stride as usize),
            _ => None,
        }
    }

    pub fn prepare_effect(
        &mut self,
        compiler: &Compiler,
        program: &Program,
        mut params: PipelineParams,
        pass: vk::RenderPass,
        cache: vk::PipelineCache,
    ) {
        params.color_write.3 = false;
        let key = PipelineKey {
            params,
            samples: vk::SampleCountFlags::TYPE_1,
            depth_attached: false,
        };
        if self.pending.is_some() || self.compiled.iter().any(|(k, _)| *k == key) {
            return;
        }
        let modules = [program.vertex, program.fragment];
        let inputs = self.inputs.clone();
        let layout = self.layout;
        let device = self.device.clone();
        let (tx, rx) = mpsc::channel();
        let job = move || {
            if let Ok(handle) = Self::compile(&device, &inputs, layout, modules, key, pass, cache) {
                if tx.send(handle).is_err() {
                    unsafe {
                        device.destroy_pipeline(handle, None);
                    }
                }
            }
        };
        if compiler.jobs.send(Box::new(job)).is_ok() {
            self.pending = Some((key, rx));
        }
    }

    pub fn get(
        &mut self,
        program: &shader::Program,
        mut p: PipelineParams,
        samples: vk::SampleCountFlags,
        opaque: bool,
        pass: vk::RenderPass,
        cache: vk::PipelineCache,
        depth_attached: bool,
    ) -> vk::Pipeline {
        // RGB8 targets use RGBA8 storage. Preserve the clear alpha of 1 so
        // subsequent effects sample the same opaque color as the GL version.
        if opaque {
            p.color_write.3 = false;
        }
        // The reference is dynamic on a render pass, not baked into the pipeline.
        if let Some(stencil) = &mut p.stencil_test {
            stencil.front.test_ref = 0;
            stencil.back.test_ref = 0;
        }
        // Particle emitters can change their blend mode without replacing the handle.
        let key = PipelineKey {
            samples,
            depth_attached,
            params: p,
        };
        if let Some((_, pipeline)) = self.compiled.iter().find(|(k, _)| *k == key) {
            return *pipeline;
        }
        if self.pending.as_ref().is_some_and(|(k, _)| *k == key) {
            if let Ok(handle) = self.pending.take().unwrap().1.recv() {
                self.compiled.push((key, handle));
                return handle;
            }
        }
        let modules = [program.vertex, program.fragment];
        let pipeline = Self::compile(&self.device, &self.inputs, self.layout, modules, key, pass, cache).expect("Vulkan material pipeline");
        self.compiled.push((key, pipeline));
        pipeline
    }

    fn compile(
        device: &ash::Device,
        inputs: &VertexInputs,
        layout: vk::PipelineLayout,
        modules: [vk::ShaderModule; 2],
        key: PipelineKey,
        pass: vk::RenderPass,
        cache: vk::PipelineCache,
    ) -> Result<vk::Pipeline, vk::Result> {
        let PipelineKey {
            params: p,
            samples,
            depth_attached,
        } = key;
        let main = CStr::from_bytes_with_nul(b"main\0").unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(modules[0])
                .name(main),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(modules[1])
                .name(main),
        ];
        let inputs = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&inputs.bindings)
            .vertex_attribute_descriptions(&inputs.attrs);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(match p.primitive_type {
            PrimitiveType::Triangles => vk::PrimitiveTopology::TRIANGLE_LIST,
            PrimitiveType::Lines => vk::PrimitiveTopology::LINE_LIST,
        });
        let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let (slope_scale, units) = p.depth_write_offset.unwrap_or_default();
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .line_width(1.0)
            .depth_bias_enable(p.depth_write_offset.is_some())
            .depth_bias_constant_factor(units)
            .depth_bias_slope_factor(slope_scale)
            // The targets are bottom-up. Their framebuffer winding is the
            // opposite of what GL reports for the same clip-space coordinates.
            .front_face(match p.front_face_order {
                FrontFaceOrder::Clockwise => vk::FrontFace::COUNTER_CLOCKWISE,
                FrontFaceOrder::CounterClockwise => vk::FrontFace::CLOCKWISE,
            })
            .cull_mode(match p.cull_face {
                CullFace::Nothing => vk::CullModeFlags::NONE,
                CullFace::Front => vk::CullModeFlags::FRONT,
                CullFace::Back => vk::CullModeFlags::BACK,
            });
        let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);
        let depth = depth_stencil(p);
        let attachments = [color_target(p)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR, vk::DynamicState::STENCIL_REFERENCE];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&inputs)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .render_pass(pass);
        if depth_attached {
            info = info.depth_stencil_state(&depth);
        }
        // All referenced descriptions and their nested arrays remain live for
        // this call. Only the resulting handles outlive this scope.
        unsafe { device.create_graphics_pipelines(cache, &[info], None) }
            .map(|handles| handles[0])
            .map_err(|(_, err)| err)
    }
}

impl Drop for PipelineState {
    fn drop(&mut self) {
        // The context waits for all in-flight draws before dropping pipelines.
        unsafe {
            if let Some((_, rx)) = self.pending.take() {
                if let Ok(pipeline) = rx.recv() {
                    self.device.destroy_pipeline(pipeline, None);
                }
            }
            for &(_, pipeline) in &self.compiled {
                self.device.destroy_pipeline(pipeline, None);
            }
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_pool(self.lookup_pool, None);
            self.device.destroy_descriptor_set_layout(self.lookup_layout, None);
            self.device.destroy_descriptor_set_layout(self.images, None);
            self.device.destroy_descriptor_set_layout(self.uniforms, None);
        }
    }
}

#[derive(Clone, Default)]
struct VertexInputs {
    bindings: Vec<vk::VertexInputBindingDescription>,
    attrs: Vec<vk::VertexInputAttributeDescription>,
}

fn vertex_inputs(buffers: &[BufferLayout], attrs: &[VertexAttribute], locations: &std::collections::HashMap<String, u32>) -> VertexInputs {
    let mut inputs = VertexInputs::default();
    for (index, layout) in buffers.iter().enumerate() {
        let mut offset = 0;
        let first = inputs.attrs.len();
        for attr in attrs.iter().filter(|a| a.buffer_index == index) {
            if let Some(&location) = locations.get(attr.name) {
                let columns = if attr.format == VertexFormat::Mat4 { 4 } else { 1 };
                for column in 0..columns {
                    inputs.attrs.push(vk::VertexInputAttributeDescription {
                        binding: index as u32,
                        location: location + column,
                        format: vertex_format(attr.format),
                        offset: offset + column * 16,
                    });
                }
            }
            // Even attributes that an effect doesn't read contribute to the stride.
            offset += attr.format.byte_len() as u32;
        }
        // The particle post-process pass describes a second, unbound, empty slot.
        if first != inputs.attrs.len() {
            inputs.bindings.push(vk::VertexInputBindingDescription {
                binding: index as u32,
                stride: if layout.stride > 0 { layout.stride as u32 } else { offset },
                input_rate: match layout.step_func {
                    VertexStep::PerVertex => vk::VertexInputRate::VERTEX,
                    VertexStep::PerInstance => vk::VertexInputRate::INSTANCE,
                },
            });
        }
    }
    inputs
}

fn vertex_format(format: VertexFormat) -> vk::Format {
    use vk::Format as F;
    match format {
        VertexFormat::Float1 => F::R32_SFLOAT,
        VertexFormat::Float2 => F::R32G32_SFLOAT,
        VertexFormat::Float3 => F::R32G32B32_SFLOAT,
        VertexFormat::Float4 | VertexFormat::Mat4 => F::R32G32B32A32_SFLOAT,
        VertexFormat::Byte1 => F::R8_UNORM,
        VertexFormat::Byte2 => F::R8G8_UNORM,
        VertexFormat::Byte3 => F::R8G8B8_UNORM,
        VertexFormat::Byte4 => F::R8G8B8A8_UNORM,
        VertexFormat::Short1 => F::R16_UNORM,
        VertexFormat::Short2 => F::R16G16_UNORM,
        VertexFormat::Short3 => F::R16G16B16_UNORM,
        VertexFormat::Short4 => F::R16G16B16A16_UNORM,
        VertexFormat::Int1 => F::R32_UINT,
        VertexFormat::Int2 => F::R32G32_UINT,
        VertexFormat::Int3 => F::R32G32B32_UINT,
        VertexFormat::Int4 => F::R32G32B32A32_UINT,
    }
}

fn color_target(params: PipelineParams) -> vk::PipelineColorBlendAttachmentState {
    let (r, g, b, a) = params.color_write;
    let mut mask = vk::ColorComponentFlags::empty();
    use vk::ColorComponentFlags as Channel;
    for (write, flag) in [(r, Channel::R), (g, Channel::G), (b, Channel::B), (a, Channel::A)] {
        if write {
            mask |= flag;
        }
    }
    let state = vk::PipelineColorBlendAttachmentState::default().color_write_mask(mask);
    if let Some(color) = params.color_blend {
        let alpha = params.alpha_blend.unwrap_or(color);
        state
            .blend_enable(true)
            .src_color_blend_factor(blend_factor(color.sfactor))
            .dst_color_blend_factor(blend_factor(color.dfactor))
            .color_blend_op(blend_op(color.equation))
            .src_alpha_blend_factor(blend_factor(alpha.sfactor))
            .dst_alpha_blend_factor(blend_factor(alpha.dfactor))
            .alpha_blend_op(blend_op(alpha.equation))
    } else {
        state
    }
}

fn blend_op(equation: Equation) -> vk::BlendOp {
    match equation {
        Equation::Add => vk::BlendOp::ADD,
        Equation::Subtract => vk::BlendOp::SUBTRACT,
        Equation::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
    }
}

fn blend_factor(factor: BlendFactor) -> vk::BlendFactor {
    use vk::BlendFactor as F;
    match factor {
        BlendFactor::Zero => F::ZERO,
        BlendFactor::One => F::ONE,
        BlendFactor::SourceAlphaSaturate => F::SRC_ALPHA_SATURATE,
        BlendFactor::Value(BlendValue::SourceColor) => F::SRC_COLOR,
        BlendFactor::Value(BlendValue::SourceAlpha) => F::SRC_ALPHA,
        BlendFactor::Value(BlendValue::DestinationColor) => F::DST_COLOR,
        BlendFactor::Value(BlendValue::DestinationAlpha) => F::DST_ALPHA,
        BlendFactor::OneMinusValue(BlendValue::SourceColor) => F::ONE_MINUS_SRC_COLOR,
        BlendFactor::OneMinusValue(BlendValue::SourceAlpha) => F::ONE_MINUS_SRC_ALPHA,
        BlendFactor::OneMinusValue(BlendValue::DestinationColor) => F::ONE_MINUS_DST_COLOR,
        BlendFactor::OneMinusValue(BlendValue::DestinationAlpha) => F::ONE_MINUS_DST_ALPHA,
    }
}

fn depth_stencil(params: PipelineParams) -> vk::PipelineDepthStencilStateCreateInfo<'static> {
    use vk::CompareOp as C;
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(params.depth_write || params.depth_test != Comparison::Always)
        .depth_write_enable(params.depth_write)
        .depth_compare_op(match params.depth_test {
            Comparison::Always => C::ALWAYS,
            Comparison::Never => C::NEVER,
            Comparison::Less => C::LESS,
            Comparison::LessOrEqual => C::LESS_OR_EQUAL,
            Comparison::Greater => C::GREATER,
            Comparison::GreaterOrEqual => C::GREATER_OR_EQUAL,
            Comparison::Equal => C::EQUAL,
            Comparison::NotEqual => C::NOT_EQUAL,
        });
    if let Some(stencil) = params.stencil_test {
        depth.stencil_test_enable(true).front(face(stencil.front)).back(face(stencil.back))
    } else {
        depth
    }
}

fn face(state: StencilFaceState) -> vk::StencilOpState {
    use vk::CompareOp as C;
    vk::StencilOpState {
        compare_op: match state.test_func {
            CompareFunc::Always => C::ALWAYS,
            CompareFunc::Never => C::NEVER,
            CompareFunc::Less => C::LESS,
            CompareFunc::LessOrEqual => C::LESS_OR_EQUAL,
            CompareFunc::Greater => C::GREATER,
            CompareFunc::GreaterOrEqual => C::GREATER_OR_EQUAL,
            CompareFunc::Equal => C::EQUAL,
            CompareFunc::NotEqual => C::NOT_EQUAL,
        },
        fail_op: stencil_op(state.fail_op),
        depth_fail_op: stencil_op(state.depth_fail_op),
        pass_op: stencil_op(state.pass_op),
        compare_mask: state.test_mask,
        write_mask: state.write_mask,
        reference: 0,
    }
}

fn stencil_op(op: StencilOp) -> vk::StencilOp {
    use vk::StencilOp as O;
    match op {
        StencilOp::Keep => O::KEEP,
        StencilOp::Zero => O::ZERO,
        StencilOp::Replace => O::REPLACE,
        StencilOp::IncrementClamp => O::INCREMENT_AND_CLAMP,
        StencilOp::DecrementClamp => O::DECREMENT_AND_CLAMP,
        StencilOp::Invert => O::INVERT,
        StencilOp::IncrementWrap => O::INCREMENT_AND_WRAP,
        StencilOp::DecrementWrap => O::DECREMENT_AND_WRAP,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_layout_preserves_unused_fields_but_trims_empty_slots() {
        let buffers = [
            BufferLayout::default(),
            BufferLayout {
                step_func: VertexStep::PerInstance,
                ..Default::default()
            },
            BufferLayout::default(),
        ];
        let attrs = [
            VertexAttribute::new("position", VertexFormat::Float3),
            VertexAttribute::new("texcoord", VertexFormat::Float2),
            VertexAttribute::new("color0", VertexFormat::Byte4),
            VertexAttribute::with_buffer("instance", VertexFormat::Float4, 1),
        ];
        let locations = std::collections::HashMap::from([("position".into(), 0), ("color0".into(), 1), ("instance".into(), 2)]);
        let inputs = vertex_inputs(&buffers, &attrs, &locations);
        assert_eq!(inputs.bindings.len(), 2);
        assert_eq!(inputs.attrs.len(), 3);
        assert_eq!(inputs.bindings[0].stride, 24);
        assert_eq!(inputs.attrs[1].offset, 20);
        assert_eq!(inputs.attrs[1].format, vk::Format::R8G8B8A8_UNORM);
        assert_eq!(inputs.bindings[1].input_rate, vk::VertexInputRate::INSTANCE);
        assert_eq!(inputs.attrs[2].binding, 1);
        assert_eq!(inputs.attrs[2].location, 2);
        assert_eq!(inputs.attrs[2].offset, 0);
        assert_eq!(inputs.bindings[1].stride, 16);
    }
}
