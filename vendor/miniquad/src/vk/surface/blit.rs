//! Present the bottom-up screen image without requiring TRANSFER_DST support
//! on the swapchain. Rotate only the three output vertices for mobile WSI.
use super::{vk, Config, Image, Rc, Transform, VkResult, FRAMES_IN_FLIGHT};
use crate::graphics::shader::compile_spirv;

fn vertex(transform: Transform) -> String {
    // Vulkan's positive viewport maps +Y down. Mirror precedes clockwise rotation.
    let clip = match transform {
        Transform::ROTATE_90 => "vec2(-p.y, p.x)",
        Transform::ROTATE_180 => "-p",
        Transform::ROTATE_270 => "vec2(p.y, -p.x)",
        Transform::HORIZONTAL_MIRROR => "vec2(-p.x, p.y)",
        Transform::HORIZONTAL_MIRROR_ROTATE_90 => "-p.yx",
        Transform::HORIZONTAL_MIRROR_ROTATE_180 => "vec2(p.x, -p.y)",
        Transform::HORIZONTAL_MIRROR_ROTATE_270 => "p.yx",
        _ => "p",
    };
    r#"#version 450
    layout(location=0) out vec2 uv;
    void main() {
        vec2 q = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
        uv = vec2(q.x, 1.0 - q.y);
        vec2 p = 2.0 * q - 1.0;
        gl_Position = vec4(CLIP_POSITION, 0.0, 1.0);
    }"#
    .replace("CLIP_POSITION", clip)
}

fn fragment(format: vk::Format) -> String {
    use vk::Format as F;
    let decode = match format {
        F::R8G8B8A8_SRGB | F::B8G8R8A8_SRGB | F::A8B8G8R8_SRGB_PACK32 => {
            "rgb = mix(pow((rgb + 0.055) / 1.055, vec3(2.4)), rgb / 12.92, lessThanEqual(rgb, vec3(0.04045)));"
        }
        _ => "",
    };
    r#"#version 450
    layout(set=0, binding=0) uniform texture2D screen;
    layout(set=0, binding=1) uniform sampler pointSampler;
    layout(location=0) in vec2 uv;
    layout(location=0) out vec4 color;
    void main() {
        vec3 rgb = textureLod(sampler2D(screen, pointSampler), uv, 0.0).rgb;
        DECODE_SRGB
        color = vec4(rgb, 1.0);
    }"#
    .replace("DECODE_SRGB", decode)
}

#[derive(Default)]
pub(super) struct Blit {
    pub pass: vk::RenderPass,
    sampler: vk::Sampler,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    sources: [Option<Rc<Image>>; FRAMES_IN_FLIGHT],
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Blit {
    pub(super) unsafe fn create(&mut self, device: &ash::Device, cache: vk::PipelineCache, config: &Config) -> VkResult<()> {
        let attachments = [vk::AttachmentDescription::default()
            .format(config.format.format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::PRESENT_SRC_KHR)];
        let color = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color)];
        // The acquire semaphore must also cover the implicit layout transition.
        let dependencies = [vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)];
        let pass_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        self.pass = device.create_render_pass(&pass_info, None)?;

        // Normalized nearest sampling gives an exact texel at native size.
        // The shader needs no image dimension queries or integer UV clamps.
        let sampler = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        self.sampler = device.create_sampler(&sampler, None)?;
        let immutable = [self.sampler];
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .immutable_samplers(&immutable)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        self.set_layout = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)?;
        let sizes = [vk::DescriptorType::SAMPLED_IMAGE, vk::DescriptorType::SAMPLER]
            .map(|ty| vk::DescriptorPoolSize::default().ty(ty).descriptor_count(FRAMES_IN_FLIGHT as u32));
        let pool = vk::DescriptorPoolCreateInfo::default()
            .max_sets(FRAMES_IN_FLIGHT as u32)
            .pool_sizes(&sizes);
        self.pool = device.create_descriptor_pool(&pool, None)?;
        let sets = [self.set_layout; FRAMES_IN_FLIGHT];
        self.sets = device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&sets))?;
        self.layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets[..1]), None)?;

        let vs = compile_spirv(naga::ShaderStage::Vertex, &vertex(config.transform)).expect("Vulkan presentation vertex");
        let fs = compile_spirv(naga::ShaderStage::Fragment, &fragment(config.format.format)).expect("Vulkan presentation fragment");
        let vertex = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs), None)?;
        let result = device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fs), None)
            .and_then(|fragment| {
                let result = self.pipeline(device, cache, vertex, fragment, config.extent);
                device.destroy_shader_module(fragment, None);
                result
            });
        device.destroy_shader_module(vertex, None);
        self.pipeline = result?;
        Ok(())
    }

    unsafe fn pipeline(
        &self,
        device: &ash::Device,
        cache: vk::PipelineCache,
        vertex: vk::ShaderModule,
        fragment: vk::ShaderModule,
        extent: vk::Extent2D,
    ) -> VkResult<vk::Pipeline> {
        let main = std::ffi::CStr::from_bytes_with_nul(b"main\0").unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vertex)
                .name(main),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fragment)
                .name(main),
        ];
        let vertices = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewports = [vk::Viewport::default()
            .width(extent.width as f32)
            .height(extent.height as f32)
            .max_depth(1.0)];
        let scissors = [vk::Rect2D::default().extent(extent)];
        let viewport = vk::PipelineViewportStateCreateInfo::default().viewports(&viewports).scissors(&scissors);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let outputs = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&outputs);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertices)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .layout(self.layout)
            .render_pass(self.pass);
        device
            .create_graphics_pipelines(cache, &[info], None)
            .map(|pipes| pipes[0])
            .map_err(|(_, err)| err)
    }

    pub(super) fn draw(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        source: &Rc<Image>,
        slot: usize,
        framebuffer: vk::Framebuffer,
        extent: vk::Extent2D,
    ) {
        // The slot's fence has completed. Retain the source through this
        // submission and avoid writing descriptors again for stable frames.
        let set = self.sets[slot];
        if self.sources[slot].as_ref().is_none_or(|last| !Rc::ptr_eq(last, source)) {
            let images = [vk::DescriptorImageInfo::default()
                .image_view(source.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&images);
            unsafe { device.update_descriptor_sets(&[write], &[]) };
            self.sources[slot] = Some(source.clone());
        }
        let info = vk::RenderPassBeginInfo::default()
            .render_pass(self.pass)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D::default().extent(extent));
        unsafe {
            device.cmd_begin_render_pass(cmd, &info, vk::SubpassContents::INLINE);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[set], &[]);
            device.cmd_draw(cmd, 3, 1, 0, 0);
            device.cmd_end_render_pass(cmd);
        }
    }

    pub(super) unsafe fn destroy(&mut self, device: &ash::Device) {
        device.destroy_pipeline(self.pipeline, None);
        device.destroy_pipeline_layout(self.layout, None);
        device.destroy_descriptor_pool(self.pool, None);
        device.destroy_descriptor_set_layout(self.set_layout, None);
        device.destroy_sampler(self.sampler, None);
        device.destroy_render_pass(self.pass, None);
    }
}

#[test]
fn compile_presentation_shaders_for_rotation_and_srgb() {
    for transform in [
        Transform::IDENTITY,
        Transform::ROTATE_90,
        Transform::ROTATE_180,
        Transform::ROTATE_270,
        Transform::HORIZONTAL_MIRROR,
        Transform::HORIZONTAL_MIRROR_ROTATE_90,
        Transform::HORIZONTAL_MIRROR_ROTATE_180,
        Transform::HORIZONTAL_MIRROR_ROTATE_270,
    ] {
        compile_spirv(naga::ShaderStage::Vertex, &vertex(transform)).unwrap();
    }
    for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_SRGB] {
        compile_spirv(naga::ShaderStage::Fragment, &fragment(format)).unwrap();
    }
}
