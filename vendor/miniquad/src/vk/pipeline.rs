use super::*;

/// A miniquad pipeline can target both single-sample textures and the MSAA
/// chart pass. Vulkan requires a distinct pipeline for each sample count.
pub(super) struct PipelineState {
    pub shader: Shader,
    pub params: PipelineParams,
    pub uniforms: wgpu::BindGroupLayout,
    pub images: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    buffers: Vec<VertexBuffer>,
    compiled: Vec<(u32, PipelineParams, wgpu::RenderPipeline)>,
}

impl PipelineState {
    pub fn new(
        device: &wgpu::Device,
        shader: Shader,
        program: &shader::Program,
        buffers: &[BufferLayout],
        attrs: &[VertexAttribute],
        params: PipelineParams,
    ) -> Self {
        let uniforms = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material uniforms"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let mut entries = Vec::with_capacity(2 * program.images.len());
        for _ in &program.images {
            for ty in [
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ] {
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: entries.len() as u32,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty,
                    count: None,
                });
            }
        }
        let images = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material images"),
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("material layout"),
            bind_group_layouts: &[&uniforms, &images],
            push_constant_ranges: &[],
        });
        Self {
            shader,
            params,
            uniforms,
            images,
            layout,
            buffers: vertex_buffers(buffers, attrs, &program.attributes),
            compiled: Vec::new(),
        }
    }

    /// A single interleaved vertex stream can use draw_indexed's base_vertex.
    /// Separate vertex and instance streams still need individual offsets.
    pub fn vertex_stride(&self) -> Option<usize> {
        match self.buffers.as_slice() {
            [b] if b.step == wgpu::VertexStepMode::Vertex && b.stride != 0 => Some(b.stride as usize),
            _ => None,
        }
    }

    pub fn get(&mut self, device: &wgpu::Device, program: &shader::Program, samples: u32, opaque: bool) -> &wgpu::RenderPipeline {
        let mut p = self.params;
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
        if let Some(index) = self.compiled.iter().position(|(n, params, _)| *n == samples && *params == p) {
            return &self.compiled[index].2;
        }
        let buffers: Vec<_> = self.buffers.iter().map(VertexBuffer::layout).collect();
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("material"),
            layout: Some(&self.layout),
            vertex: wgpu::VertexState {
                module: &program.vertex,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            primitive: wgpu::PrimitiveState {
                topology: match p.primitive_type {
                    PrimitiveType::Triangles => wgpu::PrimitiveTopology::TriangleList,
                    PrimitiveType::Lines => wgpu::PrimitiveTopology::LineList,
                },
                // The vertex shader negates clip-space Y for bottom-up render targets.
                front_face: match p.front_face_order {
                    FrontFaceOrder::Clockwise => wgpu::FrontFace::Ccw,
                    FrontFaceOrder::CounterClockwise => wgpu::FrontFace::Cw,
                },
                cull_mode: match p.cull_face {
                    CullFace::Nothing => None,
                    CullFace::Front => Some(wgpu::Face::Front),
                    CullFace::Back => Some(wgpu::Face::Back),
                },
                ..Default::default()
            },
            depth_stencil: Some(depth_stencil(p)),
            multisample: wgpu::MultisampleState {
                count: samples,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &program.fragment,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                targets: &[Some(color_target(p))],
            }),
            multiview: None,
            cache: None,
        });
        self.compiled.push((samples, p, pipeline));
        &self.compiled.last().unwrap().2
    }
}

struct VertexBuffer {
    stride: u64,
    step: wgpu::VertexStepMode,
    attrs: Vec<wgpu::VertexAttribute>,
}

impl VertexBuffer {
    fn layout(&self) -> wgpu::VertexBufferLayout<'_> {
        wgpu::VertexBufferLayout {
            array_stride: self.stride,
            step_mode: self.step,
            attributes: &self.attrs,
        }
    }
}

fn vertex_buffers(buffers: &[BufferLayout], attrs: &[VertexAttribute], locations: &std::collections::HashMap<String, u32>) -> Vec<VertexBuffer> {
    let mut result = Vec::new();
    for (index, layout) in buffers.iter().enumerate() {
        let mut offset = 0;
        let mut inputs = Vec::new();
        for attr in attrs.iter().filter(|a| a.buffer_index == index) {
            if let Some(&location) = locations.get(attr.name) {
                let columns = if attr.format == VertexFormat::Mat4 { 4 } else { 1 };
                for column in 0..columns {
                    inputs.push(wgpu::VertexAttribute {
                        format: vertex_format(attr.format),
                        offset: offset + u64::from(column) * 16,
                        shader_location: location + column,
                    });
                }
            }
            // Even attributes that an effect doesn't read contribute to the stride.
            offset += attr.format.byte_len() as u64;
        }
        result.push(VertexBuffer {
            stride: if layout.stride > 0 { layout.stride as u64 } else { offset },
            step: match layout.step_func {
                VertexStep::PerVertex => wgpu::VertexStepMode::Vertex,
                VertexStep::PerInstance => wgpu::VertexStepMode::Instance,
            },
            attrs: inputs,
        });
    }
    // The particle post-process pass describes a second, unbound, empty slot.
    while result.last().is_some_and(|b| b.attrs.is_empty()) {
        result.pop();
    }
    result
}

fn vertex_format(format: VertexFormat) -> wgpu::VertexFormat {
    use wgpu::VertexFormat as F;
    match format {
        VertexFormat::Float1 => F::Float32,
        VertexFormat::Float2 => F::Float32x2,
        VertexFormat::Float3 => F::Float32x3,
        VertexFormat::Float4 | VertexFormat::Mat4 => F::Float32x4,
        VertexFormat::Byte1 => F::Unorm8,
        VertexFormat::Byte2 => F::Unorm8x2,
        VertexFormat::Byte3 | VertexFormat::Byte4 => F::Unorm8x4,
        VertexFormat::Short1 => F::Unorm16,
        VertexFormat::Short2 => F::Unorm16x2,
        VertexFormat::Short3 | VertexFormat::Short4 => F::Unorm16x4,
        VertexFormat::Int1 => F::Uint32,
        VertexFormat::Int2 => F::Uint32x2,
        VertexFormat::Int3 => F::Uint32x3,
        VertexFormat::Int4 => F::Uint32x4,
    }
}

fn color_target(params: PipelineParams) -> wgpu::ColorTargetState {
    let (r, g, b, a) = params.color_write;
    let mut write_mask = wgpu::ColorWrites::empty();
    write_mask.set(wgpu::ColorWrites::RED, r);
    write_mask.set(wgpu::ColorWrites::GREEN, g);
    write_mask.set(wgpu::ColorWrites::BLUE, b);
    write_mask.set(wgpu::ColorWrites::ALPHA, a);
    wgpu::ColorTargetState {
        format: wgpu::TextureFormat::Rgba8Unorm,
        blend: params.color_blend.map(|color| wgpu::BlendState {
            color: blend_component(color),
            alpha: blend_component(params.alpha_blend.unwrap_or(color)),
        }),
        write_mask,
    }
}

fn blend_component(state: BlendState) -> wgpu::BlendComponent {
    wgpu::BlendComponent {
        src_factor: blend_factor(state.sfactor),
        dst_factor: blend_factor(state.dfactor),
        operation: match state.equation {
            Equation::Add => wgpu::BlendOperation::Add,
            Equation::Subtract => wgpu::BlendOperation::Subtract,
            Equation::ReverseSubtract => wgpu::BlendOperation::ReverseSubtract,
        },
    }
}

fn blend_factor(factor: BlendFactor) -> wgpu::BlendFactor {
    use wgpu::BlendFactor as F;
    match factor {
        BlendFactor::Zero => F::Zero,
        BlendFactor::One => F::One,
        BlendFactor::SourceAlphaSaturate => F::SrcAlphaSaturated,
        BlendFactor::Value(BlendValue::SourceColor) => F::Src,
        BlendFactor::Value(BlendValue::SourceAlpha) => F::SrcAlpha,
        BlendFactor::Value(BlendValue::DestinationColor) => F::Dst,
        BlendFactor::Value(BlendValue::DestinationAlpha) => F::DstAlpha,
        BlendFactor::OneMinusValue(BlendValue::SourceColor) => F::OneMinusSrc,
        BlendFactor::OneMinusValue(BlendValue::SourceAlpha) => F::OneMinusSrcAlpha,
        BlendFactor::OneMinusValue(BlendValue::DestinationColor) => F::OneMinusDst,
        BlendFactor::OneMinusValue(BlendValue::DestinationAlpha) => F::OneMinusDstAlpha,
    }
}

fn depth_stencil(params: PipelineParams) -> wgpu::DepthStencilState {
    use wgpu::CompareFunction as C;
    let (slope_scale, units) = params.depth_write_offset.unwrap_or_default();
    wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth24PlusStencil8,
        depth_write_enabled: params.depth_write,
        depth_compare: match params.depth_test {
            Comparison::Always => C::Always,
            Comparison::Never => C::Never,
            Comparison::Less => C::Less,
            Comparison::LessOrEqual => C::LessEqual,
            Comparison::Greater => C::Greater,
            Comparison::GreaterOrEqual => C::GreaterEqual,
            Comparison::Equal => C::Equal,
            Comparison::NotEqual => C::NotEqual,
        },
        stencil: params
            .stencil_test
            .map(|s| wgpu::StencilState {
                front: face(s.front),
                back: face(s.back),
                // WebGPU has one pair of masks. Phira's clip pipelines use matching faces.
                read_mask: s.front.test_mask,
                write_mask: s.front.write_mask,
            })
            .unwrap_or_default(),
        bias: wgpu::DepthBiasState {
            constant: units as i32,
            slope_scale,
            clamp: 0.0,
        },
    }
}

fn face(state: StencilFaceState) -> wgpu::StencilFaceState {
    use wgpu::CompareFunction as C;
    wgpu::StencilFaceState {
        compare: match state.test_func {
            CompareFunc::Always => C::Always,
            CompareFunc::Never => C::Never,
            CompareFunc::Less => C::Less,
            CompareFunc::LessOrEqual => C::LessEqual,
            CompareFunc::Greater => C::Greater,
            CompareFunc::GreaterOrEqual => C::GreaterEqual,
            CompareFunc::Equal => C::Equal,
            CompareFunc::NotEqual => C::NotEqual,
        },
        fail_op: stencil_op(state.fail_op),
        depth_fail_op: stencil_op(state.depth_fail_op),
        pass_op: stencil_op(state.pass_op),
    }
}

fn stencil_op(op: StencilOp) -> wgpu::StencilOperation {
    use wgpu::StencilOperation as O;
    match op {
        StencilOp::Keep => O::Keep,
        StencilOp::Zero => O::Zero,
        StencilOp::Replace => O::Replace,
        StencilOp::IncrementClamp => O::IncrementClamp,
        StencilOp::DecrementClamp => O::DecrementClamp,
        StencilOp::Invert => O::Invert,
        StencilOp::IncrementWrap => O::IncrementWrap,
        StencilOp::DecrementWrap => O::DecrementWrap,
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
        let inputs = vertex_buffers(&buffers, &attrs, &locations);
        assert_eq!(inputs.len(), 2);
        assert_eq!(inputs[0].stride, 24);
        assert_eq!(inputs[0].attrs[1].offset, 20);
        assert_eq!(inputs[0].attrs[1].format, wgpu::VertexFormat::Unorm8x4);
        assert_eq!(inputs[1].step, wgpu::VertexStepMode::Instance);
        assert_eq!(inputs[1].attrs[0].offset, 0);
        assert_eq!(inputs[1].stride, 16);
    }
}
