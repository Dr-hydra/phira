use super::*;
use std::{mem, slice};

#[derive(Clone, Copy, Debug)]
pub struct Buffer {
    id: u32,
    size: usize,
    index: Option<IndexType>,
}
impl Buffer {
    fn new(size: usize, index: Option<IndexType>) -> Self {
        with_gpu(|g| {
            let id = g.alloc_id();
            g.buffers.insert(id, Vec::new());
            Self { id, size, index }
        })
    }
    pub fn immutable<T>(ctx: &mut Context, kind: BufferType, data: &[T]) -> Self {
        let index = (kind == BufferType::IndexBuffer).then(IndexType::for_type::<T>);
        let buf = Self::new(mem::size_of_val(data), index);
        buf.update(ctx, data);
        buf
    }
    pub fn stream(_ctx: &mut Context, kind: BufferType, size: usize) -> Self {
        Self::new(size, (kind == BufferType::IndexBuffer).then_some(IndexType::Short))
    }
    pub fn index_stream(_ctx: &mut Context, index: IndexType, size: usize) -> Self {
        Self::new(size, Some(index))
    }
    pub fn update<T>(&self, _ctx: &mut Context, data: &[T]) {
        let len = mem::size_of_val(data);
        assert!(len <= self.size);
        if let Some(ty) = self.index {
            assert_eq!(ty, IndexType::for_type::<T>());
        }
        // Miniquad's vertex/index API accepts tightly packed GPU data.
        let bytes = unsafe { slice::from_raw_parts(data.as_ptr().cast::<u8>(), len) };
        with_gpu(|g| {
            let buf = g.buffers.get_mut(&self.id).unwrap();
            buf.clear();
            if self.index == Some(IndexType::Byte) {
                buf.extend(bytes.iter().flat_map(|n| u16::from(*n).to_ne_bytes()));
            } else {
                buf.extend_from_slice(bytes);
            }
        });
    }
    pub fn size(&self) -> usize {
        self.size
    }
    pub fn delete(&self) {
        with_gpu(|g| {
            g.buffers.remove(&self.id);
        });
    }
}

#[derive(Default)]
pub(super) struct DrawState {
    pipeline: vk::Pipeline,
    stencil: Option<(u32, u32)>,
    viewport: Option<(i32, i32, i32, i32)>,
    scissor: Option<(i32, i32, i32, i32)>,
    index: Option<(vk::Buffer, vk::IndexType)>,
    whole_vertex: vk::Buffer,
    images: vk::DescriptorSet,
    image_keys: Vec<bindings::ImageKey>,
    uniforms: Vec<u8>,
    packed: Vec<u8>,
}

impl DrawState {
    #[cfg(test)]
    pub(super) fn bound_pipeline(&self) -> vk::Pipeline {
        self.pipeline
    }

    pub fn begin(&mut self) {
        self.pipeline = vk::Pipeline::null();
        self.stencil = None;
        self.viewport = None;
        self.scissor = None;
        self.index = None;
        self.whole_vertex = vk::Buffer::null();
        self.images = vk::DescriptorSet::null();
        self.uniforms.clear();
    }
}

impl GraphicsContext {
    pub fn apply_viewport(&mut self, x: i32, y: i32, w: i32, h: i32) {
        self.viewport = Rect(x, y, w, h);
    }
    pub fn apply_scissor_rect(&mut self, x: i32, y: i32, w: i32, h: i32) {
        self.scissor = Rect(x, y, w, h);
    }
    pub fn apply_bindings(&mut self, bindings: &Bindings) {
        if let Some(active) = &mut self.bindings {
            active.images.clone_from(&bindings.images);
            active.vertex_buffers.clone_from(&bindings.vertex_buffers);
            active.index_buffer = bindings.index_buffer;
        } else {
            self.bindings = Some(bindings.clone());
        }
    }
    pub fn apply_pipeline(&mut self, pipeline: &Pipeline) {
        self.pipeline = Some(*pipeline);
        self.uniforms.clear();
    }
    pub fn apply_uniforms<T>(&mut self, data: &T) {
        self.apply_uniforms_from_bytes((data as *const T).cast(), mem::size_of::<T>());
    }
    #[doc(hidden)]
    pub fn apply_uniforms_from_bytes(&mut self, ptr: *const u8, size: usize) {
        self.uniforms.clear();
        if size != 0 {
            // macroquad supplies a tightly packed block valid for this call.
            self.uniforms.extend_from_slice(unsafe { slice::from_raw_parts(ptr, size) });
        }
    }
    pub fn draw(&self, base: i32, count: i32, instances: i32) {
        self.draw_inner(base, count, instances, None);
    }

    /// Provide transient vertex data for just this draw. No copy is retained
    /// in the logical buffer, which avoids staging large note batches twice.
    pub fn draw_with_vertex_stream(&self, base: i32, count: i32, instances: i32, slot: usize, data: &[u8]) {
        let binding = &self.bindings.as_ref().expect("draw without bindings").vertex_buffers[slot];
        assert!(data.len() <= binding.size);
        self.draw_inner(base, count, instances, Some((slot, data)));
    }

    fn draw_inner(&self, base: i32, count: i32, instances: i32, stream: Option<(usize, &[u8])>) {
        if count <= 0 || instances <= 0 {
            return;
        }
        let pipe = self.pipeline.expect("draw without pipeline").0;
        let bindings = self.bindings.as_ref().expect("draw without bindings");
        let Rect(x, y, w, h) = self.viewport;
        let Rect(sx, sy, sw, sh) = self.scissor;
        with_gpu(|g| {
            if self.target == 0 {
                g.materialize_screen();
            }
            let target = g.targets.get_mut(&self.target).unwrap();
            let fullscreen = mem::take(&mut target.full_coverage);

            let (left, top) = (sx.max(0), sy.max(0));
            let right = sx.saturating_add(sw).min(target.color.width as i32);
            let bottom = sy.saturating_add(sh).min(target.color.height as i32);
            if w <= 0 || h <= 0 || right <= left || bottom <= top {
                return;
            }
            let samples = target.color.samples;
            let opaque = target.opaque();
            let (pipe, params) = g.handles[pipe];
            let shader = g.pipelines[pipe].shader.0;
            let depth = params.depth_write || params.depth_test != Comparison::Always || params.stencil_test.is_some();
            // On tiled GPUs a clear can start an opaque pass without
            // fetching every old pixel. Preserve alpha=1 on RGB8 storage.
            let replace = fullscreen
                && opaque
                && !depth
                && !g.shaders[shader].may_discard
                && params.color_blend.is_none()
                && params.color_write == (true, true, true, true)
                && (x, y, w, h) == (0, 0, target.color.width as i32, target.color.height as i32)
                && (left, top, right, bottom) == (0, 0, w, h);
            // A read of a previous render target (or a freshly updated atlas)
            // needs a barrier outside the native render pass. Ordinary draws
            // leave the pass open and skip redundant layout transitions.
            for i in 0..g.shaders[shader].images.len() {
                let slot = g.shaders[shader].images[i];
                let id = bindings.images.get(slot).map_or(0, |t| t.texture);
                let texture = g.textures.get(&id).unwrap_or_else(|| &g.textures[&0]);
                if texture.image.layout.get() != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                    let image = texture.image.clone();
                    g.transition(&image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                }
            }
            g.begin(self.target, replace.then_some((0., 0., 0., 1.)), depth);
            let pass = g.pass.as_ref().unwrap();
            let pipeline = &mut g.pipelines[pipe];
            let program = &g.shaders[shader];
            let device = &g.device;
            let props = &g.memory_properties;
            let frame = &mut g.frames[g.slot];
            let state = &mut frame.state;
            let cmd = frame.cmd;
            let native = pipeline.get(program, params, samples, opaque, pass.native, g.cache, pass.depth, g.compiler.as_ref(), &self.uniforms);
            let switched = state.pipeline != native;
            unsafe {
                if switched {
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, native);
                    state.pipeline = native;
                }
                if let Some(stencil) = params.stencil_test {
                    let refs = (stencil.front.test_ref as u32, stencil.back.test_ref as u32);
                    if state.stencil != Some(refs) {
                        if refs.0 == refs.1 {
                            device.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, refs.0);
                        } else {
                            device.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT, refs.0);
                            device.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::BACK, refs.1);
                        }
                        state.stencil = Some(refs);
                    }
                }
                if state.viewport != Some((x, y, w, h)) {
                    let viewport = vk::Viewport {
                        x: x as f32,
                        y: y as f32,
                        width: w as f32,
                        height: h as f32,
                        min_depth: 0.,
                        max_depth: 1.,
                    };
                    device.cmd_set_viewport(cmd, 0, &[viewport]);
                    state.viewport = Some((x, y, w, h));
                }
                if state.scissor != Some((left, top, right, bottom)) {
                    let scissor = vk::Rect2D {
                        offset: vk::Offset2D { x: left, y: top },
                        extent: vk::Extent2D {
                            width: (right - left) as u32,
                            height: (bottom - top) as u32,
                        },
                    };
                    device.cmd_set_scissor(cmd, 0, &[scissor]);
                    state.scissor = Some((left, top, right, bottom));
                }
            }
            let layout = pipeline.layout;
            let size = program.uniform_size();
            state.packed.resize(size, 0);
            program.pack_into(&self.uniforms, &mut state.packed);
            if state.packed != state.uniforms {
                let (buffer, offset) = frame
                    .geometry
                    .push(device, props, &state.packed, g.limits.min_uniform_buffer_offset_alignment as usize);
                let set = frame.descriptors.uniform(pipeline.uniforms, buffer, size);
                unsafe {
                    device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[offset as u32]);
                }
                mem::swap(&mut state.uniforms, &mut state.packed);
            }
            if !program.images.is_empty() {
                state.image_keys.clear();
                for (i, &slot) in program.images.iter().enumerate() {
                    let id = bindings.images.get(slot).map_or(0, |t| t.texture);
                    let images = &g.textures;
                    let image = images.get(&id).unwrap_or_else(|| &images[&0]);
                    let sampler = if program.point_sample.is_some_and(|p| p.matches(i, &self.uniforms, &image.image)) {
                        image.point_sampler(device, &mut g.samplers)
                    } else {
                        image.sampler
                    };
                    state.image_keys.push((image.image.view, sampler));
                }
                let set = frame.descriptors.images(pipeline.images, &state.image_keys);
                if state.images != set {
                    unsafe {
                        device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 1, &[set], &[]);
                    }
                    state.images = set;
                }
            }
            if let Some(set) = pipeline.lookup_set.filter(|_| switched) {
                // Binding set 2 with an empty set-1 layout invalidates a
                // previously bound nonempty image set, even if its handle
                // is unchanged when the previous pipeline is used again.
                if program.images.is_empty() {
                    state.images = vk::DescriptorSet::null();
                }
                unsafe {
                    device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 2, &[set], &[]);
                }
            }
            let stride = pipeline
                .vertex_stride()
                .filter(|_| bindings.vertex_buffers.len() == 1 && stream.is_none());
            let base_vertex = if let Some(stride) = stride {
                let (buffer, offset) = frame.geometry.push(device, props, &g.buffers[&bindings.vertex_buffers[0].id], stride);
                if state.whole_vertex != buffer {
                    unsafe {
                        device.cmd_bind_vertex_buffers(cmd, 0, &[buffer], &[0]);
                    }
                    state.whole_vertex = buffer;
                }
                (offset / stride as u64) as i32
            } else {
                for (slot, vertex) in bindings.vertex_buffers.iter().enumerate() {
                    let bytes = match stream {
                        Some((index, data)) if index == slot => data,
                        _ => &g.buffers[&vertex.id],
                    };
                    let (buffer, offset) = frame.geometry.push(device, props, bytes, 4);
                    unsafe {
                        device.cmd_bind_vertex_buffers(cmd, slot as u32, &[buffer], &[offset]);
                    }
                }
                state.whole_vertex = vk::Buffer::null();
                0
            };
            let ib = bindings.index_buffer;
            let indices = &g.buffers[&ib.id];
            let (format, index_size) = if ib.index == Some(IndexType::Int) {
                (vk::IndexType::UINT32, 4)
            } else {
                (vk::IndexType::UINT16, 2)
            };
            assert!(base >= 0 && (base as usize + count as usize) <= indices.len() / index_size, "index draw out of bounds");
            let (buffer, offset) = frame.geometry.push(device, props, indices, 4);
            if state.index != Some((buffer, format)) {
                unsafe {
                    device.cmd_bind_index_buffer(cmd, buffer, 0, format);
                }
                state.index = Some((buffer, format));
            }
            let first = (offset as usize / index_size) as u32 + base as u32;
            unsafe {
                device.cmd_draw_indexed(cmd, count as u32, instances as u32, first, base_vertex, 0);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn reused_descriptor_sets_track_uploads_samplers_and_replaced_views() {
        let mut ctx = GraphicsContext::init(Gpu::new(GraphicsContext::instance(), None, false));
        // Exercise a cumulative overflow, not just a single oversized batch.
        with_gpu(|g| {
            g.frames[g.slot].geometry = memory::UploadArena::new(
                vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER,
                512,
            )
        });
        let mut src = Texture::from_rgba8(&mut ctx, 2, 1, &[255, 0, 0, 255, 0, 0, 255, 255]);
        src.set_min_mag_filter(FilterMode::Nearest);
        let dst = Texture::new_render_texture(
            &mut ctx,
            TextureParams {
                width: 4,
                height: 1,
                ..Default::default()
            },
        );
        let target = RenderPass::new(&mut ctx, dst, None);
        let make_shader = |ctx: &mut Context| {
            Shader::new(
                ctx,
                "attribute vec2 pos; void main() { gl_Position = vec4(pos,0.,1.); }",
                "uniform sampler2D img; uniform float alpha; void main() { gl_FragColor = vec4(texture2D(img,vec2(0.375,0.5)).rgb,alpha); }",
                ShaderMeta {
                    images: vec!["img".into()],
                    uniforms: UniformBlockLayout {
                        uniforms: vec![UniformDesc::new("alpha", UniformType::Float1)],
                    },
                },
            )
            .unwrap()
        };
        let pipelines = [(); 2].map(|_| {
            let shader = make_shader(&mut ctx);
            Pipeline::new(&mut ctx, &[BufferLayout::default()], &[VertexAttribute::new("pos", VertexFormat::Float2)], shader)
        });
        pipelines[0].set_blend(&mut ctx, Some(BlendState::new(Equation::Add, BlendFactor::One, BlendFactor::Zero)));
        with_gpu(|g| {
            assert_eq!((g.shaders.len(), g.pipelines.len(), g.handles.len()), (1, 1, 2));
            assert!(g.handles[pipelines[1].0].1.color_blend.is_none());
        });
        let bindings = Bindings {
            vertex_buffers: vec![Buffer::immutable(&mut ctx, BufferType::VertexBuffer, &[-1f32, -1., 3., -1., -1., 3.])],
            index_buffer: Buffer::immutable(&mut ctx, BufferType::IndexBuffer, &[2u16, 0, 1, 2]),
            images: vec![src],
        };
        ctx.apply_bindings(&bindings);
        ctx.begin_pass(target, PassAction::default());
        ctx.apply_scissor_rect(0, 0, 1, 1);
        for i in 0..20 {
            ctx.apply_pipeline(&pipelines[i % 2]);
            ctx.apply_uniforms(&1f32);
            ctx.draw(1, 3, 1);
        }
        with_gpu(|g| assert!(g.frames[g.slot].geometry.capacity() > 512));
        src.set_min_mag_filter(FilterMode::Linear);
        ctx.apply_scissor_rect(1, 0, 1, 1);
        ctx.draw(1, 3, 1);
        // An upload after a cache hit must not recolor a queued draw.
        with_gpu(|g| g.flush());
        ctx.draw(1, 3, 1);
        src.update(&mut ctx, &[0, 255, 0, 255, 0, 255, 0, 255]);
        ctx.apply_scissor_rect(2, 0, 1, 1);
        ctx.draw(1, 3, 1);
        src.resize(&mut ctx, 1, 1, Some(&[0, 0, 255, 255]));
        ctx.apply_scissor_rect(3, 0, 1, 1);
        ctx.draw(1, 3, 1);
        ctx.end_render_pass();
        let mut pixels = [0; 16];
        dst.read_pixels(&mut pixels);
        assert_eq!(&pixels[..4], &[255, 0, 0, 255]);
        assert!(pixels[4].abs_diff(191) <= 1 && pixels[6].abs_diff(64) <= 1, "{:?}", pixels);
        assert_eq!(&pixels[8..], &[0, 255, 0, 255, 0, 0, 255, 255]);
        target.delete(&mut ctx);
        src.delete();
    }
}
