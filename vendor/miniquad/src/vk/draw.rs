use super::*;
#[path = "bindings.rs"]
mod bindings;
use std::{mem, ops::Range, slice};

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

// A pass can span multiple logical batches. Never reuse this state across
// a native render pass boundary, including a mid-frame submission.
#[derive(Default)]
struct PassState {
    pipeline: Option<wgpu::RenderPipeline>,
    stencil: u32,
    viewport: Option<(i32, i32, i32, i32)>,
    scissor: Option<(i32, i32, i32, i32)>,
    uniforms: Option<Range<usize>>,
    index: Option<wgpu::IndexFormat>,
    whole_vertex: bool,
}

// A single upload per submission. Each draw references a separate region:
// macroquad reuses and overwrites its logical buffers several times per frame.
pub(super) struct Stream {
    buffer: wgpu::Buffer,
    bytes: Vec<u8>,
    align: usize,
    state: PassState,
    uniform_groups: HashMap<usize, wgpu::BindGroup>,
    images: bindings::ImageCache,
}
impl Stream {
    fn buffer(device: &wgpu::Device, size: usize) -> wgpu::Buffer {
        use wgpu::BufferUsages as Usage;
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Phira dynamic geometry and uniforms"),
            size: size as u64,
            usage: Usage::COPY_DST | Usage::INDEX | Usage::VERTEX | Usage::UNIFORM,
            mapped_at_creation: false,
        })
    }
    pub fn new(device: &wgpu::Device, size: usize) -> Self {
        Self {
            buffer: Self::buffer(device, size),
            state: PassState::default(),
            uniform_groups: HashMap::new(),
            images: bindings::ImageCache::default(),
            bytes: Vec::new(),
            align: device.limits().min_uniform_buffer_offset_alignment as usize,
        }
    }
    pub fn begin_pass(&mut self) {
        self.state = PassState::default();
        self.images.begin_pass();
    }
    pub fn invalidate_texture(&mut self, id: u32) {
        self.images.invalidate(id);
    }
    fn grow(&mut self, device: &wgpu::Device, required: usize) {
        // Double on cumulative overflow, even when each batch would fit alone.
        // Above 16 MiB keep submitting chunks unless a single draw needs more.
        let current = self.buffer.size() as usize;
        let size = (current * 2)
            .min(16 * 1024 * 1024)
            .max(required.next_power_of_two())
            .min(device.limits().max_buffer_size as usize);
        if current < size {
            self.buffer = Self::buffer(device, size);
            self.uniform_groups.clear();
        }
    }
    fn bind_uniforms(
        &mut self,
        pass: &mut wgpu::RenderPass<'_>,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        program: &Program,
        uniforms: &[u8],
    ) {
        let size = program.uniform_size();
        let tail = self.bytes.len();
        let offset = tail.next_multiple_of(self.align);
        self.bytes.resize(offset + size, 0);
        program.pack_into(uniforms, &mut self.bytes[offset..]);
        if let Some(previous) = &self.state.uniforms {
            if self.bytes[previous.clone()] == self.bytes[offset..] {
                self.bytes.truncate(tail);
                return;
            }
        }
        self.state.uniforms = Some(offset..offset + size);

        // All explicit group 0 layouts have one dynamic uniform binding. Only
        // the size of the shader's std140 block changes across materials.
        let buffer = &self.buffer;
        let group = self.uniform_groups.entry(size).or_insert_with(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Phira uniforms"),
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(size as u64),
                    }),
                }],
            })
        });
        pass.set_bind_group(0, &*group, &[offset as u32]);
    }
    fn push(&mut self, data: &[u8], align: usize) -> Range<u64> {
        let offset = self.bytes.len().next_multiple_of(align);
        self.bytes.resize(offset, 0);
        self.bytes.extend_from_slice(data);
        offset as u64..self.bytes.len() as u64
    }
    pub fn upload(&mut self, queue: &wgpu::Queue) {
        if !self.bytes.is_empty() {
            self.bytes.resize(self.bytes.len().next_multiple_of(4), 0);
            queue.write_buffer(&self.buffer, 0, &self.bytes);
            self.bytes.clear();
        }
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
        if count <= 0 || instances <= 0 {
            return;
        }
        let pipe = self.pipeline.expect("draw without pipeline").0;
        let bindings = self.bindings.as_ref().expect("draw without bindings");
        let Rect(x, y, w, h) = self.viewport;
        let Rect(sx, sy, sw, sh) = self.scissor;
        with_gpu(|g| {
            let target = &g.targets[&self.target];
            let samples = target.color.sample_count();
            let opaque = target.opaque();
            let left = sx.max(0);
            let top = sy.max(0);
            let right = sx.saturating_add(sw).min(target.color.width() as i32);
            let bottom = sy.saturating_add(sh).min(target.color.height() as i32);
            if w <= 0 || h <= 0 || right <= left || bottom <= top {
                return;
            }
            let shader = g.pipelines[pipe].shader.0;
            let stride = g.pipelines[pipe].vertex_stride().filter(|_| bindings.vertex_buffers.len() == 1);
            let required = bindings
                .vertex_buffers
                .iter()
                .chain([&bindings.index_buffer])
                .map(|b| g.buffers[&b.id].len().next_multiple_of(4))
                .sum::<usize>()
                + g.shaders[shader].uniform_size()
                + g.stream.align
                + stride.unwrap_or(0);
            if g.stream.bytes.len() + required > g.stream.buffer.size() as usize {
                g.flush();
                g.stream.grow(&g.device, required);
            }
            g.begin(self.target, PassAction::Nothing);
            let pipeline = &mut g.pipelines[pipe];
            let reference = pipeline.params.stencil_test.map_or(0, |s| s.front.test_ref as u32);
            let program = &g.shaders[shader];
            let pass = &mut g.pass.as_mut().unwrap().1;
            let stream = &mut g.stream;
            let state = &mut stream.state;
            let native = pipeline.get(&g.device, program, samples, opaque);
            if state.pipeline.as_ref() != Some(native) {
                pass.set_pipeline(native);
                state.pipeline = Some(native.clone());
            }
            if state.stencil != reference {
                pass.set_stencil_reference(reference);
                state.stencil = reference;
            }
            let viewport = (x, y, w, h);
            if state.viewport != Some(viewport) {
                pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0., 1.);
                state.viewport = Some(viewport);
            }
            let scissor = (left, top, right, bottom);
            if state.scissor != Some(scissor) {
                pass.set_scissor_rect(left as u32, top as u32, (right - left) as u32, (bottom - top) as u32);
                state.scissor = Some(scissor);
            }
            stream.bind_uniforms(pass, &g.device, &pipeline.uniforms, program, &self.uniforms);
            stream
                .images
                .bind(pass, &g.device, &pipeline.images, &g.textures, g.texture_epoch, &bindings.images, &program.images);

            // Macroquad uses one vertex stream for most draws. Bind the whole
            // buffer once, advancing the draw offsets instead of rebinding slices.
            let base_vertex = if let Some(stride) = stride {
                let range = stream.push(&g.buffers[&bindings.vertex_buffers[0].id], stride);
                if !stream.state.whole_vertex {
                    pass.set_vertex_buffer(0, stream.buffer.slice(..));
                    stream.state.whole_vertex = true;
                }
                (range.start / stride as u64) as i32
            } else {
                for (slot, vertex) in bindings.vertex_buffers.iter().enumerate() {
                    let range = stream.push(&g.buffers[&vertex.id], 4);
                    pass.set_vertex_buffer(slot as u32, stream.buffer.slice(range));
                }
                stream.state.whole_vertex = false;
                0
            };
            let ib = bindings.index_buffer;
            let range = stream.push(&g.buffers[&ib.id], 4);
            let (format, index_size) = if ib.index == Some(IndexType::Int) {
                (wgpu::IndexFormat::Uint32, 4)
            } else {
                (wgpu::IndexFormat::Uint16, 2)
            };
            if stream.state.index != Some(format) {
                pass.set_index_buffer(stream.buffer.slice(..), format);
                stream.state.index = Some(format);
            }
            let first = (range.start / index_size) as u32 + base as u32;
            pass.draw_indexed(first..first + count as u32, base_vertex, 0..instances as u32);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn reused_bind_groups_track_uploads_samplers_and_replaced_views() {
        let mut ctx = GraphicsContext::init(Gpu::new(GraphicsContext::instance(), None, false));
        // Exercise a cumulative overflow, not just a single oversized batch.
        with_gpu(|g| g.stream = Stream::new(&g.device, 512));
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
        let shader = Shader::new(
            &mut ctx,
            "attribute vec2 pos; void main() { gl_Position = vec4(pos,0.,1.); }",
            "uniform sampler2D img; uniform float alpha; void main() { gl_FragColor = vec4(texture2D(img,vec2(0.375,0.5)).rgb,alpha); }",
            ShaderMeta {
                images: vec!["img".into()],
                uniforms: UniformBlockLayout {
                    uniforms: vec![UniformDesc::new("alpha", UniformType::Float1)],
                },
            },
        )
        .unwrap();
        let pipelines =
            [(); 2].map(|_| Pipeline::new(&mut ctx, &[BufferLayout::default()], &[VertexAttribute::new("pos", VertexFormat::Float2)], shader));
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
        with_gpu(|g| assert!(g.stream.buffer.size() > 512));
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
