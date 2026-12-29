use super::*;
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

// A single upload per submission. Each draw references a separate region:
// macroquad reuses and overwrites its logical buffers several times per frame.
pub(super) struct Stream {
    buffer: wgpu::Buffer,
    bytes: Vec<u8>,
    align: usize,
}
impl Stream {
    pub fn new(device: &wgpu::Device, size: usize) -> Self {
        use wgpu::BufferUsages as Usage;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Phira dynamic geometry and uniforms"),
            size: size as u64,
            usage: Usage::COPY_DST | Usage::INDEX | Usage::VERTEX | Usage::UNIFORM,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            bytes: Vec::new(),
            align: device.limits().min_uniform_buffer_offset_alignment as usize,
        }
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
        self.bindings = Some(bindings.clone());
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
            let uniforms = g.shaders[shader].pack(&self.uniforms);
            let required = bindings
                .vertex_buffers
                .iter()
                .chain([&bindings.index_buffer])
                .map(|b| g.buffers[&b.id].len().next_multiple_of(4))
                .sum::<usize>()
                + uniforms.len()
                + g.stream.align;
            if g.stream.bytes.len() + required > g.stream.buffer.size() as usize {
                g.flush();
                if required > g.stream.buffer.size() as usize {
                    g.stream = Stream::new(&g.device, required.next_power_of_two());
                }
            }
            g.begin(self.target, PassAction::Nothing);
            let textures = &g.textures;
            let pipeline = &mut g.pipelines[pipe];
            let reference = pipeline.params.stencil_test.map_or(0, |s| s.front.test_ref as u32);
            let program = &g.shaders[shader];
            let pipeline = pipeline.get(&g.device, program, samples, opaque);
            let uniform_range = g.stream.push(&uniforms, g.stream.align);
            let group = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Phira uniforms"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &g.stream.buffer,
                        offset: uniform_range.start,
                        size: wgpu::BufferSize::new(uniforms.len() as u64),
                    }),
                }],
            });
            let mut entries = Vec::with_capacity(2 * program.images.len());
            for (i, index) in program.images.iter().enumerate() {
                let image = bindings
                    .images
                    .get(*index)
                    .and_then(|t| textures.get(&t.texture))
                    .unwrap_or(&g.textures[&0]);
                entries.push(wgpu::BindGroupEntry {
                    binding: 2 * i as u32,
                    resource: wgpu::BindingResource::TextureView(&image.view),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: 2 * i as u32 + 1,
                    resource: wgpu::BindingResource::Sampler(&image.sampler),
                });
            }
            let images = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Phira images"),
                layout: &pipeline.get_bind_group_layout(1),
                entries: &entries,
            });
            let pass = &mut g.pass.as_mut().unwrap().1;
            pass.set_pipeline(pipeline);
            pass.set_stencil_reference(reference);
            pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0., 1.);
            pass.set_scissor_rect(left as u32, top as u32, (right - left) as u32, (bottom - top) as u32);
            pass.set_bind_group(0, &group, &[]);
            pass.set_bind_group(1, &images, &[]);
            for (slot, vertex) in bindings.vertex_buffers.iter().enumerate() {
                let range = g.stream.push(&g.buffers[&vertex.id], 4);
                pass.set_vertex_buffer(slot as u32, g.stream.buffer.slice(range));
            }
            let ib = bindings.index_buffer;
            let range = g.stream.push(&g.buffers[&ib.id], 4);
            let format = if ib.index == Some(IndexType::Int) {
                wgpu::IndexFormat::Uint32
            } else {
                wgpu::IndexFormat::Uint16
            };
            pass.set_index_buffer(g.stream.buffer.slice(range), format);
            pass.draw_indexed(base as u32..(base + count) as u32, 0, 0..instances as u32);
        });
    }
}
