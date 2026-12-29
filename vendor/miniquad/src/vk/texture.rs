use super::*;
use crate::{native::gl::*, Context};
use std::borrow::Cow;

#[derive(Clone, Copy, Debug, PartialEq, Hash)]
pub struct Texture {
    pub(crate) texture: GLuint,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
}

/// The format of the CPU data, which may differ from the Vulkan image format.
#[repr(u8)]
#[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
pub enum TextureFormat {
    RGB8,
    RGBA8,
    Depth,
    Alpha,
    LuminanceAlpha,
}

impl TextureFormat {
    // Kept for callers using miniquad's legacy texture metadata API.
    pub fn into_gl_params(self, alpha_texture: bool) -> (GLenum, GLenum, GLenum) {
        match self {
            Self::RGB8 => (GL_RGB, GL_RGB, GL_UNSIGNED_BYTE),
            Self::RGBA8 => (GL_RGBA, GL_RGBA, GL_UNSIGNED_BYTE),
            Self::Depth => (GL_DEPTH_COMPONENT, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT),
            Self::Alpha if alpha_texture => (GL_ALPHA, GL_ALPHA, GL_UNSIGNED_BYTE),
            Self::Alpha => (GL_R8, GL_RED, GL_UNSIGNED_BYTE),
            Self::LuminanceAlpha if alpha_texture => (GL_LUMINANCE_ALPHA, GL_LUMINANCE_ALPHA, GL_UNSIGNED_BYTE),
            Self::LuminanceAlpha => (GL_RG, GL_RG, GL_UNSIGNED_BYTE),
        }
    }

    pub fn size(self, width: u32, height: u32) -> u32 {
        width
            * height
            * match self {
                Self::RGB8 => 3,
                Self::RGBA8 => 4,
                Self::Depth | Self::LuminanceAlpha => 2,
                Self::Alpha => 1,
            }
    }

    fn storage(self) -> wgpu::TextureFormat {
        match self {
            // YUV video planes are uploaded directly and sampled from .r.
            Self::Alpha => wgpu::TextureFormat::R8Unorm,
            Self::Depth => wgpu::TextureFormat::Depth16Unorm,
            _ => wgpu::TextureFormat::Rgba8Unorm,
        }
    }

    fn upload_bytes(self, bytes: &[u8]) -> Cow<'_, [u8]> {
        match self {
            Self::RGB8 => Cow::Owned(bytes.chunks_exact(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect()),
            Self::LuminanceAlpha => Cow::Owned(bytes.chunks_exact(2).flat_map(|c| [c[0], c[0], c[0], c[1]]).collect()),
            _ => Cow::Borrowed(bytes),
        }
    }

    fn read_row(self, src: &[u8], dst: &mut [u8]) {
        match self {
            Self::RGB8 => {
                for (rgba, rgb) in src.chunks_exact(4).zip(dst.chunks_exact_mut(3)) {
                    rgb.copy_from_slice(&rgba[..3]);
                }
            }
            Self::LuminanceAlpha => {
                for (rgba, la) in src.chunks_exact(4).zip(dst.chunks_exact_mut(2)) {
                    la.copy_from_slice(&[rgba[0], rgba[3]]);
                }
            }
            _ => dst.copy_from_slice(&src[..dst.len()]),
        }
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum TextureWrap {
    Repeat = GL_REPEAT as isize,
    Mirror = GL_MIRRORED_REPEAT as isize,
    Clamp = GL_CLAMP_TO_EDGE as isize,
}

#[derive(Clone, Copy, Debug, PartialEq, Hash)]
pub enum FilterMode {
    Linear = GL_LINEAR as isize,
    Nearest = GL_NEAREST as isize,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum TextureAccess {
    Static,
    RenderTarget,
}

#[derive(Debug, Copy, Clone)]
pub struct TextureParams {
    pub format: TextureFormat,
    pub wrap: TextureWrap,
    pub filter: FilterMode,
    pub width: u32,
    pub height: u32,
}

impl Default for TextureParams {
    fn default() -> Self {
        Self {
            format: TextureFormat::RGBA8,
            wrap: TextureWrap::Clamp,
            filter: FilterMode::Linear,
            width: 0,
            height: 0,
        }
    }
}

impl TextureParams {
    fn sampler(self, device: &wgpu::Device) -> wgpu::Sampler {
        let wrap = match self.wrap {
            TextureWrap::Repeat => wgpu::AddressMode::Repeat,
            TextureWrap::Mirror => wgpu::AddressMode::MirrorRepeat,
            TextureWrap::Clamp => wgpu::AddressMode::ClampToEdge,
        };
        let filter = match self.filter {
            FilterMode::Linear => wgpu::FilterMode::Linear,
            FilterMode::Nearest => wgpu::FilterMode::Nearest,
        };
        device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wrap,
            address_mode_v: wrap,
            mag_filter: filter,
            min_filter: filter,
            mipmap_filter: filter,
            ..Default::default()
        })
    }

    fn image(self, device: &wgpu::Device, mip_level_count: u32) -> wgpu::Texture {
        use wgpu::TextureUsages as Usage;
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("miniquad texture"),
            size: wgpu::Extent3d {
                width: self.width.max(1),
                height: self.height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format.storage(),
            usage: Usage::TEXTURE_BINDING | Usage::COPY_SRC | Usage::COPY_DST | Usage::RENDER_ATTACHMENT,
            view_formats: &[],
        })
    }
}

pub(super) struct GpuTexture {
    pub sampled: std::cell::Cell<u64>,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    params: TextureParams,
}

impl GpuTexture {
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue, params: TextureParams, bytes: Option<&[u8]>) -> Self {
        let texture = params.image(device, 1);
        let result = Self {
            sampled: std::cell::Cell::new(0),
            view: texture.create_view(&Default::default()),
            texture,
            sampler: params.sampler(device),
            params,
        };
        if let Some(bytes) = bytes {
            result.upload(queue, 0, 0, params.width, params.height, bytes);
        }
        result
    }

    fn upload(&self, queue: &wgpu::Queue, x: u32, y: u32, width: u32, height: u32, bytes: &[u8]) {
        assert_eq!(self.params.format.size(width, height) as usize, bytes.len());
        if width == 0 || height == 0 {
            return;
        }
        let data = self.params.format.upload_bytes(bytes);
        // Queue::write_texture accepts tightly packed rows, including narrow glyphs
        // and odd-width video planes. Only encoder buffer copies require padding.
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                origin: wgpu::Origin3d { x, y, z: 0 },
                ..self.texture.as_image_copy()
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some((data.len() / height as usize) as u32),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }
}

impl Gpu {
    pub(super) fn remove_texture(&mut self, id: u32) {
        if self.textures.remove(&id).is_some() {
            self.stream.invalidate_texture(id);
        }
    }
}

impl Texture {
    pub fn empty() -> Texture {
        Self {
            texture: 0,
            width: 0,
            height: 0,
            format: TextureFormat::RGBA8,
        }
    }

    pub fn id(&self) -> u32 {
        self.texture
    }

    pub fn gl_internal_id(&self) -> GLuint {
        self.texture
    }

    /// # Safety
    /// The id must refer to a live miniquad texture with the given format.
    pub unsafe fn from_raw_id(texture: GLuint, format: TextureFormat) -> Self {
        Self {
            texture,
            format,
            ..Self::empty()
        }
    }

    pub fn delete(&self) {
        if self.texture != 0 {
            with_gpu(|gpu| {
                gpu.remove_texture(self.texture);
            });
        }
    }

    pub fn new_render_texture(ctx: &mut Context, params: TextureParams) -> Texture {
        Self::new(ctx, TextureAccess::RenderTarget, None, params)
    }

    pub fn new(_ctx: &mut Context, _access: TextureAccess, bytes: Option<&[u8]>, params: TextureParams) -> Texture {
        with_gpu(|gpu| {
            let texture = gpu.alloc_id();
            let image = GpuTexture::new(&gpu.device, &gpu.queue, params, bytes);
            gpu.textures.insert(texture, image);
            Self {
                texture,
                width: params.width,
                height: params.height,
                format: params.format,
            }
        })
    }

    pub fn from_data_and_format(ctx: &mut Context, bytes: &[u8], params: TextureParams) -> Texture {
        Self::new(ctx, TextureAccess::Static, Some(bytes), params)
    }

    pub fn from_rgba8(ctx: &mut Context, width: u16, height: u16, bytes: &[u8]) -> Texture {
        Self::from_data_and_format(
            ctx,
            bytes,
            TextureParams {
                width: width.into(),
                height: height.into(),
                ..Default::default()
            },
        )
    }

    pub fn set_filter(&self, _ctx: &mut Context, filter: FilterMode) {
        self.set_min_mag_filter(filter);
    }

    pub fn set_min_mag_filter(&self, filter: FilterMode) {
        self.change_sampler(|params| params.filter = filter);
    }

    pub fn set_wrap(&self, _ctx: &mut Context, wrap: TextureWrap) {
        self.change_sampler(|params| params.wrap = wrap);
    }

    fn change_sampler(&self, change: impl FnOnce(&mut TextureParams)) {
        with_gpu(|gpu| {
            if let Some(image) = gpu.textures.get_mut(&self.texture) {
                let previous = (image.params.wrap, image.params.filter);
                change(&mut image.params);
                if previous != (image.params.wrap, image.params.filter) {
                    gpu.stream.invalidate_texture(self.texture);
                    image.sampler = image.params.sampler(&gpu.device);
                }
            }
        });
    }

    pub fn resize(&mut self, _ctx: &mut Context, width: u32, height: u32, bytes: Option<&[u8]>) {
        with_gpu(|gpu| {
            gpu.flush();
            let old = &gpu.textures[&self.texture];
            let mipmapped = old.texture.mip_level_count() > 1;
            let params = TextureParams { width, height, ..old.params };
            let replacement = GpuTexture::new(&gpu.device, &gpu.queue, params, bytes);
            gpu.stream.invalidate_texture(self.texture);
            gpu.textures.insert(self.texture, replacement);
            self.width = width;
            self.height = height;
            if mipmapped {
                self.build_mipmaps(gpu);
            }
        });
    }

    pub fn update(&self, ctx: &mut Context, bytes: &[u8]) {
        self.update_texture_part(ctx, 0, 0, self.width as i32, self.height as i32, bytes);
    }

    pub fn update_texture_part(&self, _ctx: &mut Context, x_offset: i32, y_offset: i32, width: i32, height: i32, bytes: &[u8]) {
        assert!(x_offset >= 0 && y_offset >= 0 && width >= 0 && height >= 0);
        let (x, y, w, h) = (x_offset as u32, y_offset as u32, width as u32, height as u32);
        assert!(x + w <= self.width && y + h <= self.height);
        with_gpu(|gpu| {
            // Queue writes precede a submission. Flush only when already recorded work
            // uses the old contents. YUV planes and new glyphs typically need no barrier.
            if gpu.textures[&self.texture].sampled.get() == gpu.texture_epoch {
                gpu.flush();
            }
            let image = &gpu.textures[&self.texture];
            image.upload(&gpu.queue, x, y, w, h, bytes);
            if image.texture.mip_level_count() > 1 {
                self.build_mipmaps(gpu);
            }
        });
    }

    pub fn generate_mipmaps(&self) {
        if self.texture == 0 || self.format == TextureFormat::Depth {
            return;
        }
        with_gpu(|gpu| {
            gpu.flush();
            self.build_mipmaps(gpu);
        });
    }

    fn build_mipmaps(&self, gpu: &mut Gpu) {
        let device = &gpu.device;
        let image = gpu.textures.get_mut(&self.texture).unwrap();
        let size = image.texture.size();
        let levels = size.max_mips(wgpu::TextureDimension::D2);
        if levels <= 1 {
            return;
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        // Allocate the chain lazily. Most textures (including render targets and
        // video planes) should only ever allocate level zero.
        if image.texture.mip_level_count() != levels {
            let replacement = image.params.image(device, levels);
            encoder.copy_texture_to_texture(image.texture.as_image_copy(), replacement.as_image_copy(), size);
            gpu.stream.invalidate_texture(self.texture);
            image.view = replacement.create_view(&Default::default());
            image.texture = replacement;
        }

        let format = image.texture.format();
        let single_channel_pipeline;
        let pipeline: &wgpu::RenderPipeline = if format == wgpu::TextureFormat::Rgba8Unorm {
            gpu.mipmap_pipeline.get_or_insert_with(|| mipmap_pipeline(device, format))
        } else {
            single_channel_pipeline = mipmap_pipeline(device, format);
            &single_channel_pipeline
        };
        let layout = pipeline.get_bind_group_layout(0);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let view = |level| {
            image.texture.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let mut src = view(0);
        for level in 1..levels {
            let dst = view(level);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mipmap source"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mipmap downsample"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            src = dst;
        }
        gpu.queue.submit([encoder.finish()]);
    }

    pub fn read_pixels(&self, bytes: &mut [u8]) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        let row_bytes = self.format.size(self.width, 1) as usize;
        let dst = &mut bytes[..row_bytes * self.height as usize];
        with_gpu(|gpu| {
            gpu.flush();
            let texture = &gpu.textures[&self.texture].texture;
            let pitch = (self.width * texture.format().block_copy_size(None).unwrap()).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("texture readback"),
                size: u64::from(pitch) * u64::from(self.height),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                texture.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(pitch),
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
            );
            gpu.queue.submit([encoder.finish()]);
            let (sender, receiver) = std::sync::mpsc::sync_channel(1);
            let slice = buffer.slice(..);
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            gpu.device.poll(wgpu::PollType::Wait).expect("poll texture readback");
            receiver.recv().unwrap().expect("map texture readback");
            let data = slice.get_mapped_range();
            for (src, row) in data.chunks_exact(pitch as usize).zip(dst.chunks_exact_mut(row_bytes)) {
                self.format.read_row(src, row);
            }
            drop(data);
            buffer.unmap();
        });
    }
}

fn mipmap_pipeline(device: &wgpu::Device, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("mipmap shader"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            struct Vertex {
                @builtin(position) position: vec4f,
                @location(0) uv: vec2f,
            }
            @vertex fn vs(@builtin(vertex_index) index: u32) -> Vertex {
                let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
                return Vertex(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
            }
            @group(0) @binding(0) var src: texture_2d<f32>;
            @group(0) @binding(1) var tex_sampler: sampler;
            @fragment fn fs(v: Vertex) -> @location(0) vec4f {
                return textureSampleLevel(src, tex_sampler, v.uv, 0.0);
            }
        "#
            .into(),
        ),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("mipmap pipeline"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_texture_formats_round_trip_across_padded_rows() {
        use TextureFormat::*;
        let row = [1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144];
        for format in [RGB8, RGBA8, LuminanceAlpha, Alpha, Depth] {
            let pixels = &row[..format.size(3, 1) as usize];
            let upload = format.upload_bytes(pixels);
            match format {
                RGB8 => assert_eq!(&*upload, &[1, 4, 9, 255, 16, 25, 36, 255, 49, 64, 81, 255]),
                LuminanceAlpha => assert_eq!(&*upload, &[1, 1, 1, 4, 9, 9, 9, 16, 25, 25, 25, 36]),
                _ => assert!(matches!(upload, Cow::Borrowed(_))),
            }
            let mut padded = [0xcc; wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize];
            padded[..upload.len()].copy_from_slice(&upload);
            let mut readback = vec![0; pixels.len()];
            format.read_row(&padded, &mut readback);
            assert_eq!(readback, pixels, "{:?}", format);
        }
    }
}
