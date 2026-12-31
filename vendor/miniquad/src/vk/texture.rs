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
        let bytes = match self {
            Self::RGB8 => 3,
            Self::RGBA8 => 4,
            Self::Depth | Self::LuminanceAlpha => 2,
            Self::Alpha => 1,
        };
        width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(bytes))
            .expect("texture size overflow")
    }

    fn storage(self) -> vk::Format {
        match self {
            // YUV video planes are uploaded directly and sampled from .r.
            Self::Alpha => vk::Format::R8_UNORM,
            Self::Depth => vk::Format::D16_UNORM,
            _ => vk::Format::R8G8B8A8_UNORM,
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

#[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
pub enum TextureWrap {
    Repeat = GL_REPEAT as isize,
    Mirror = GL_MIRRORED_REPEAT as isize,
    Clamp = GL_CLAMP_TO_EDGE as isize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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
    fn sampler(self, device: &ash::Device, cache: &mut HashMap<(TextureWrap, FilterMode), vk::Sampler>) -> vk::Sampler {
        // Linear filtering isn't guaranteed for D16. The only depth textures
        // in this interface are single-sampled, non-comparison images.
        let filter = if self.format == TextureFormat::Depth {
            FilterMode::Nearest
        } else {
            self.filter
        };
        *cache.entry((self.wrap, filter)).or_insert_with(|| {
            let wrap = match self.wrap {
                TextureWrap::Repeat => vk::SamplerAddressMode::REPEAT,
                TextureWrap::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
                TextureWrap::Clamp => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            };
            let (filter, mipmap) = match filter {
                FilterMode::Linear => (vk::Filter::LINEAR, vk::SamplerMipmapMode::LINEAR),
                FilterMode::Nearest => (vk::Filter::NEAREST, vk::SamplerMipmapMode::NEAREST),
            };
            let info = vk::SamplerCreateInfo::default()
                .address_mode_u(wrap)
                .address_mode_v(wrap)
                .address_mode_w(wrap)
                .mag_filter(filter)
                .min_filter(filter)
                .mipmap_mode(mipmap)
                .max_lod(vk::LOD_CLAMP_NONE);
            // Samplers belong to the device, including while old descriptors are in flight.
            unsafe { device.create_sampler(&info, None).expect("create texture sampler") }
        })
    }

    fn image(self, gpu: &Gpu, levels: u32) -> Rc<Image> {
        let mut usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let aspect = match self.format {
            TextureFormat::Depth => {
                usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
                vk::ImageAspectFlags::DEPTH
            }
            // Single-channel video planes never need color attachment support.
            TextureFormat::Alpha => vk::ImageAspectFlags::COLOR,
            _ => {
                if levels == 1 {
                    usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
                }
                vk::ImageAspectFlags::COLOR
            }
        };
        gpu.new_image(self.width.max(1), self.height.max(1), self.format.storage(), levels, vk::SampleCountFlags::TYPE_1, usage, aspect)
    }
}

pub(super) struct GpuTexture {
    pub image: Rc<Image>,
    pub sampler: vk::Sampler,
    params: TextureParams,
}

fn layers(image: &Image, level: u32) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(image.aspect)
        .mip_level(level)
        .layer_count(1)
}

fn mip_range(image: &Image, base: u32, count: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(image.aspect)
        .base_mip_level(base)
        .level_count(count)
        .layer_count(1)
}

fn extent(width: u32, height: u32) -> vk::Extent3D {
    vk::Extent3D { width, height, depth: 1 }
}

impl GpuTexture {
    pub(super) fn point_sampler(&self, device: &ash::Device, cache: &mut HashMap<(TextureWrap, FilterMode), vk::Sampler>) -> vk::Sampler {
        TextureParams {
            filter: FilterMode::Nearest,
            ..self.params
        }
        .sampler(device, cache)
    }

    pub(super) fn new(gpu: &mut Gpu, params: TextureParams, bytes: Option<&[u8]>) -> Self {
        Self::with_levels(gpu, params, bytes, 1)
    }

    fn with_levels(gpu: &mut Gpu, params: TextureParams, bytes: Option<&[u8]>, levels: u32) -> Self {
        let image = params.image(gpu, levels);
        let sampler = params.sampler(&gpu.device, &mut gpu.samplers);
        let texture = Self { image, sampler, params };
        if let Some(bytes) = bytes.filter(|_| params.width != 0 && params.height != 0) {
            upload(gpu, &texture.image, params.format, (0, 0, params.width, params.height), bytes);
        } else {
            // Some callers fill only a subregion of a new image (glyph atlases,
            // paint lines). Undefined Vulkan memory must never become visible.
            let image = &texture.image;
            let dst = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            gpu.transition(image, dst);
            let cmd = gpu.cmd();
            let ranges = [mip_range(image, 0, levels)];
            unsafe {
                if params.format == TextureFormat::Depth {
                    let clear = vk::ClearDepthStencilValue { depth: 1., stencil: 0 };
                    gpu.device.cmd_clear_depth_stencil_image(cmd, image.handle, dst, &clear, &ranges);
                } else {
                    let alpha = if params.format == TextureFormat::RGB8 { 1. } else { 0. };
                    let clear = vk::ClearColorValue {
                        float32: [0., 0., 0., alpha],
                    };
                    gpu.device.cmd_clear_color_image(cmd, image.handle, dst, &clear, &ranges);
                }
            }
        }
        texture
    }
}

fn upload(gpu: &mut Gpu, image: &Image, format: TextureFormat, (x, y, width, height): (u32, u32, u32, u32), bytes: &[u8]) {
    // Texture handles are copyable and can outlive a resize. Validate against
    // the actual allocation before recording a device copy, also in release.
    assert!(x <= image.width && width <= image.width - x && y <= image.height && height <= image.height - y);
    assert!(image.format == format.storage());
    assert_eq!(bytes.len(), format.size(width, height) as usize);
    if width == 0 || height == 0 {
        return;
    }
    let data = format.upload_bytes(bytes);
    let (buffer, offset) = gpu.stage(&data);
    let region = vk::BufferImageCopy::default()
        .buffer_offset(offset)
        .image_subresource(layers(image, 0))
        .image_offset(vk::Offset3D {
            x: x as i32,
            y: y as i32,
            z: 0,
        })
        .image_extent(extent(width, height));
    // The copy is ordered after previous sampling in the same command stream.
    // A zero row length keeps odd-width R8 planes and glyphs tightly packed.
    gpu.transition(image, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
    let cmd = gpu.cmd();
    unsafe {
        gpu.device
            .cmd_copy_buffer_to_image(cmd, buffer, image.handle, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
    }
    if image.levels > 1 {
        downsample(gpu, image);
    } else if width == image.width && height == image.height {
        // Prepare complete uploads before drawing starts. For successive glyph
        // updates, stay in TRANSFER_DST until the first sampling draw.
        gpu.transition(image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    }
}

impl Gpu {
    pub(super) fn remove_texture(&mut self, id: u32) {
        if let Some(texture) = self.textures.remove(&id) {
            self.retire(texture.image);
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
            let image = GpuTexture::new(gpu, params, bytes);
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
            if let Some(texture) = gpu.textures.get_mut(&self.texture) {
                let previous = (texture.params.wrap, texture.params.filter);
                change(&mut texture.params);
                if previous != (texture.params.wrap, texture.params.filter) {
                    texture.sampler = texture.params.sampler(&gpu.device, &mut gpu.samplers);
                }
            }
        });
    }

    pub fn resize(&mut self, _ctx: &mut Context, width: u32, height: u32, bytes: Option<&[u8]>) {
        with_gpu(|gpu| {
            let old = &gpu.textures[&self.texture];
            // A mipmapped resize can upload directly into the new chain,
            // avoiding a whole temporary base image and a second copy.
            let levels = if old.image.levels > 1 { width.max(height).max(1).ilog2() + 1 } else { 1 };
            let params = TextureParams { width, height, ..old.params };
            let replacement = GpuTexture::with_levels(gpu, params, bytes, levels);
            let old = gpu.textures.insert(self.texture, replacement).unwrap();
            gpu.retire(old.image);
            self.width = width;
            self.height = height;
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
            let image = gpu.textures[&self.texture].image.clone();
            upload(gpu, &image, self.format, (x, y, w, h), bytes);
        });
    }

    pub fn generate_mipmaps(&self) {
        if self.texture != 0 && self.format != TextureFormat::Depth {
            with_gpu(|gpu| self.build_mipmaps(gpu));
        }
    }

    fn build_mipmaps(&self, gpu: &mut Gpu) {
        let texture = &gpu.textures[&self.texture];
        let src = texture.image.clone();
        let levels = src.width.max(src.height).ilog2() + 1;
        if levels == 1 || texture.params.format == TextureFormat::Depth {
            return;
        }
        let dst_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        if src.levels == levels {
            gpu.transition(&src, dst_layout);
            downsample(gpu, &src);
            return;
        }

        // Allocate a chain lazily. If the device cannot filter blits in this
        // format, the original single-level texture is still usable.
        let props = unsafe { gpu.instance.get_physical_device_format_properties(gpu.physical, src.format) };
        let required = vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
        if !props.optimal_tiling_features.contains(required) {
            return;
        }
        let chain = texture.params.image(gpu, levels);
        let src_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        gpu.transition(&src, src_layout);
        gpu.transition(&chain, dst_layout);
        let region = vk::ImageCopy::default()
            .src_subresource(layers(&src, 0))
            .dst_subresource(layers(&chain, 0))
            .extent(extent(src.width, src.height));
        let cmd = gpu.cmd();
        unsafe {
            gpu.device
                .cmd_copy_image(cmd, src.handle, src_layout, chain.handle, dst_layout, &[region]);
        }
        downsample(gpu, &chain);
        gpu.textures.get_mut(&self.texture).unwrap().image = chain;
        gpu.retire(src);
    }

    pub fn read_pixels(&self, bytes: &mut [u8]) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        let dst = &mut bytes[..self.format.size(self.width, self.height) as usize];
        with_gpu(|gpu| {
            let image = gpu.textures[&self.texture].image.clone();
            assert_eq!((self.width, self.height), (image.width, image.height));
            read_level(gpu, &image, self.format, 0, dst);
        });
    }
}

// Generate the mip chain on the graphics queue without submitting or waiting.
// The image enters entirely in TRANSFER_DST. Each blit promotes just its
// source to TRANSFER_SRC, then one final barrier reunites the whole image.
fn downsample(gpu: &mut Gpu, image: &Image) {
    use vk::{AccessFlags as Access, ImageLayout as Layout, PipelineStageFlags as Stage};

    debug_assert!(image.levels > 1 && image.layout.get() == Layout::TRANSFER_DST_OPTIMAL);
    let cmd = gpu.cmd();
    let base = vk::ImageMemoryBarrier::default()
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image.handle);
    let end = |level: u32| vk::Offset3D {
        x: (image.width >> level).max(1) as i32,
        y: (image.height >> level).max(1) as i32,
        z: 1,
    };
    for level in 1..image.levels {
        let barrier = base
            .old_layout(Layout::TRANSFER_DST_OPTIMAL)
            .new_layout(Layout::TRANSFER_SRC_OPTIMAL)
            .src_access_mask(Access::TRANSFER_WRITE)
            .dst_access_mask(Access::TRANSFER_READ)
            .subresource_range(mip_range(image, level - 1, 1));
        let region = vk::ImageBlit::default()
            .src_subresource(layers(image, level - 1))
            .src_offsets([vk::Offset3D::default(), end(level - 1)])
            .dst_subresource(layers(image, level))
            .dst_offsets([vk::Offset3D::default(), end(level)]);
        unsafe {
            gpu.device
                .cmd_pipeline_barrier(cmd, Stage::TRANSFER, Stage::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[barrier]);
            gpu.device.cmd_blit_image(
                cmd,
                image.handle,
                Layout::TRANSFER_SRC_OPTIMAL,
                image.handle,
                Layout::TRANSFER_DST_OPTIMAL,
                &[region],
                vk::Filter::LINEAR,
            );
        }
    }
    let last = image.levels - 1;
    let sample = base
        .new_layout(Layout::SHADER_READ_ONLY_OPTIMAL)
        .src_access_mask(Access::TRANSFER_READ | Access::TRANSFER_WRITE)
        .dst_access_mask(Access::SHADER_READ);
    let barriers = [
        sample
            .old_layout(Layout::TRANSFER_SRC_OPTIMAL)
            .subresource_range(mip_range(image, 0, last)),
        sample
            .old_layout(Layout::TRANSFER_DST_OPTIMAL)
            .subresource_range(mip_range(image, last, 1)),
    ];
    unsafe {
        gpu.device.cmd_pipeline_barrier(
            cmd,
            Stage::TRANSFER,
            Stage::VERTEX_SHADER | Stage::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barriers,
        );
    }
    image.layout.set(Layout::SHADER_READ_ONLY_OPTIMAL);
}

fn read_level(gpu: &mut Gpu, image: &Image, format: TextureFormat, level: u32, dst: &mut [u8]) {
    assert!(level < image.levels && image.format == format.storage());
    let width = (image.width >> level).max(1);
    let height = (image.height >> level).max(1);
    assert_eq!(dst.len(), format.size(width, height) as usize);
    let converted = matches!(format, TextureFormat::RGB8 | TextureFormat::LuminanceAlpha);
    let size = if converted {
        TextureFormat::RGBA8.size(width, height) as usize
    } else {
        dst.len()
    };
    let buffer = gpu.readback_buffer(size);
    let region = vk::BufferImageCopy::default()
        .image_subresource(layers(image, level))
        .image_extent(extent(width, height));
    gpu.end_pass();
    gpu.transition(image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
    let cmd = gpu.cmd();
    let barrier = vk::BufferMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::HOST_READ)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer.handle)
        .size(vk::WHOLE_SIZE);
    unsafe {
        gpu.device
            .cmd_copy_image_to_buffer(cmd, image.handle, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer.handle, &[region]);
        gpu.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[],
            &[barrier],
            &[],
        );
    }
    gpu.finish();
    if converted {
        let mut packed = vec![0; size];
        buffer.read(&mut packed);
        format.read_row(&packed, dst);
    } else {
        buffer.read(dst);
    }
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
            let mut padded = [0xcc; 16];
            padded[..upload.len()].copy_from_slice(&upload);
            let mut readback = vec![0; pixels.len()];
            format.read_row(&padded, &mut readback);
            assert_eq!(readback, pixels, "{:?}", format);
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn odd_width_uploads_and_mip_updates_round_trip() {
        use TextureFormat::*;
        let mut ctx = GraphicsContext::init(Gpu::new(GraphicsContext::instance(), None, false));
        for format in [RGB8, RGBA8, LuminanceAlpha, Alpha, Depth] {
            let params = TextureParams {
                width: 3,
                height: 5,
                format,
                ..Default::default()
            };
            let texture = Texture::new_render_texture(&mut ctx, params);
            let mut pixels = vec![0x7f; format.size(3, 5) as usize];
            texture.read_pixels(&mut pixels);
            assert!(pixels.iter().all(|&v| v == if format == Depth { 255 } else { 0 }));
            let data: Vec<u8> = (0..pixels.len() as u8).collect();
            texture.update(&mut ctx, &data);
            texture.read_pixels(&mut pixels);
            assert_eq!(pixels, data, "{:?}", format);
            texture.delete();
        }

        // Each 3x5 -> 1x2 -> 1x1 linear blit samples the center column.
        // Regenerating the mip chain must pick up a partial upload.
        let params = TextureParams {
            width: 3,
            height: 5,
            format: Alpha,
            ..Default::default()
        };
        let mut texture = Texture::from_data_and_format(&mut ctx, &[40; 15], params);
        texture.generate_mipmaps();
        let check_mip = |texture: Texture, level, value| {
            with_gpu(|gpu| {
                let image = gpu.textures[&texture.texture].image.clone();
                let mut result = [0];
                assert_eq!(image.levels, level + 1);
                read_level(gpu, &image, Alpha, level, &mut result);
                assert_eq!(result[0], value);
            });
        };
        check_mip(texture, 2, 40);
        texture.update_texture_part(&mut ctx, 1, 0, 1, 5, &[90; 5]);
        check_mip(texture, 2, 90);
        let mut base = [0; 15];
        texture.read_pixels(&mut base);
        assert_eq!(base, [40, 90, 40].repeat(5).as_slice());
        texture.resize(&mut ctx, 2, 1, Some(&[20, 60]));
        check_mip(texture, 1, 40);
        texture.delete();
    }
}
