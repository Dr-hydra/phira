use super::*;

type Color = (f32, f32, f32, f32);
const COLOR: vk::Format = vk::Format::R8G8B8A8_UNORM;
const SINGLE: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_1;
const ATTACHMENT: vk::ImageLayout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
const Z_ATTACHMENT: vk::ImageLayout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

pub(super) struct ActivePass {
    pub id: usize,
    pub native: vk::RenderPass,
    pub depth: bool,
}

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
pub(super) struct PassKey {
    samples: vk::SampleCountFlags,
    depth: bool,
    clear_color: bool,
    clear_depth: bool,
    clear_stencil: bool,
}

impl PassKey {
    fn create(self, device: &ash::Device, depth_format: vk::Format) -> vk::RenderPass {
        use vk::{AttachmentLoadOp as Load, AttachmentStoreOp as Store};
        let load = |clear| if clear { Load::CLEAR } else { Load::LOAD };
        let color = vk::AttachmentDescription::default()
            .format(COLOR)
            .samples(self.samples)
            .load_op(load(self.clear_color))
            .store_op(Store::STORE)
            .stencil_load_op(Load::DONT_CARE)
            .stencil_store_op(Store::DONT_CARE)
            .initial_layout(ATTACHMENT)
            .final_layout(ATTACHMENT);
        let mut attachments = vec![color];
        let colors = [vk::AttachmentReference::default().attachment(0).layout(ATTACHMENT)];
        let mut subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&colors);
        let depth = vk::AttachmentReference::default().attachment(1).layout(Z_ATTACHMENT);
        if self.depth {
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(depth_format)
                    .samples(self.samples)
                    .load_op(load(self.clear_depth))
                    .store_op(Store::STORE)
                    .stencil_load_op(load(self.clear_stencil))
                    .stencil_store_op(Store::STORE)
                    .initial_layout(Z_ATTACHMENT)
                    .final_layout(Z_ATTACHMENT),
            );
            subpass = subpass.depth_stencil_attachment(&depth);
        }
        // Inline resolve is required on Adreno. Retain MSAA samples as well:
        // uploads, captures or a flush can interrupt an unfinished chart pass.
        let resolves = [vk::AttachmentReference::default().attachment(attachments.len() as u32).layout(ATTACHMENT)];
        if self.samples != SINGLE {
            attachments.push(color.samples(SINGLE).load_op(Load::DONT_CARE));
            subpass = subpass.resolve_attachments(&resolves);
        }
        let subpasses = [subpass];
        let info = vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses);
        unsafe { device.create_render_pass(&info, None).expect("create Vulkan render pass") }
    }
}

thread_local! {
    static PREPARING_EFFECT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn preparing_effect() -> bool {
    PREPARING_EFFECT.get()
}

/// Prepare chart materials that render to RGB8 and sample a single-level
/// screenTexture. Other materials retain normal implicit mip selection.
/// Macroquad owns the logical handles, so collect them by range without
/// holding a borrow of the device during material creation.
pub fn prepare_opaque_material<T>(load: impl FnOnce() -> T) -> T {
    let first = with_gpu(|g| g.handles.len());
    let result = {
        struct Reset(bool);
        impl Drop for Reset {
            fn drop(&mut self) {
                PREPARING_EFFECT.set(self.0);
            }
        }
        let _reset = Reset(PREPARING_EFFECT.replace(true));
        load()
    };
    with_gpu(|g| {
        if first >= g.handles.len() {
            return;
        }
        if g.compiler.is_none() {
            g.compiler = pipeline::Compiler::new();
        }
        let Some(compiler) = g.compiler.as_ref() else { return };
        let key = PassKey {
            samples: SINGLE,
            depth: false,
            clear_color: false,
            clear_depth: false,
            clear_stencil: false,
        };
        let device = &g.device;
        let format = g.depth_format;
        let pass = *g.passes.entry(key).or_insert_with(|| key.create(device, format));
        for &(index, params) in &g.handles[first..] {
            if params.depth_write || params.depth_test != Comparison::Always || params.stencil_test.is_some() {
                continue;
            }
            let pipeline = &mut g.pipelines[index];
            pipeline.prepare_effect(compiler, &mut g.shaders[pipeline.shader.0], params, pass, g.cache);
        }
    });
    result
}

struct Framebuffer {
    handle: vk::Framebuffer,
    depth: bool,
    resolve: Option<Rc<Image>>,
}

pub(super) struct Target {
    device: ash::Device,
    pub color: Rc<Image>,
    depth: Option<Rc<Image>>,
    pending_depth: Option<f32>,
    pending_stencil: Option<u32>,
    pub full_coverage: bool,
    framebuffers: Vec<Framebuffer>,
    texture: Texture,
    owned_depth: Option<Texture>,
    // A chart MSAA pass borrows a changing resolve destination. A device
    // with only single-sample support falls back to a normal color copy.
    multisampled: bool,
}

impl Target {
    pub(super) fn opaque(&self) -> bool {
        self.texture.format == TextureFormat::RGB8
    }
    fn new(device: &ash::Device, color: Rc<Image>, texture: Texture, owned_depth: Option<Texture>, multisampled: bool) -> Self {
        assert_eq!(color.format, COLOR);
        assert_eq!(color.levels, 1);
        Self {
            device: device.clone(),
            color,
            texture,
            owned_depth,
            multisampled,
            depth: None,
            pending_depth: Some(1.),
            pending_stencil: Some(0),
            full_coverage: false,
            framebuffers: Vec::new(),
        }
    }

    fn framebuffer(&mut self, pass: vk::RenderPass, depth: bool, resolve: Option<Rc<Image>>) -> vk::Framebuffer {
        if let Some(fb) = self
            .framebuffers
            .iter()
            .find(|fb| fb.depth == depth && fb.resolve.as_ref().map(|r| r.view) == resolve.as_ref().map(|r| r.view))
        {
            return fb.handle;
        }
        let mut images = vec![self.color.view];
        if depth {
            images.push(self.depth.as_ref().unwrap().view);
        }
        if let Some(dest) = &resolve {
            assert_eq!((dest.width, dest.height, dest.format, dest.levels), (self.color.width, self.color.height, COLOR, 1));
            images.push(dest.view);
        }
        let info = vk::FramebufferCreateInfo::default()
            .render_pass(pass)
            .attachments(&images)
            .width(self.color.width)
            .height(self.color.height)
            .layers(1);
        let handle = unsafe { self.device.create_framebuffer(&info, None).expect("create Vulkan framebuffer") };
        self.framebuffers.push(Framebuffer { handle, depth, resolve });
        handle
    }
}
impl Drop for Target {
    fn drop(&mut self) {
        for fb in self.framebuffers.drain(..) {
            unsafe {
                self.device.destroy_framebuffer(fb.handle, None);
            }
        }
    }
}

impl RenderPass {
    /// The next draw is a fullscreen effect quad. The renderer still checks
    /// viewport, scissor, shader discard and pipeline state before clearing.
    pub fn fullscreen_effect(&self) {
        with_gpu(|g| g.targets.get_mut(&self.0).unwrap().full_coverage = true);
    }

    /// Use the opaque, bottom-up postprocess output directly as the source
    /// of the presentation triangle. An overlay will materialize it on demand.
    pub fn queue_fullscreen(&self) -> bool {
        with_gpu(|g| {
            let Some(screen) = g.targets.get(&0) else { return false };
            let t = &g.targets[&self.0];
            if !t.opaque() || t.multisampled || t.color.width != screen.color.width || t.color.height != screen.color.height {
                return false;
            }
            g.screen_source = Some(t.color.clone());
            g.screen_clear = None;
            g.end_pass();
            true
        })
    }
    pub fn new(_ctx: &mut Context, texture: Texture, depth: impl Into<Option<Texture>>) -> Self {
        with_gpu(|g| {
            let id = g.alloc_id() as usize;
            let color = g.textures[&texture.texture].image.clone();
            g.targets.insert(id, Target::new(&g.device, color, texture, depth.into(), false));
            Self(id)
        })
    }
    pub fn new_multisampled(_ctx: &mut Context, texture: Texture, samples: u32) -> Self {
        with_gpu(|g| {
            let id = g.alloc_id() as usize;
            let samples = [samples, 4, 2, 8, 16, 1]
                .iter()
                .copied()
                .filter(|n| n.is_power_of_two() && *n <= 16)
                .map(vk::SampleCountFlags::from_raw)
                .find(|n| g.samples.contains(*n))
                .unwrap_or(SINGLE);
            let mut usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
            if samples == SINGLE {
                usage |= vk::ImageUsageFlags::TRANSFER_SRC;
            }
            let color = g.new_image(texture.width, texture.height, COLOR, 1, samples, usage, vk::ImageAspectFlags::COLOR);
            g.targets.insert(id, Target::new(&g.device, color, texture, None, true));
            Self(id)
        })
    }
    pub fn gl_internal_id(&self, _ctx: &mut Context) -> u32 {
        self.0 as u32
    }
    pub fn set_resolve_texture(&self, _ctx: &mut Context, texture: Texture) {
        with_gpu(|g| {
            let target = g.targets.get_mut(&self.0).unwrap();
            debug_assert!(target.multisampled);
            debug_assert_eq!((target.color.width, target.color.height), (texture.width, texture.height));
            target.texture = texture;
        })
    }
    pub fn texture(&self, _ctx: &mut Context) -> Texture {
        with_gpu(|g| g.targets[&self.0].texture)
    }
    pub fn delete(&self, _ctx: &mut Context) {
        with_gpu(|g| {
            if g.pass.as_ref().is_some_and(|p| p.id == self.0) {
                g.end_pass();
            }
            if let Some(target) = g.targets.remove(&self.0) {
                if !target.multisampled {
                    g.remove_texture(target.texture.texture);
                }
                if let Some(depth) = target.owned_depth {
                    g.remove_texture(depth.texture);
                }
                g.retire_target(target);
            }
        });
    }
    pub fn blit_to(&self, _ctx: &mut Context, dest: Self, dim: (u32, u32)) -> bool {
        with_gpu(|g| {
            if self.0 == dest.0 {
                return true;
            }
            g.end_pass();
            let src = &g.targets[&self.0];
            let dst = &g.targets[&dest.0];
            let from = if src.color.samples != SINGLE {
                &g.textures[&src.texture.texture].image
            } else {
                &src.color
            };
            if from.handle == dst.color.handle {
                return true;
            }
            if dst.color.samples != SINGLE {
                return false;
            }
            let (from, to) = (from.clone(), dst.color.clone());
            g.copy(&from, &to, dim);
            true
        })
    }
}

impl Gpu {
    fn copy(&mut self, src: &Image, dst: &Image, dim: (u32, u32)) {
        let width = dim.0.min(src.width).min(dst.width);
        let height = dim.1.min(src.height).min(dst.height);
        if width == 0 || height == 0 || src.handle == dst.handle {
            return;
        }
        assert_eq!(src.format, dst.format);
        let layer = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let region = vk::ImageCopy::default()
            .src_subresource(layer)
            .dst_subresource(layer)
            .extent(vk::Extent3D { width, height, depth: 1 });
        self.transition(src, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        self.transition(dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let cmd = self.cmd();
        unsafe {
            self.device
                .cmd_copy_image(cmd, src.handle, src.layout.get(), dst.handle, dst.layout.get(), &[region]);
        }
    }
    pub(crate) fn capture(&mut self, width: u32, height: u32) {
        self.flush_screen_clear();
        if let (Some(screen), Some(dst)) = (self.targets.get(&0), self.textures.get(&self.capture_texture)) {
            let (from, to) = (self.screen_source.as_ref().unwrap_or(&screen.color).clone(), dst.image.clone());
            self.copy(&from, &to, (width, height));
        }
    }
    pub(super) fn materialize_screen(&mut self) {
        if let Some(source) = self.screen_source.take() {
            let screen = self.targets[&0].color.clone();
            self.copy(&source, &screen, (screen.width, screen.height));
            self.retire(source);
        }
    }
    pub(super) fn flush_screen_clear(&mut self) {
        if let Some(clear) = self.screen_clear.take() {
            self.begin(0, Some(clear), false);
        }
    }
    fn screen(&mut self, width: u32, height: u32) {
        if self.targets.get(&0).is_some_and(|t| t.color.width == width && t.color.height == height) {
            return;
        }
        self.end_pass();
        use vk::ImageUsageFlags as U;
        self.screen_source = None;
        self.screen_clear = None;
        let color = self.new_image(
            width,
            height,
            COLOR,
            1,
            SINGLE,
            U::COLOR_ATTACHMENT | U::TRANSFER_SRC | U::TRANSFER_DST | U::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        );
        if let Some(old) = self.targets.insert(0, Target::new(&self.device, color, Texture::empty(), None, false)) {
            self.retire_target(old);
        }
    }

    fn clear_target(&mut self, id: usize, action: PassAction) {
        if let PassAction::Clear { color, depth, stencil } = action {
            let t = self.targets.get_mut(&id).unwrap();
            if let Some(d) = depth {
                t.pending_depth = Some(d);
            }
            if let Some(s) = stencil {
                t.pending_stencil = Some(s as u32);
            }
            if color.is_some() {
                if id == 0 {
                    // Macroquad always clears at frame start. When a chart
                    // supplies the entire frame we can skip this pass entirely.
                    self.screen_source = None;
                    self.screen_clear = color;
                    return;
                }
                t.full_coverage = false;
                self.begin(id, color, false);
            } else if self.pass.as_ref().is_some_and(|p| p.id == id && p.depth) {
                self.end_pass();
            }
        }
    }

    // Delay depth/stencil creation and clears until the first actual user.
    // Most frames, including fullscreen postprocessing, are color-only.
    pub(super) fn begin(&mut self, id: usize, clear: Option<Color>, depth: bool) {
        let clear = if id == 0 { clear.or(self.screen_clear.take()) } else { clear };
        if clear.is_none() && self.pass.as_ref().is_some_and(|p| p.id == id && (!depth || p.depth)) {
            return;
        }
        self.end_pass();
        let t = &self.targets[&id];
        let color = t.color.clone();
        let samples = color.samples;
        let resolve = (samples != SINGLE).then(|| self.textures[&t.texture.texture].image.clone());
        let alpha = if t.opaque() { 1. } else { 0. };
        let clear = clear.or_else(|| (color.layout.get() == vk::ImageLayout::UNDEFINED).then_some((0., 0., 0., alpha)));
        let (r, g, b, a) = clear.unwrap_or_default();
        let a = if t.opaque() { 1. } else { a };
        if depth && t.depth.is_none() {
            let image = self.new_image(
                color.width,
                color.height,
                self.depth_format,
                1,
                samples,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            );
            self.targets.get_mut(&id).unwrap().depth = Some(image);
        }
        self.transition(&color, ATTACHMENT);
        if let Some(dest) = &resolve {
            self.transition(dest, ATTACHMENT);
        }
        let (clear_depth, clear_stencil) = if depth {
            let t = self.targets.get_mut(&id).unwrap();
            let values = (t.pending_depth.take(), t.pending_stencil.take());
            let z = t.depth.as_ref().unwrap().clone();
            self.transition(&z, Z_ATTACHMENT);
            values
        } else {
            (None, None)
        };
        let key = PassKey {
            samples,
            depth,
            clear_color: clear.is_some(),
            clear_depth: clear_depth.is_some(),
            clear_stencil: clear_stencil.is_some(),
        };
        let device = &self.device;
        let format = self.depth_format;
        let native = *self.passes.entry(key).or_insert_with(|| key.create(device, format));
        let framebuffer = self.targets.get_mut(&id).unwrap().framebuffer(native, depth, resolve);
        let area = vk::Rect2D::default().extent(vk::Extent2D {
            width: color.width,
            height: color.height,
        });
        let values = [
            vk::ClearValue {
                color: vk::ClearColorValue { float32: [r, g, b, a] },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: clear_depth.unwrap_or(1.),
                    stencil: clear_stencil.unwrap_or(0),
                },
            },
        ];
        let info = vk::RenderPassBeginInfo::default()
            .render_pass(native)
            .framebuffer(framebuffer)
            .render_area(area)
            .clear_values(&values[..if depth { 2 } else { 1 }]);
        let cmd = self.cmd();
        unsafe {
            self.device.cmd_begin_render_pass(cmd, &info, vk::SubpassContents::INLINE);
        }
        self.pass = Some(ActivePass { id, native, depth });
        self.frames[self.slot].state.begin();
    }
}
impl GraphicsContext {
    pub fn begin_default_pass(&mut self, action: PassAction) {
        self.begin_pass(None, action);
    }
    pub fn begin_pass(&mut self, pass: impl Into<Option<RenderPass>>, action: PassAction) {
        self.target = pass.into().map_or(0, |p| p.0);
        let (width, height) = with_gpu(|g| {
            if self.target == 0 {
                let (w, h) = self.screen_size();
                g.screen(w as u32, h as u32);
            }
            g.clear_target(self.target, action);
            let color = &g.targets[&self.target].color;
            (color.width, color.height)
        });
        self.viewport = Rect(0, 0, width as i32, height as i32);
        self.scissor = self.viewport;
    }
    pub fn clear(&self, color: Option<(f32, f32, f32, f32)>, depth: Option<f32>, stencil: Option<i32>) {
        with_gpu(|g| {
            if self.target == 0 {
                let (w, h) = self.screen_size();
                g.screen(w as u32, h as u32);
            }
            g.clear_target(self.target, PassAction::Clear { color, depth, stencil });
        })
    }
    pub fn end_render_pass(&mut self) {
        self.target = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn fullscreen_output_preserves_clipped_pixels_and_stencil_overlays() {
        let mut ctx = GraphicsContext::init(Gpu::new(GraphicsContext::instance(), None, false));
        let size = TextureParams {
            width: 4,
            height: 2,
            ..Default::default()
        };
        let chart = Texture::new_render_texture(
            &mut ctx,
            TextureParams {
                format: TextureFormat::RGB8,
                ..size
            },
        );
        let target = RenderPass::new(&mut ctx, chart, None);
        let capture = Texture::new_render_texture(&mut ctx, size);
        with_gpu(|g| {
            g.screen(4, 2);
            g.capture_texture = capture.texture;
            g.clear_target(0, PassAction::clear_color(1., 1., 1., 1.));
            assert!(g.pass.is_none());
        });
        let shader = Shader::new(
            &mut ctx,
            "attribute vec2 pos; void main(){ gl_Position=vec4(pos,0.,1.); }",
            "uniform vec4 tint; void main(){ gl_FragColor=tint; }",
            ShaderMeta {
                images: vec![],
                uniforms: UniformBlockLayout {
                    uniforms: vec![UniformDesc::new("tint", UniformType::Float4)],
                },
            },
        )
        .unwrap();
        let position = [VertexAttribute::new("pos", VertexFormat::Float2)];
        let layout = [BufferLayout::default()];
        let pipeline = prepare_opaque_material(|| Pipeline::new(&mut ctx, &layout, &position, shader));
        with_gpu(|g| {
            if g.compiler.is_some() {
                assert!(g.pipelines[g.handles[pipeline.0].0].is_preparing());
            }
        });
        let stencil = |ctx: &mut Context, write| {
            let face = StencilFaceState {
                fail_op: StencilOp::Keep,
                depth_fail_op: StencilOp::Keep,
                pass_op: if write { StencilOp::Replace } else { StencilOp::Keep },
                test_func: if write { CompareFunc::Always } else { CompareFunc::Equal },
                test_ref: 3,
                test_mask: 255,
                write_mask: 255,
            };
            Pipeline::with_params(
                ctx,
                &layout,
                &position,
                shader,
                PipelineParams {
                    stencil_test: Some(StencilState { front: face, back: face }),
                    color_write: (!write, !write, !write, !write),
                    ..Default::default()
                },
            )
        };
        let mask = stencil(&mut ctx, true);
        let overlay = stencil(&mut ctx, false);
        let vertices = [-1f32, -1., 3., -1., -1., 3.];
        let data = vertices.map(f32::to_ne_bytes);
        let bindings = Bindings {
            vertex_buffers: vec![Buffer::immutable(&mut ctx, BufferType::VertexBuffer, &vertices)],
            index_buffer: Buffer::immutable(&mut ctx, BufferType::IndexBuffer, &[0u16, 1, 2]),
            images: vec![],
        };
        ctx.apply_bindings(&bindings);
        ctx.begin_pass(target, PassAction::clear_color(1., 0., 0., 1.));
        ctx.apply_pipeline(&pipeline);
        ctx.apply_scissor_rect(0, 0, 2, 2);
        ctx.apply_uniforms(&[0f32, 1., 0., 0.]);
        target.fullscreen_effect();
        ctx.draw_with_vertex_stream(0, 3, 1, 0, data.as_flattened());
        ctx.end_render_pass();
        assert!(target.queue_fullscreen());
        with_gpu(|g| {
            assert!(!g.pipelines[g.handles[pipeline.0].0].is_preparing());
            assert!(g.targets[&target.0].depth.is_none());
            assert!(g.screen_source.is_some());
            assert!(g.screen_clear.is_none());
            g.capture(4, 2);
        });
        let mut pixels = [0; 32];
        capture.read_pixels(&mut pixels);
        for row in pixels.chunks_exact(16) {
            assert_eq!(&row[..8], &[0, 255, 0, 255].repeat(2));
            assert_eq!(&row[8..], &[255, 0, 0, 255].repeat(2));
        }
        // The logical default target still has the viewport of this chart.
        // An overlay must materialize the pending frame before stencil writes.
        ctx.apply_pipeline(&mask);
        ctx.apply_scissor_rect(1, 0, 2, 2);
        ctx.draw(0, 3, 1);
        with_gpu(Gpu::flush);
        ctx.apply_pipeline(&overlay);
        ctx.apply_scissor_rect(0, 0, 4, 2);
        ctx.apply_uniforms(&[0f32, 0., 1., 1.]);
        ctx.draw(0, 3, 1);
        with_gpu(|g| {
            assert!(g.screen_source.is_none());
            g.capture(4, 2);
        });
        capture.read_pixels(&mut pixels);
        for row in pixels.chunks_exact(16) {
            assert_eq!(&row[..4], &[0, 255, 0, 255]);
            assert_eq!(&row[4..12], &[0, 0, 255, 255].repeat(2));
            assert_eq!(&row[12..], &[255, 0, 0, 255]);
        }
        // A frame containing just a clear must still reach screen captures.
        with_gpu(|g| {
            g.clear_target(0, PassAction::clear_color(1., 1., 0., 1.));
            g.capture(4, 2);
        });
        capture.read_pixels(&mut pixels);
        assert_eq!(&pixels[..], &[255, 255, 0, 255].repeat(8));
        target.delete(&mut ctx);
        capture.delete();
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn resolve_and_copy_keep_draw_order_and_opaque_alpha() {
        let mut ctx = GraphicsContext::init(Gpu::new(GraphicsContext::instance(), None, false));
        let params = TextureParams {
            width: 8,
            height: 4,
            format: TextureFormat::RGB8,
            ..Default::default()
        };
        let src = Texture::new_render_texture(&mut ctx, params);
        let resolved = RenderPass::new(&mut ctx, src, None);
        let msaa = RenderPass::new_multisampled(&mut ctx, src, 2);
        let dst = Texture::new_render_texture(&mut ctx, params);
        let copied = RenderPass::new(&mut ctx, dst, None);
        let shader = Shader::new(
            &mut ctx,
            "attribute vec2 position; void main() { gl_Position = vec4(position,0.,1.); }",
            "uniform vec4 tint; void main() { gl_FragColor = tint; }",
            ShaderMeta {
                images: vec![],
                uniforms: UniformBlockLayout {
                    uniforms: vec![UniformDesc::new("tint", UniformType::Float4)],
                },
            },
        )
        .unwrap();
        let pipeline = Pipeline::new(&mut ctx, &[BufferLayout::default()], &[VertexAttribute::new("position", VertexFormat::Float2)], shader);
        let bindings = Bindings {
            vertex_buffers: vec![Buffer::immutable(&mut ctx, BufferType::VertexBuffer, &[-1f32, -1., 3., -1., -1., 3.])],
            index_buffer: Buffer::immutable(&mut ctx, BufferType::IndexBuffer, &[0u16, 1, 2]),
            images: vec![],
        };
        ctx.begin_pass(msaa, PassAction::clear_color(0., 0., 0., 0.));
        ctx.apply_pipeline(&pipeline);
        ctx.apply_bindings(&bindings);
        // The second draw must not overwrite the first draw's stream data.
        ctx.apply_uniforms(&[1f32, 0., 0., 0.]);
        ctx.draw(0, 3, 1);
        ctx.apply_scissor_rect(4, 0, 8, 4);
        ctx.apply_uniforms(&[0f32, 1., 0., 0.]);
        ctx.draw(0, 3, 1);
        ctx.end_render_pass();
        assert!(msaa.blit_to(&mut ctx, resolved, (8, 4)));
        assert!(resolved.blit_to(&mut ctx, copied, (8, 4)));
        let mut pixels = [0; 8 * 4 * 4];
        // Read all four storage channels on the emulated RGB8 attachment.
        let rgba = Texture {
            format: TextureFormat::RGBA8,
            ..dst
        };
        rgba.read_pixels(&mut pixels);
        for row in pixels.chunks_exact(8 * 4) {
            assert_eq!(&row[..16], &[255, 0, 0, 255].repeat(4));
            assert_eq!(&row[16..], &[0, 255, 0, 255].repeat(4));
        }

        // An odd number of effects switches the next frame's destination.
        // A submission midway through that frame must preserve earlier samples.
        let previous = pixels;
        msaa.set_resolve_texture(&mut ctx, dst);
        ctx.begin_pass(msaa, PassAction::clear_color(0., 0., 0., 0.));
        ctx.apply_uniforms(&[0f32, 0., 1., 0.]);
        ctx.draw(0, 3, 1);
        with_gpu(Gpu::flush);
        ctx.apply_scissor_rect(4, 0, 4, 4);
        ctx.apply_uniforms(&[1f32, 1., 0., 0.]);
        ctx.draw(0, 3, 1);
        ctx.end_render_pass();
        assert!(msaa.blit_to(&mut ctx, copied, (8, 4)));
        msaa.delete(&mut ctx);
        rgba.read_pixels(&mut pixels);
        for row in pixels.chunks_exact(8 * 4) {
            assert_eq!(&row[..16], &[0, 0, 255, 255].repeat(4));
            assert_eq!(&row[16..], &[255, 255, 0, 255].repeat(4));
        }
        Texture {
            format: TextureFormat::RGBA8,
            ..src
        }
        .read_pixels(&mut pixels);
        assert_eq!(pixels, previous);
        resolved.delete(&mut ctx);
        copied.delete(&mut ctx);
    }
}
