use super::*;

pub(super) struct Target {
    pub color: wgpu::Texture,
    view: wgpu::TextureView,
    depth: wgpu::TextureView,
    texture: Texture,
    owned_depth: Option<Texture>,
    multisampled: bool,
}

impl Target {
    pub(super) fn opaque(&self) -> bool {
        self.texture.format == TextureFormat::RGB8
    }
    fn new(device: &wgpu::Device, color: wgpu::Texture, texture: Texture, owned_depth: Option<Texture>, multisampled: bool) -> Self {
        let depth = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Phira depth/stencil"),
                size: color.size(),
                mip_level_count: 1,
                sample_count: color.sample_count(),
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth24PlusStencil8,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let view = color.create_view(&wgpu::TextureViewDescriptor {
            mip_level_count: Some(1),
            ..Default::default()
        });
        Self {
            color,
            view,
            depth,
            texture,
            owned_depth,
            multisampled,
        }
    }
    fn attachment(device: &wgpu::Device, width: u32, height: u32, samples: u32) -> wgpu::Texture {
        use wgpu::TextureUsages as Usage;
        let usage = if samples == 1 {
            Usage::RENDER_ATTACHMENT | Usage::TEXTURE_BINDING | Usage::COPY_SRC | Usage::COPY_DST
        } else {
            Usage::RENDER_ATTACHMENT
        };
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Phira framebuffer"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage,
            view_formats: &[],
        })
    }
}

impl RenderPass {
    pub fn new(_ctx: &mut Context, texture: Texture, depth: impl Into<Option<Texture>>) -> Self {
        with_gpu(|g| {
            let id = g.alloc_id() as usize;
            let color = g.textures[&texture.texture].texture.clone();
            g.targets.insert(id, Target::new(&g.device, color, texture, depth.into(), false));
            Self(id)
        })
    }
    pub fn new_multisampled(_ctx: &mut Context, texture: Texture, samples: u32) -> Self {
        with_gpu(|g| {
            let id = g.alloc_id() as usize;
            // On many mobile GPUs Vulkan supports 4x but not 2x.
            let supported = |n| {
                [wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Depth24PlusStencil8]
                    .iter()
                    .all(|fmt| g.adapter.get_texture_format_features(*fmt).flags.sample_count_supported(n))
            };
            let samples = if g.device.features().contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
                && [2, 4, 8, 16].contains(&samples)
                && supported(samples)
            {
                samples
            } else {
                4
            };
            let color = Target::attachment(&g.device, texture.width, texture.height, samples);
            g.targets.insert(id, Target::new(&g.device, color, texture, None, true));
            Self(id)
        })
    }
    pub fn gl_internal_id(&self, _ctx: &mut Context) -> u32 {
        self.0 as u32
    }
    /// Select the single-sample output before drawing the next MSAA pass.
    pub fn set_resolve_texture(&self, _ctx: &mut Context, texture: Texture) {
        with_gpu(|g| {
            let target = g.targets.get_mut(&self.0).unwrap();
            debug_assert!(target.multisampled);
            debug_assert_eq!((target.color.width(), target.color.height()), (texture.width, texture.height));
            target.texture = texture;
        });
    }
    pub fn texture(&self, _ctx: &mut Context) -> Texture {
        with_gpu(|g| g.targets[&self.0].texture)
    }
    pub fn delete(&self, _ctx: &mut Context) {
        with_gpu(|g| {
            if let Some(target) = g.targets.remove(&self.0) {
                if !target.multisampled {
                    g.remove_texture(target.texture.texture);
                }
                if let Some(depth) = target.owned_depth {
                    g.remove_texture(depth.texture);
                }
            }
        });
    }
    pub fn blit_to(&self, _ctx: &mut Context, dest: Self, dim: (u32, u32)) -> bool {
        with_gpu(|g| {
            if self.0 == dest.0 {
                return true;
            }
            let src = &g.targets[&self.0];
            let dst = &g.targets[&dest.0];
            let output = &g.textures[&src.texture.texture];
            output.sampled.set(g.texture_epoch);
            g.textures[&dst.texture.texture].sampled.set(g.texture_epoch);
            if src.multisampled && src.texture.texture == dst.texture.texture {
                // Ending the draw pass completes its inline resolve.
                g.pass = None;
                return true;
            }
            let from = if src.multisampled { &output.texture } else { &src.color }.clone();
            let to = dst.color.clone();
            g.copy(&from, &to, dim);
            true
        })
    }
}

impl Gpu {
    fn copy(&mut self, src: &wgpu::Texture, dst: &wgpu::Texture, dim: (u32, u32)) {
        let size = wgpu::Extent3d {
            width: dim.0.min(src.width()).min(dst.width()),
            height: dim.1.min(src.height()).min(dst.height()),
            depth_or_array_layers: 1,
        };
        self.encoder().copy_texture_to_texture(src.as_image_copy(), dst.as_image_copy(), size);
    }
    pub(crate) fn capture(&mut self, width: u32, height: u32) {
        if let (Some(screen), Some(dst)) = (self.targets.get(&0), self.textures.get(&self.capture_texture)) {
            dst.sampled.set(self.texture_epoch);
            let from = screen.color.clone();
            let to = dst.texture.clone();
            self.copy(&from, &to, (width, height));
        }
    }
    fn screen(&mut self, width: u32, height: u32) {
        if self
            .targets
            .get(&0)
            .is_some_and(|t| t.color.width() == width && t.color.height() == height)
        {
            return;
        }
        self.pass = None;
        if let Some(surface) = self.surface.as_mut() {
            surface.source = None;
        }
        let color = Target::attachment(&self.device, width, height, 1);
        self.targets.insert(0, Target::new(&self.device, color, Texture::empty(), None, false));
    }
    // Macroquad issues a begin/end pair per batch. Keep one native pass open
    // until the attachment changes, an explicit clear arrives, or a copy runs.
    pub(super) fn begin(&mut self, id: usize, action: PassAction) {
        let (color, depth, stencil) = match action {
            PassAction::Nothing if self.pass.as_ref().is_some_and(|p| p.0 == id) => return,
            PassAction::Nothing => (None, None, None),
            PassAction::Clear { color, depth, stencil } => (color, depth, stencil),
        };
        let target = &self.targets[&id];
        if id != 0 {
            self.textures[&target.texture.texture].sampled.set(self.texture_epoch);
        }
        // Adreno can leave the destination black when resolving in a separate
        // empty load-only pass. Resolve while the draw attachment is live.
        // Keep the MSAA samples too: a stream upload can split a chart pass.
        let resolve = target.multisampled.then(|| self.textures[&target.texture.texture].view.clone());
        let view = target.view.clone();
        let z = target.depth.clone();
        let rgba = color.map(|(r, g, b, a)| wgpu::Color {
            r: r.into(),
            g: g.into(),
            b: b.into(),
            a: if target.opaque() { 1.0 } else { a.into() },
        });
        fn ops<T: std::fmt::Debug + Copy>(clear: Option<T>) -> wgpu::Operations<T> {
            wgpu::Operations {
                load: clear.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear),
                store: wgpu::StoreOp::Store,
            }
        }
        let pass = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Phira draw"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: resolve.as_ref(),
                depth_slice: None,
                ops: ops(rgba),
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &z,
                depth_ops: Some(ops(depth)),
                stencil_ops: Some(ops(stencil.map(|n| n as u32))),
            }),
            ..Default::default()
        });
        self.pass = Some((id, pass.forget_lifetime()));
        self.stream.begin_pass();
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
            g.begin(self.target, action);
            let color = &g.targets[&self.target].color;
            (color.width(), color.height())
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
            g.begin(self.target, PassAction::Clear { color, depth, stencil });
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
