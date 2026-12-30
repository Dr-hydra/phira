use macroquad::{
    texture::{RenderTarget, Texture2D},
    window::get_internal_gl,
};
use miniquad::{Context, RenderPass, Texture, TextureFormat, TextureParams};

/// Optional multisampled chart input and two alternating single-sample effect targets.
pub struct MSRenderTarget {
    dim: (u32, u32),
    multisampled: Option<RenderTarget>,
    output: RenderTarget,
    previous: Option<RenderTarget>,
}

fn effect_target(ctx: &mut Context, dim: (u32, u32)) -> RenderTarget {
    let texture = Texture::new_render_texture(
        ctx,
        TextureParams {
            width: dim.0,
            height: dim.1,
            format: TextureFormat::RGB8,
            ..Default::default()
        },
    );
    RenderTarget {
        texture: Texture2D::from_miniquad_texture(texture),
        render_pass: RenderPass::new(ctx, texture, None),
    }
}

impl MSRenderTarget {
    pub fn new(dim: (u32, u32), samples: u32) -> Self {
        let ctx = unsafe { get_internal_gl() }.quad_context;
        let output = effect_target(ctx, dim);
        let multisampled = (samples > 1).then(|| RenderTarget {
            texture: output.texture,
            render_pass: RenderPass::new_multisampled(ctx, output.texture.raw_miniquad_texture_handle(), samples),
        });
        Self {
            dim,
            multisampled,
            output,
            previous: None,
        }
    }

    pub fn blit(&self) {
        if let Some(input) = self.multisampled {
            let ctx = unsafe { get_internal_gl() }.quad_context;
            input.render_pass.blit_to(ctx, self.output.render_pass, self.dim);
        }
    }

    pub fn swap(&mut self, ctx: &mut Context) {
        let next = self.previous.take().unwrap_or_else(|| {
            // Initialize pixels outside the first effect's viewport as well.
            let target = effect_target(ctx, self.dim);
            self.output.render_pass.blit_to(ctx, target.render_pass, self.dim);
            target
        });
        self.previous = Some(std::mem::replace(&mut self.output, next));
        // The next frame must resolve into the current output without
        // overwriting the other texture's effect history.
        if let Some(input) = &mut self.multisampled {
            input.texture = self.output.texture;
            input.render_pass.set_resolve_texture(ctx, input.texture.raw_miniquad_texture_handle());
        }
    }

    pub fn input(&self) -> RenderTarget {
        self.multisampled.unwrap_or(self.output)
    }

    pub fn output(&self) -> RenderTarget {
        self.output
    }

    pub fn old(&self) -> RenderTarget {
        self.previous.expect("swap must precede reading the previous effect target")
    }
}

impl Drop for MSRenderTarget {
    fn drop(&mut self) {
        // Each regular pass owns its texture. The multisampled pass owns only
        // its private attachments and borrows the current resolve texture.
        let ctx = unsafe { get_internal_gl() }.quad_context;
        for target in [self.multisampled, Some(self.output), self.previous].into_iter().flatten() {
            target.render_pass.delete(ctx);
        }
    }
}
