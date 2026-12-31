//! Vulkan chart geometry. Preserve the original (layer, texture) sort and
//! insertion order within each batch, including translucent overlapping holds.
use macroquad::{prelude::*, window::InternalGlContext};
use miniquad::{
    Bindings, BlendFactor, BlendState, BlendValue, Buffer, BufferLayout, BufferType, Context, Equation, PassAction, Pipeline, PipelineParams, Shader,
    ShaderMeta, Texture, UniformBlockLayout, UniformDesc, UniformType, VertexAttribute, VertexFormat, VertexStep,
};
use std::{cell::RefCell, mem::size_of};

// Each quad uses a single record instead of four 24-byte vertices + six indices.
// Keep float UVs for fractional atlas rectangles and repeating hold bodies.
#[repr(C)]
#[derive(Clone, Copy)]
struct Instance {
    center: [f32; 2],
    axes: [f32; 4],
    uv: [f32; 4],
    tint: [u8; 4],
}

const CHUNK: usize = 32768;
const INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];
// Sign of each half-axis followed by UV corner. Positive Y is the top of the note.
const CORNERS: [[f32; 4]; 4] = [[-1., 1., 0., 0.], [1., 1., 1., 0.], [1., -1., 1., 1.], [-1., -1., 0., 1.]];

const VERTEX: &str = r#"#version 100
attribute vec4 corner;
attribute vec2 center;
attribute vec4 axes;
attribute vec4 source;
attribute vec4 tint;
uniform mat4 mvp;
varying vec2 uv;
varying vec4 color;
void main() {
    vec2 p = center + axes.xy * corner.x + axes.zw * corner.y;
    gl_Position = mvp * vec4(p, 0.0, 1.0);
    uv = source.xy + source.zw * corner.zw;
    color = tint;
}"#;

const FRAGMENT: &str = r#"#version 100
precision highp float;
varying vec2 uv;
varying vec4 color;
uniform sampler2D atlas;
void main() {
    gl_FragColor = color * texture2D(atlas, uv);
}"#;

// Miniquad owns the pipeline and buffers until the Vulkan device drops. Share
// one set across charts and monitor viewports on the same rendering thread.
thread_local! {
    static RENDERER: RefCell<Option<Renderer>> = const { RefCell::new(None) };
}

struct Renderer {
    pipeline: Pipeline,
    bindings: Bindings,
}

impl Renderer {
    fn new(ctx: &mut Context) -> Self {
        let shader = Shader::new(
            ctx,
            VERTEX,
            FRAGMENT,
            ShaderMeta {
                images: vec!["atlas".into()],
                uniforms: UniformBlockLayout {
                    uniforms: vec![UniformDesc::new("mvp", UniformType::Mat4)],
                },
            },
        )
        .expect("invalid chart note shader");
        let pipeline = Pipeline::with_params(
            ctx,
            &[
                BufferLayout::default(),
                BufferLayout {
                    step_func: VertexStep::PerInstance,
                    ..Default::default()
                },
            ],
            &[
                VertexAttribute::new("corner", VertexFormat::Float4),
                VertexAttribute::with_buffer("center", VertexFormat::Float2, 1),
                VertexAttribute::with_buffer("axes", VertexFormat::Float4, 1),
                VertexAttribute::with_buffer("source", VertexFormat::Float4, 1),
                VertexAttribute::with_buffer("tint", VertexFormat::Byte4, 1),
            ],
            shader,
            PipelineParams {
                color_blend: Some(BlendState::new(
                    Equation::Add,
                    BlendFactor::Value(BlendValue::SourceAlpha),
                    BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
                )),
                ..Default::default()
            },
        );
        let bindings = Bindings {
            vertex_buffers: vec![
                Buffer::immutable(ctx, BufferType::VertexBuffer, &CORNERS),
                Buffer::stream(ctx, BufferType::VertexBuffer, CHUNK * size_of::<Instance>()),
            ],
            index_buffer: Buffer::immutable(ctx, BufferType::IndexBuffer, &INDICES),
            images: vec![Texture::empty()],
        };
        Self { pipeline, bindings }
    }

    fn draw(&mut self, gl: &mut InternalGlContext<'_>, mvp: &Mat4, scissor: Option<(i32, i32, i32, i32)>, instances: &[Instance]) {
        if instances.is_empty() {
            return;
        }
        let ctx = &mut *gl.quad_context;
        // begin_pass defaults viewport and scissor to the full active target.
        let pass = gl.quad_gl.get_active_render_pass();
        ctx.begin_pass(pass, PassAction::Nothing);
        ctx.apply_pipeline(&self.pipeline);
        if let Some((x, y, w, h)) = gl.quad_gl.get_viewport() {
            ctx.apply_viewport(x, y, w, h);
        }
        if let Some((x, y, w, h)) = scissor {
            let height = if let Some(pass) = pass {
                pass.texture(ctx).height as i32
            } else {
                ctx.screen_size().1 as i32
            };
            ctx.apply_scissor_rect(x, height - (y + h), w, h);
        }
        ctx.apply_uniforms(mvp);
        ctx.apply_bindings(&self.bindings);
        for chunk in instances.chunks(CHUNK) {
            // Instance is repr(C), containing ten f32s and four u8s, with
            // no padding. Upload directly from this batch into the frame.
            const { assert!(size_of::<Instance>() == 44) };
            let bytes = unsafe { std::slice::from_raw_parts(chunk.as_ptr().cast::<u8>(), std::mem::size_of_val(chunk)) };
            ctx.draw_with_vertex_stream(0, 6, chunk.len() as i32, 1, bytes);
        }
        ctx.end_render_pass();
    }
}

struct Batch {
    key: (i8, u32),
    texture: Texture2D,
    instances: Vec<Instance>,
    // A non-affine projection needs four independent corners. Store its
    // insertion point so it never moves past another note of the same style.
    projected: Vec<(usize, [Vertex; 4])>,
}

#[derive(Default)]
pub struct NoteBuffer {
    batches: Vec<Batch>,
    last: usize,
}

#[inline]
fn visible(center: Vec2, half_x: Vec2, half_y: Vec2) -> bool {
    let extent = half_x.abs() + half_y.abs();
    center.x.abs() <= 1. + extent.x && center.y.abs() <= 1. + extent.y
}

impl NoteBuffer {
    #[inline]
    fn batch(&mut self, order: i8, texture: Texture2D) -> &mut Batch {
        let key = (order, texture.raw_miniquad_texture_handle().id());
        if self.batches.get(self.last).is_none_or(|b| b.key != key) {
            self.last = self.batches.binary_search_by_key(&key, |b| b.key).unwrap_or_else(|i| {
                self.batches.insert(
                    i,
                    Batch {
                        key,
                        texture,
                        instances: Vec::new(),
                        projected: Vec::new(),
                    },
                );
                i
            });
        }
        &mut self.batches[self.last]
    }

    #[inline]
    pub fn push_rect(&mut self, order: i8, texture: Texture2D, center: Vec2, half_x: Vec2, half_y: Vec2, color: Color) {
        self.push_region(order, texture, center, half_x, half_y, color, Rect::new(0., 0., 1., 1.));
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn push_region(&mut self, order: i8, texture: Texture2D, center: Vec2, half_x: Vec2, half_y: Vec2, color: Color, uv: Rect) {
        if visible(center, half_x, half_y) {
            self.batch(order, texture).instances.push(Instance {
                center: [center.x, center.y],
                axes: [half_x.x, half_x.y, half_y.x, half_y.y],
                uv: [uv.x, uv.y, uv.w, uv.h],
                tint: color.into(),
            });
        }
    }

    pub fn push(&mut self, order: i8, texture: Texture2D, vertices: [Vertex; 4]) {
        let batch = self.batch(order, texture);
        batch.projected.push((batch.instances.len(), vertices));
    }

    pub fn draw_all(&mut self, model: Mat4, scissor: Option<(i32, i32, i32, i32)>) {
        let mut gl = unsafe { get_internal_gl() };
        gl.flush();
        gl.quad_gl.draw_mode(DrawMode::Triangles);
        // A resource pack has only a few styles. Discard unused texture handles
        // but reuse each active batch's high-water capacity from the last frame.
        self.batches.retain(|b| !b.instances.is_empty() || !b.projected.is_empty());
        if self.batches.is_empty() {
            return;
        }
        let mvp = gl.quad_gl.get_projection_matrix() * model;
        RENDERER.with_borrow_mut(|slot| {
            let renderer = slot.get_or_insert_with(|| Renderer::new(gl.quad_context));
            for batch in &mut self.batches {
                renderer.bindings.images[0] = batch.texture.raw_miniquad_texture_handle();
                let mut start = 0;
                for (end, vertices) in batch.projected.drain(..) {
                    renderer.draw(&mut gl, &mvp, scissor, &batch.instances[start..end]);
                    gl.quad_gl.texture(Some(batch.texture));
                    gl.quad_gl.geometry(&vertices, &INDICES);
                    gl.flush();
                    start = end;
                }
                renderer.draw(&mut gl, &mvp, scissor, &batch.instances[start..]);
                batch.instances.clear();
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_batch_preserves_layer_order_clipping_and_repeating_uv() {
        assert_eq!(size_of::<Instance>(), 44);
        let texture = Texture2D::from_miniquad_texture(Texture::empty());
        let mut buffer = NoteBuffer::default();
        let x = vec2(0.125, 0.125);
        let y = vec2(-0.25, 0.25);
        buffer.push_rect(3, texture, Vec2::ZERO, x, y, WHITE);
        buffer.push_region(0, texture, vec2(-1.375, 0.), x, y, Color::new(1., 0., 0.5, 0.25), Rect::new(0.1, 0.2, 0.4, 5.));
        buffer.push_rect(0, texture, vec2(1.376, 0.), x, y, WHITE);
        buffer.push(0, texture, [Vertex::default(); 4]);
        buffer.push_rect(0, texture, Vec2::ZERO, x, y, WHITE);

        assert_eq!(buffer.batches.len(), 2);
        assert_eq!(buffer.batches[1].key.0, 3);
        let batch = &buffer.batches[0];
        assert_eq!(batch.key.0, 0);
        assert_eq!(batch.instances.len(), 2);
        assert_eq!(batch.projected[0].0, 1);
        assert_eq!(batch.instances[0].tint, [255, 0, 127, 63]);
        assert_eq!(batch.instances[0].uv, [0.1, 0.2, 0.4, 5.]);
        assert_eq!(batch.instances[1].uv, [0., 0., 1., 1.]);
        assert_eq!(batch.instances[1].axes, [0.125, 0.125, -0.25, 0.25]);
    }
}
