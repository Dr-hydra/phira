//! Direct Vulkan implementation of miniquad's immediate graphics API.
//! One context owns a graphics/present queue on the window thread. Resources
//! referenced by queued commands are retired only after their last fence.
use crate::Context;
use ash::vk;
use frame::{Frame, FRAMES_IN_FLIGHT};
use memory::{Image, ImageHeap};
use pipeline::PipelineState;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use shader::Program;
use std::{cell::RefCell, collections::HashMap, rc::Rc};
use texture::GpuTexture;

include!("../graphics_types.rs");
mod bindings;
mod device;
mod draw;
mod frame;
mod memory;
mod pipeline;
mod shader;
mod surface;
mod target;
mod texture;
pub use draw::Buffer;
use surface::Surface;
pub use target::prepare_opaque_material;
use target::{PassKey, Target};
pub use texture::{FilterMode, Texture, TextureAccess, TextureFormat, TextureParams, TextureWrap};

pub const ALPHA_CHANNEL: &str = "r";
pub fn max_texture_size() -> u32 {
    with_gpu(|g| g.limits.max_image_dimension2_d)
}

thread_local! {
    static GPU: RefCell<Option<Gpu>> = const { RefCell::new(None) };
}
pub(crate) fn with_gpu<R>(f: impl FnOnce(&mut Gpu) -> R) -> R {
    GPU.with(|slot| f(slot.borrow_mut().as_mut().expect("no Vulkan context on this thread")))
}

pub(crate) struct Gpu {
    entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    can_use_storage: bool,
    queue: vk::Queue,
    limits: vk::PhysicalDeviceLimits,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    heap: Rc<ImageHeap>,
    depth_format: vk::Format,
    samples: vk::SampleCountFlags,
    cache: vk::PipelineCache,
    compiler: Option<pipeline::Compiler>,
    #[cfg(target_os = "android")]
    vsync: bool,
    surface: Option<Surface>,
    screen_source: Option<Rc<Image>>,
    screen_clear: Option<(f32, f32, f32, f32)>,
    frames: Vec<Frame>,
    slot: usize,
    recording: bool,
    pass: Option<target::ActivePass>,
    passes: HashMap<PassKey, vk::RenderPass>,
    samplers: HashMap<(TextureWrap, FilterMode), vk::Sampler>,
    next_id: u32,
    shaders: Vec<Program>,
    shader_cache: Vec<ShaderSource>,
    pipelines: Vec<PipelineState>,
    handles: Vec<(usize, PipelineParams)>,
    targets: HashMap<usize, Target>,
    textures: HashMap<u32, GpuTexture>,
    buffers: HashMap<u32, Vec<u8>>,
    pub(crate) capture_texture: u32,
}

impl Gpu {
    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }
}

#[derive(Clone, Copy, Default)]
struct Rect(i32, i32, i32, i32);

pub struct GraphicsContext {
    pub(crate) display: Option<*mut dyn crate::NativeDisplay>,
    features: Features,
    target: usize,
    pipeline: Option<Pipeline>,
    bindings: Option<Bindings>,
    uniforms: Vec<u8>,
    viewport: Rect,
    scissor: Rect,
}

// On Windows the Vulkan driver must release its device before the OS
// starts tearing down thread-local state. WindowPayload drops the event
// handler (and its graphics resources) before dropping this context.
#[cfg(windows)]
impl Drop for GraphicsContext {
    fn drop(&mut self) {
        let _ = GPU.try_with(|slot| drop(slot.take()));
    }
}

impl GraphicsContext {
    /// The window must stay alive until detach_surface.
    pub(crate) unsafe fn new_vulkan(display: RawDisplayHandle, window: RawWindowHandle, vsync: bool) -> Self {
        let vk = device::instance(Some(display));
        let handle = ash_window::create_surface(&vk.0, &vk.1, display, window, None).expect("cannot create Vulkan surface");
        Self::init(Gpu::new(vk, Some((handle, display, window)), vsync))
    }
    #[cfg(test)]
    fn instance() -> (ash::Entry, ash::Instance) {
        device::instance(None)
    }
    fn init(gpu: Gpu) -> Self {
        GPU.with(|slot| *slot.borrow_mut() = Some(gpu));
        Self {
            display: None,
            features: Features {
                instancing: true,
                alpha_texture: false,
            },
            target: 0,
            pipeline: None,
            bindings: None,
            uniforms: vec![],
            viewport: Rect::default(),
            scissor: Rect::default(),
        }
    }
    #[cfg(target_os = "android")]
    pub(crate) unsafe fn attach_surface(&mut self, display: RawDisplayHandle, window: RawWindowHandle) {
        with_gpu(|g| {
            let handle = ash_window::create_surface(&g.entry, &g.instance, display, window, None).expect("cannot recreate Vulkan surface");
            g.surface = Some(Surface::new(g, handle, g.vsync, display, window));
        })
    }
    pub(crate) fn detach_surface(&mut self) {
        with_gpu(|g| {
            g.finish();
            g.surface = None;
        });
    }
    pub(crate) fn present(&mut self, width: u32, height: u32) {
        with_gpu(|g| g.present(width, height));
    }
    pub fn features(&self) -> &Features {
        &self.features
    }
    pub fn commit_frame(&mut self) {
        self.bindings = None;
        self.pipeline = None;
    }
}

// Macroquad rebuilds logical handles on every chart load. Reuse immutable
// modules by exact source and binding order. Keep only recent source text.
struct ShaderSource {
    vertex: Box<str>,
    fragment: Box<str>,
    meta: ShaderMeta,
    storage: bool,
    effect: bool,
    shader: Shader,
}

impl Shader {
    pub fn new(_ctx: &mut Context, vertex: &str, fragment: &str, meta: ShaderMeta) -> Result<Self, ShaderError> {
        let effect = target::preparing_effect();
        with_gpu(|g| {
            if let Some(index) = g.shader_cache.iter().position(|s| {
                s.storage == g.can_use_storage
                    && s.effect == effect
                    && s.vertex.as_ref() == vertex
                    && s.fragment.as_ref() == fragment
                    && s.meta == meta
            }) {
                let hit = g.shader_cache.remove(index);
                let shader = hit.shader;
                g.shader_cache.push(hit);
                return Ok(shader);
            }
            let program = Program::new(&g.device, vertex, fragment, meta.clone(), g.can_use_storage, effect)?;
            let limits = &g.limits;
            if program.uniform_size() > limits.max_uniform_buffer_range as usize
                || program.images.len()
                    > limits
                        .max_per_stage_descriptor_samplers
                        .min(limits.max_per_stage_descriptor_sampled_images) as usize
            {
                return Err(ShaderError::LinkError("Material exceeds Vulkan uniform or sampler limits".into()));
            }
            let shader = Shader(g.shaders.len());
            g.shaders.push(program);
            if g.shader_cache.len() == 32 {
                let evicted = g.shader_cache.remove(0);
                // Logical handles can outlive a cache entry. Keep their base
                // program and retire only optional timed pipelines and IR.
                if evicted.effect {
                    g.shaders[evicted.shader.0].timeline = None;
                    for i in 0..g.pipelines.len() {
                        if g.pipelines[i].shader.0 == evicted.shader.0 {
                            let variants = g.pipelines[i].evict_variants();
                            g.retire_variants(variants);
                        }
                    }
                }
            }
            g.shader_cache.push(ShaderSource {
                vertex: vertex.into(),
                fragment: fragment.into(),
                meta,
                storage: g.can_use_storage,
                effect,
                shader,
            });
            Ok(shader)
        })
    }
}
impl Pipeline {
    pub fn new(ctx: &mut Context, buffers: &[BufferLayout], attrs: &[VertexAttribute], shader: Shader) -> Self {
        Self::with_params(ctx, buffers, attrs, shader, PipelineParams::default())
    }
    pub fn with_params(_ctx: &mut Context, buffers: &[BufferLayout], attrs: &[VertexAttribute], shader: Shader, params: PipelineParams) -> Self {
        with_gpu(|g| {
            // Logical handles can mutate their blend mode independently.
            // Only their shader, vertex layout and native variants are shared.
            let native = g.pipelines.iter().rposition(|p| p.matches(shader, buffers, attrs)).unwrap_or_else(|| {
                let state = PipelineState::new(&g.device, shader, &g.shaders[shader.0], buffers, attrs, &g.memory_properties);
                g.pipelines.push(state);
                g.pipelines.len() - 1
            });
            g.handles.push((native, params));
            Pipeline(g.handles.len() - 1)
        })
    }
    pub fn set_blend(&self, _ctx: &mut Context, blend: Option<BlendState>) {
        with_gpu(|g| g.handles[self.0].1.color_blend = blend);
    }
}

// Timestamp queries are optional in miniquad's telemetry interface.
#[derive(Default, Clone, Copy)]
pub struct ElapsedQuery;
impl ElapsedQuery {
    pub fn new() -> Self {
        Self
    }
    pub fn is_supported() -> bool {
        false
    }
    pub fn begin_query(&mut self) {}
    pub fn end_query(&mut self) {}
    pub fn is_available(&self) -> bool {
        false
    }
    pub fn get_result(&self) -> u64 {
        0
    }
    pub fn delete(&mut self) {}
}
