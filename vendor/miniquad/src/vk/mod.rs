//! Native Vulkan implementation of miniquad's immediate graphics API.
//! Each window thread owns a device. Copyable texture / buffer handles can thus
//! be used from the legacy context-free methods without global raw pointers.
use crate::Context;
use pipeline::PipelineState;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use shader::Program;
use std::{cell::RefCell, collections::HashMap};
use texture::GpuTexture;

include!("../graphics_types.rs");
mod draw;
mod pipeline;
mod shader;
mod surface;
mod target;
mod texture;
pub use draw::Buffer;
use draw::Stream;
use surface::Surface;
use target::Target;
pub use texture::{FilterMode, Texture, TextureAccess, TextureFormat, TextureParams, TextureWrap};

pub const ALPHA_CHANNEL: &str = "r";
pub fn max_texture_size() -> u32 {
    with_gpu(|g| g.device.limits().max_texture_dimension_2d)
}

thread_local! {
    static GPU: RefCell<Option<Gpu>> = const { RefCell::new(None) };
}
pub(crate) fn with_gpu<R>(f: impl FnOnce(&mut Gpu) -> R) -> R {
    GPU.with(|slot| f(slot.borrow_mut().as_mut().expect("no Vulkan context on this thread")))
}

pub(crate) struct Gpu {
    // End a pending render pass before dropping the encoder.
    pass: Option<(usize, wgpu::RenderPass<'static>)>,
    encoder: Option<wgpu::CommandEncoder>,
    stream: Stream,
    #[cfg(target_os = "android")]
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    #[cfg(target_os = "android")]
    vsync: bool,
    surface: Option<Surface>,
    next_id: u32,
    shaders: Vec<Program>,
    pipelines: Vec<PipelineState>,
    targets: HashMap<usize, Target>,
    textures: HashMap<u32, GpuTexture>,
    // Nonzero token identifying reads and writes still pending in the current encoder.
    texture_epoch: u64,
    buffers: HashMap<u32, Vec<u8>>,
    mipmap_pipeline: Option<wgpu::RenderPipeline>,
    pub(crate) capture_texture: u32,
}

impl Gpu {
    fn new(instance: wgpu::Instance, surface: Option<wgpu::Surface<'static>>, vsync: bool) -> Self {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface.as_ref(),
            force_fallback_adapter: false,
        }))
        .expect("Phira Vulkan needs a Vulkan-capable driver with presentation support");
        let info = adapter.get_info();
        let message = format!("Phira renderer: {:?} / {} ({})", info.backend, info.name, info.driver);
        eprintln!("{}", message);
        #[cfg(target_os = "android")]
        unsafe {
            #[link(name = "log")]
            extern "C" {
                fn __android_log_write(priority: i32, tag: *const std::ffi::c_char, text: *const std::ffi::c_char) -> i32;
            }
            let text = std::ffi::CString::new(message).unwrap();
            __android_log_write(4, b"Phira\0".as_ptr().cast(), text.as_ptr());
        }
        let features = adapter.features() & wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        let limits = wgpu::Limits::downlevel_defaults()
            .using_resolution(adapter.limits())
            .using_alignment(adapter.limits());
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Phira Vulkan"),
            required_features: features,
            required_limits: limits,
            ..Default::default()
        }))
        .expect("cannot create Vulkan device");
        let surface = surface.map(|s| Surface::new(s, &adapter, &device, vsync));
        let mut textures = HashMap::new();
        textures.insert(
            0,
            GpuTexture::new(
                &device,
                &queue,
                TextureParams {
                    width: 1,
                    height: 1,
                    ..Default::default()
                },
                Some(&[255; 4]),
            ),
        );
        Self {
            pass: None,
            encoder: None,
            stream: Stream::new(&device, 1024 * 1024),
            #[cfg(target_os = "android")]
            instance,
            adapter,
            device,
            queue,
            #[cfg(target_os = "android")]
            vsync,
            surface,
            next_id: 1,
            shaders: vec![],
            pipelines: vec![],
            targets: HashMap::new(),
            textures,
            texture_epoch: 1,
            buffers: HashMap::new(),
            mipmap_pipeline: None,
            capture_texture: 0,
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        self.pass = None;
        let device = &self.device;
        self.encoder.get_or_insert_with(|| device.create_command_encoder(&Default::default()))
    }

    pub(crate) fn finish(&mut self) {
        self.flush();
        let _ = self.device.poll(wgpu::PollType::Wait);
    }

    pub(crate) fn flush(&mut self) {
        self.pass = None;
        if let Some(encoder) = self.encoder.take() {
            self.stream.upload(&self.queue);
            self.queue.submit([encoder.finish()]);
            self.texture_epoch += 1;
        }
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
    /// The caller keeps the native handles alive until detach_surface.
    pub(crate) unsafe fn new_vulkan(display: RawDisplayHandle, window: RawWindowHandle, vsync: bool) -> Self {
        let instance = Self::instance();
        let surface = Self::surface(&instance, display, window);
        Self::init(Gpu::new(instance, Some(surface), vsync))
    }
    fn instance() -> wgpu::Instance {
        wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        })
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
    unsafe fn surface(instance: &wgpu::Instance, display: RawDisplayHandle, window: RawWindowHandle) -> wgpu::Surface<'static> {
        instance
            .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: display,
                raw_window_handle: window,
            })
            .expect("cannot create Vulkan surface")
    }
    #[cfg(target_os = "android")]
    pub(crate) unsafe fn attach_surface(&mut self, display: RawDisplayHandle, window: RawWindowHandle) {
        with_gpu(|g| {
            let surface = Self::surface(&g.instance, display, window);
            g.surface = Some(Surface::new(surface, &g.adapter, &g.device, g.vsync));
        })
    }
    pub(crate) fn detach_surface(&mut self) {
        with_gpu(|g| {
            g.flush();
            let _ = g.device.poll(wgpu::PollType::Wait);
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

impl Shader {
    pub fn new(_ctx: &mut Context, vertex: &str, fragment: &str, meta: ShaderMeta) -> Result<Self, ShaderError> {
        with_gpu(|g| {
            let program = Program::new(&g.device, vertex, fragment, meta)?;
            g.shaders.push(program);
            Ok(Shader(g.shaders.len() - 1))
        })
    }
}
impl Pipeline {
    pub fn new(ctx: &mut Context, buffers: &[BufferLayout], attrs: &[VertexAttribute], shader: Shader) -> Self {
        Self::with_params(ctx, buffers, attrs, shader, PipelineParams::default())
    }
    pub fn with_params(_ctx: &mut Context, buffers: &[BufferLayout], attrs: &[VertexAttribute], shader: Shader, params: PipelineParams) -> Self {
        with_gpu(|g| {
            let state = PipelineState::new(&g.device, shader, &g.shaders[shader.0], buffers, attrs, params);
            g.pipelines.push(state);
            Pipeline(g.pipelines.len() - 1)
        })
    }
    pub fn set_blend(&self, _ctx: &mut Context, blend: Option<BlendState>) {
        with_gpu(|g| g.pipelines[self.0].params.color_blend = blend);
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
