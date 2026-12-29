use super::*;

// Render targets keep the row order expected by macroquad's screen grabs,
// texture sampling and chart shaders. Only the final presentation flips Y.
const PRESENT: &str = r#"
@group(0) @binding(0) var screen: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i:u32) -> @builtin(position) vec4<f32> {
    let pos = array<vec2<f32>,3>(vec2(-1.,-1.), vec2(3.,-1.),vec2(-1.,3.));
    return vec4(pos[i],0.,1.);
}
@fragment fn fs(@builtin(position) p:vec4<f32>) -> @location(0) vec4<f32>{
    let xy=vec2(i32(p.x),i32(textureDimensions(screen).y)-1-i32(p.y));
    let rgb=textureLoad(screen,xy,0).rgb;
    return vec4(rgb,1.);
}
"#;
pub(super) struct Surface {
    window: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    pub(super) source: Option<wgpu::BindGroup>,
}

impl Surface {
    pub fn new(window: wgpu::Surface<'static>, adapter: &wgpu::Adapter, device: &wgpu::Device, vsync: bool) -> Self {
        let caps = window.get_capabilities(adapter);
        let mut config = window.get_default_config(adapter, 1, 1).expect("incompatible Vulkan surface");
        config.width = 0;
        config.present_mode = if vsync {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::AutoNoVsync
        };
        config.alpha_mode = caps.alpha_modes[0];
        if let Some(format) = caps.formats.iter().find(|f| !f.is_srgb()) {
            config.format = *format;
        }
        // Chart colors are already display encoded. Cancel automatic encoding
        // on surfaces that expose only sRGB swapchain formats.
        let source = if config.format.is_srgb() {
            PRESENT.replace("return vec4(rgb,1.);", "return vec4(select(pow((rgb+0.055)/1.055,vec3(2.4)),rgb/12.92,rgb<=vec3(0.04045)),1.);")
        } else {
            PRESENT.to_owned()
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Phira present"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Phira present"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(config.format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        Self {
            window,
            config,
            pipeline,
            source: None,
        }
    }

    fn acquire(&mut self, device: &wgpu::Device, width: u32, height: u32) -> Option<wgpu::SurfaceTexture> {
        if self.config.width != width || self.config.height != height {
            self.config.width = width;
            self.config.height = height;
            self.source = None;
            self.window.configure(device, &self.config);
        }
        match self.window.get_current_texture() {
            Ok(frame) => Some(frame),
            Err(wgpu::SurfaceError::Timeout) => None,
            Err(wgpu::SurfaceError::OutOfMemory) => panic!("Vulkan surface out of memory"),
            Err(err) => {
                eprintln!("Vulkan surface: {}, reconfiguring", err);
                self.config.width = 0;
                None
            }
        }
    }
}
impl Gpu {
    pub(super) fn present(&mut self, width: u32, height: u32) {
        self.pass = None;
        let (Some(surface), Some(screen)) = (&mut self.surface, self.targets.get(&0)) else {
            self.flush();
            return;
        };
        if width == 0 || height == 0 || screen.color.width() != width || screen.color.height() != height {
            self.flush();
            return;
        }
        let Some(frame) = surface.acquire(&self.device, width, height) else {
            self.flush();
            return;
        };
        if surface.source.is_none() {
            let view = screen.color.create_view(&Default::default());
            surface.source = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Phira screen"),
                layout: &surface.pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                }],
            }));
        }
        let output = frame.texture.create_view(&Default::default());
        let device = &self.device;
        let encoder = self.encoder.get_or_insert_with(|| device.create_command_encoder(&Default::default()));
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Phira present"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&surface.pipeline);
            pass.set_bind_group(0, surface.source.as_ref().unwrap(), &[]);
            pass.draw(0..3, 0..1);
        }
        if frame.suboptimal {
            surface.config.width = 0;
        }
        self.flush();
        frame.present();
    }
}
