use super::*;
use std::ffi::CStr;

type Instance = (ash::Entry, ash::Instance);
type Window = (vk::SurfaceKHR, RawDisplayHandle, RawWindowHandle);

pub(super) fn instance(display: Option<RawDisplayHandle>) -> Instance {
    unsafe {
        let entry = ash::Entry::load().expect("Vulkan loader not available");
        let extensions =
            display.map_or(&[][..], |display| ash_window::enumerate_required_extensions(display).expect("unsupported Vulkan window system"));
        // Use core render passes, classic barriers and fences, including on Android 7.
        let info = vk::ApplicationInfo::default()
            .application_name(CStr::from_bytes_with_nul(b"Phira\0").unwrap())
            .api_version(vk::API_VERSION_1_0);
        let create = vk::InstanceCreateInfo::default()
            .application_info(&info)
            .enabled_extension_names(extensions);
        let instance = entry.create_instance(&create, None).expect("cannot create Vulkan instance");
        (entry, instance)
    }
}

fn select_device(entry: &ash::Entry, instance: &ash::Instance, window: Option<Window>) -> (vk::PhysicalDevice, u32) {
    let surface = window.map(|w| (ash::khr::surface::Instance::new(entry, instance), w.0));
    unsafe {
        instance
            .enumerate_physical_devices()
            .expect("enumerate Vulkan devices")
            .into_iter()
            .filter_map(|physical| {
                if surface.is_some()
                    && !instance
                        .enumerate_device_extension_properties(physical)
                        .ok()?
                        .iter()
                        .any(|p| p.extension_name_as_c_str().ok() == Some(ash::khr::swapchain::NAME))
                {
                    return None;
                }
                let family = instance
                    .get_physical_device_queue_family_properties(physical)
                    .iter()
                    .enumerate()
                    .position(|(i, props)| {
                        props.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                            && surface
                                .as_ref()
                                .is_none_or(|(ext, s)| ext.get_physical_device_surface_support(physical, i as u32, *s).unwrap_or(false))
                    })?;
                let score = match instance.get_physical_device_properties(physical).device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 4,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                    vk::PhysicalDeviceType::CPU => 0,
                    _ => 1,
                };
                Some((score, physical, family as u32))
            })
            .max_by_key(|x| x.0)
            .map(|(_, gpu, family)| (gpu, family))
            .expect("Phira needs a Vulkan graphics queue compatible with the window")
    }
}

fn formats(instance: &ash::Instance, physical: vk::PhysicalDevice) -> (vk::Format, vk::SampleCountFlags) {
    let counts = |format, usage| unsafe {
        instance
            .get_physical_device_image_format_properties(
                physical,
                format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                usage,
                vk::ImageCreateFlags::empty(),
            )
            .map(|p| p.sample_counts)
            .unwrap_or_default()
    };
    let color = counts(vk::Format::R8G8B8A8_UNORM, vk::ImageUsageFlags::COLOR_ATTACHMENT);
    [
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D16_UNORM_S8_UINT,
    ]
    .iter()
    .map(|&format| (format, color & counts(format, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)))
    .filter(|(_, s)| s.contains(vk::SampleCountFlags::TYPE_1))
    .max_by_key(|(f, s)| (s.contains(vk::SampleCountFlags::TYPE_2), s.contains(vk::SampleCountFlags::TYPE_4), *f == vk::Format::D24_UNORM_S8_UINT))
    .expect("Vulkan device has no compatible depth/stencil attachment")
}

fn log_device(properties: &vk::PhysicalDeviceProperties) {
    let name = unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }.to_string_lossy();
    let message = format!("Phira renderer: Vulkan / {} (ash, driver {})", name, properties.driver_version);
    eprintln!("{}", message);
    #[cfg(target_os = "android")]
    unsafe {
        #[link(name = "log")]
        extern "C" {
            fn __android_log_write(priority: i32, tag: *const std::ffi::c_char, text: *const std::ffi::c_char) -> i32;
        }
        let text = std::ffi::CString::new(message).unwrap();
        __android_log_write(4, CStr::from_bytes_with_nul(b"Phira\0").unwrap().as_ptr(), text.as_ptr());
    }
}

impl Gpu {
    pub(super) fn new((entry, instance): Instance, window: Option<Window>, vsync: bool) -> Self {
        let (physical, family) = select_device(&entry, &instance, window);
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        log_device(&properties);
        let (depth_format, samples) = formats(&instance, physical);
        let memory_properties = unsafe { instance.get_physical_device_memory_properties(physical) };
        let limits = properties.limits;
        let families = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.])];
        let mut extensions = Vec::new();
        if window.is_some() {
            extensions.push(ash::khr::swapchain::NAME.as_ptr());
        }
        let storage = ash::khr::storage_buffer_storage_class::NAME;
        let can_use_storage = unsafe { instance.enumerate_device_extension_properties(physical) }
            .is_ok_and(|extensions| extensions.iter().any(|ext| ext.extension_name_as_c_str().ok() == Some(storage)));
        if can_use_storage {
            extensions.push(storage.as_ptr());
        }
        let available = unsafe { instance.get_physical_device_features(physical) };
        let enabled = vk::PhysicalDeviceFeatures::default().robust_buffer_access(available.robust_buffer_access != 0);
        let create = vk::DeviceCreateInfo::default()
            .queue_create_infos(&families)
            .enabled_features(&enabled)
            .enabled_extension_names(&extensions);
        let device = unsafe { instance.create_device(physical, &create, None).expect("cannot create Vulkan device") };
        let queue = unsafe { device.get_device_queue(family, 0) };
        let cache = unsafe {
            device
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                .expect("Vulkan pipeline cache")
        };
        let heap = Rc::new(ImageHeap::new(&device, &instance, physical));
        let frames = (0..FRAMES_IN_FLIGHT).map(|_| Frame::new(&device, family)).collect();
        let mut gpu = Self {
            entry,
            instance,
            physical,
            device,
            can_use_storage,
            queue,
            limits,
            memory_properties,
            depth_format,
            samples,
            cache,
            compiler: None,
            heap,
            frames,
            slot: 0,
            recording: false,
            pass: None,
            passes: HashMap::new(),
            samplers: HashMap::new(),
            #[cfg(target_os = "android")]
            vsync,
            surface: None,
            screen_source: None,
            screen_clear: None,
            next_id: 1,
            shaders: vec![],
            shader_cache: vec![],
            pipelines: vec![],
            handles: vec![],
            targets: HashMap::new(),
            textures: HashMap::new(),
            buffers: HashMap::new(),
            capture_texture: 0,
        };
        if let Some((handle, display, window)) = window {
            gpu.surface = Some(Surface::new(&gpu, handle, vsync, display, window));
        }
        let white = GpuTexture::new(
            &mut gpu,
            TextureParams {
                width: 1,
                height: 1,
                ..Default::default()
            },
            Some(&[255; 4]),
        );
        gpu.textures.insert(0, white);
        gpu
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        if let Some(worker) = self.compiler.take() {
            worker.finish();
        }
        // Destroy all objects before their device and keep the loader alive
        // through vkDestroyInstance. Never submit unfinished work when unwinding.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.frames.clear();
            self.surface = None;
            self.screen_source = None;
            self.targets.clear();
            self.textures.clear();
            self.pipelines.clear();
            self.shaders.clear();
            for (_, pass) in self.passes.drain() {
                self.device.destroy_render_pass(pass, None);
            }
            for (_, sampler) in self.samplers.drain() {
                self.device.destroy_sampler(sampler, None);
            }
            self.device.destroy_pipeline_cache(self.cache, None);
            self.heap.cleanup();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
