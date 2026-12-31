//! WSI is the only part of the renderer that knows the native display orientation.
//! The game and its postprocessing always run in the application's coordinates.
use super::{vk, Gpu, Image, RawDisplayHandle, RawWindowHandle, FRAMES_IN_FLIGHT};
use ash::{khr, prelude::VkResult};
use std::rc::Rc;

mod blit;

type Transform = vk::SurfaceTransformFlagsKHR;

#[cfg(target_os = "android")]
fn android_api_level() -> u32 {
    // android_get_device_api_level is not exported on the oldest supported
    // systems. Read the SDK property once per window, outside the frame loop.
    let mut value = [0; libc::PROP_VALUE_MAX as usize];
    unsafe {
        libc::__system_property_get(b"ro.build.version.sdk\0".as_ptr().cast(), value.as_mut_ptr());
        std::ffi::CStr::from_ptr(value.as_ptr())
            .to_str()
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Config {
    format: vk::SurfaceFormatKHR,
    extent: vk::Extent2D,
    transform: Transform,
    alpha: vk::CompositeAlphaFlagsKHR,
    mode: vk::PresentModeKHR,
    count: u32,
}

impl Config {
    fn choose(
        caps: &vk::SurfaceCapabilitiesKHR,
        formats: &[vk::SurfaceFormatKHR],
        modes: &[vk::PresentModeKHR],
        requested: vk::Extent2D,
        vsync: bool,
    ) -> VkResult<Self> {
        use vk::{CompositeAlphaFlagsKHR as Alpha, Format as F, PresentModeKHR as Mode};
        // Phira's render targets contain display-encoded RGB. Prefer an UNORM
        // swapchain and compensate for fixed-function encoding on sRGB-only WSI.
        let format = formats
            .iter()
            .copied()
            .map(|mut f| {
                if f.format == F::UNDEFINED {
                    f.format = F::R8G8B8A8_UNORM;
                }
                f
            })
            .min_by_key(|f| {
                let priority = match f.format {
                    F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM | F::A8B8G8R8_UNORM_PACK32 => 0,
                    F::R8G8B8A8_SRGB | F::B8G8R8A8_SRGB | F::A8B8G8R8_SRGB_PACK32 => 1,
                    _ => 2,
                };
                (f.color_space != vk::ColorSpaceKHR::SRGB_NONLINEAR, priority)
            })
            .ok_or(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)?;
        let alpha = [Alpha::OPAQUE, Alpha::PRE_MULTIPLIED, Alpha::POST_MULTIPLIED, Alpha::INHERIT]
            .iter()
            .copied()
            .find(|&mode| caps.supported_composite_alpha.contains(mode))
            .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
        let mode = if !vsync && modes.contains(&Mode::MAILBOX) {
            Mode::MAILBOX
        } else if !vsync && modes.contains(&Mode::IMMEDIATE) {
            Mode::IMMEDIATE
        } else {
            Mode::FIFO
        };
        let mut count = caps.min_image_count.max(FRAMES_IN_FLIGHT as u32 + 1);
        if caps.max_image_count != 0 {
            count = count.min(caps.max_image_count);
        }

        let mut extent = if caps.current_extent.width == u32::MAX {
            requested
        } else {
            caps.current_extent
        };
        if extent.width == 0 || extent.height == 0 || caps.max_image_extent.width == 0 || caps.max_image_extent.height == 0 {
            // Minimized windows have no drawable swapchain. Retry on the next frame.
            return Err(vk::Result::NOT_READY);
        }
        // A landscape app on a portrait Android display presents a portrait
        // swapchain. Fold the pre-rotation into the existing fullscreen triangle.
        let transform = caps.current_transform;
        if transform.intersects(
            Transform::ROTATE_90 | Transform::ROTATE_270 | Transform::HORIZONTAL_MIRROR_ROTATE_90 | Transform::HORIZONTAL_MIRROR_ROTATE_270,
        ) {
            std::mem::swap(&mut extent.width, &mut extent.height);
        }
        extent.width = extent.width.clamp(caps.min_image_extent.width, caps.max_image_extent.width);
        extent.height = extent.height.clamp(caps.min_image_extent.height, caps.max_image_extent.height);
        Ok(Self {
            format,
            extent,
            transform,
            alpha,
            mode,
            count,
        })
    }
}

pub(super) struct Surface {
    loader: khr::surface::Instance,
    handle: vk::SurfaceKHR,
    display: RawDisplayHandle,
    window: RawWindowHandle,
    vsync: bool,
    // Gpu temporarily takes Surface on each present. Keep the large dispatch
    // tables and swapchain resources at a stable address across frames.
    chain: Option<Box<Swapchain>>,
    requested: vk::Extent2D,
    out_of_date: bool,
    #[cfg(target_os = "android")]
    android_api: u32,
}

impl Surface {
    pub(super) fn new(g: &Gpu, handle: vk::SurfaceKHR, vsync: bool, display: RawDisplayHandle, window: RawWindowHandle) -> Self {
        Self {
            loader: khr::surface::Instance::new(&g.entry, &g.instance),
            handle,
            display,
            window,
            vsync,
            chain: None,
            requested: vk::Extent2D::default(),
            out_of_date: false,
            #[cfg(target_os = "android")]
            android_api: android_api_level(),
        }
    }

    fn release(&mut self) {
        // Destroy the chain before releasing the native surface. On Android
        // only one VkSurfaceKHR may be attached to an ANativeWindow at a time.
        self.chain = None;
        if self.handle != vk::SurfaceKHR::null() {
            unsafe { self.loader.destroy_surface(self.handle, None) };
            self.handle = vk::SurfaceKHR::null();
        }
    }

    fn configure(&mut self, g: &Gpu, requested: vk::Extent2D) -> VkResult<()> {
        // SAFETY: miniquad keeps both native handles alive until detach_surface.
        unsafe {
            if self.handle == vk::SurfaceKHR::null() {
                self.handle = ash_window::create_surface(&g.entry, &g.instance, self.display, self.window, None)?;
            }
            let caps = self.loader.get_physical_device_surface_capabilities(g.physical, self.handle)?;
            // Older Android versions do not signal a 180-degree landscape
            // change via SUBOPTIMAL_KHR, and the window size stays identical.
            // Let the compositor handle that rotation instead of polling WSI.
            #[cfg(target_os = "android")]
            let caps = if self.android_api < 29 && caps.supported_transforms.contains(Transform::IDENTITY) {
                caps.current_transform(Transform::IDENTITY)
            } else {
                caps
            };
            let formats = self.loader.get_physical_device_surface_formats(g.physical, self.handle)?;
            let modes = self.loader.get_physical_device_surface_present_modes(g.physical, self.handle)?;
            let config = Config::choose(&caps, &formats, &modes, requested, self.vsync)?;
            // Some drivers repeatedly report SUBOPTIMAL for a usable surface.
            // Do not wait for the queue and rebuild unless something changed.
            if self.out_of_date || self.chain.as_ref().is_none_or(|chain| chain.config != config) {
                let old = self.chain.take();
                let previous = old.as_ref().map_or(vk::SwapchainKHR::null(), |chain| chain.handle);
                self.chain = Some(Box::new(Swapchain::new(g, config, self.handle, previous)?));
            }
        }
        self.requested = requested;
        self.out_of_date = false;
        Ok(())
    }

    fn display(&mut self, g: &mut Gpu, requested: vk::Extent2D, source: &Rc<Image>) -> VkResult<()> {
        if self.chain.is_none() || self.out_of_date || self.requested != requested {
            self.configure(g, requested)?;
        }
        let chain = self.chain.as_mut().unwrap();
        // The slot's fence covers the submission that last waited on 'acquire'.
        // The presentation engine's wait completes only when this particular
        // swap image is acquired again, so 'rendered' is indexed by image.
        let slot = g.prepare_frame();
        let acquire = chain.acquire[slot];
        // Bound stalls during lifecycle transitions where WSI supports it.
        let timeout = 100_000_000;
        #[cfg(target_os = "android")]
        let timeout = if self.android_api < 30 { u64::MAX } else { timeout };
        let (index, suboptimal) = unsafe { chain.loader.acquire_next_image(chain.handle, timeout, acquire, vk::Fence::null())? };
        let image = &chain.images[index as usize];
        g.transition(source, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let cmd = g.cmd();
        chain.blit.draw(&g.device, cmd, source, slot, image.framebuffer, chain.config.extent);
        g.submit(acquire, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, image.rendered);
        let swapchains = [chain.handle];
        let waits = [image.rendered];
        let indices = [index];
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices);
        let changed = unsafe { chain.loader.queue_present(g.queue, &info)? };
        if suboptimal || changed {
            self.requested = vk::Extent2D::default();
        }
        Ok(())
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        self.release();
    }
}

impl Gpu {
    pub(super) fn present(&mut self, width: u32, height: u32) {
        self.flush_screen_clear();
        self.end_pass();
        let Some(screen) = self
            .screen_source
            .take()
            .or_else(|| self.targets.get(&0).map(|target| target.color.clone()))
        else {
            self.flush();
            return;
        };
        if width == 0 || height == 0 || screen.width != width || screen.height != height {
            self.flush();
            return;
        }
        let Some(mut surface) = self.surface.take() else {
            self.flush();
            return;
        };
        match surface.display(self, vk::Extent2D { width, height }, &screen) {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => self.flush(),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                surface.out_of_date = true;
                self.flush();
            }
            Err(vk::Result::ERROR_SURFACE_LOST_KHR | vk::Result::ERROR_NATIVE_WINDOW_IN_USE_KHR) => {
                self.finish();
                surface.release();
            }
            Err(err) => panic!("Vulkan presentation failed: {:?}", err),
        }
        self.surface = Some(surface);
    }
}

#[derive(Default)]
struct SwapImage {
    view: vk::ImageView,
    framebuffer: vk::Framebuffer,
    rendered: vk::Semaphore,
}

struct Swapchain {
    device: ash::Device,
    loader: khr::swapchain::Device,
    handle: vk::SwapchainKHR,
    config: Config,
    acquire: [vk::Semaphore; FRAMES_IN_FLIGHT],
    images: Vec<SwapImage>,
    blit: blit::Blit,
}

impl Swapchain {
    unsafe fn new(g: &Gpu, config: Config, surface: vk::SurfaceKHR, old: vk::SwapchainKHR) -> VkResult<Self> {
        let loader = khr::swapchain::Device::new(&g.instance, &g.device);
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(config.count)
            .image_format(config.format.format)
            .image_color_space(config.format.color_space)
            .image_extent(config.extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(config.transform)
            .composite_alpha(config.alpha)
            .present_mode(config.mode)
            .clipped(true)
            .old_swapchain(old);
        let handle = loader.create_swapchain(&info, None)?;
        let mut chain = Self {
            device: g.device.clone(),
            loader,
            handle,
            config,
            acquire: [vk::Semaphore::null(); FRAMES_IN_FLIGHT],
            images: Vec::new(),
            blit: blit::Blit::default(),
        };
        chain.blit.create(&g.device, g.cache, &config)?;
        for semaphore in &mut chain.acquire {
            *semaphore = g.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
        }
        for swap_image in chain.loader.get_swapchain_images(handle)? {
            chain.images.push(SwapImage::default());
            let image = chain.images.last_mut().unwrap();
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            let view_info = vk::ImageViewCreateInfo::default()
                .image(swap_image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(config.format.format)
                .subresource_range(range);
            image.view = g.device.create_image_view(&view_info, None)?;
            let attachments = [image.view];
            let fb_info = vk::FramebufferCreateInfo::default()
                .render_pass(chain.blit.pass)
                .attachments(&attachments)
                .width(config.extent.width)
                .height(config.extent.height)
                .layers(1);
            image.framebuffer = g.device.create_framebuffer(&fb_info, None)?;
            image.rendered = g.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
        }
        Ok(chain)
    }
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        // Only on replacement/detach, never for normal frame pacing. Null
        // handles also allow cleanup after a partially constructed swapchain.
        unsafe {
            let _ = self.device.device_wait_idle();
            for image in &self.images {
                self.device.destroy_framebuffer(image.framebuffer, None);
                self.device.destroy_image_view(image.view, None);
                self.device.destroy_semaphore(image.rendered, None);
            }
            for &semaphore in &self.acquire {
                self.device.destroy_semaphore(semaphore, None);
            }
            self.blit.destroy(&self.device);
            self.loader.destroy_swapchain(self.handle, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choose_rotated_and_resizable_swapchains() {
        use vk::{CompositeAlphaFlagsKHR as Alpha, Format as F, PresentModeKHR as Mode};
        let landscape = vk::Extent2D { width: 2608, height: 1200 };
        let mut caps = vk::SurfaceCapabilitiesKHR::default()
            .current_extent(landscape)
            .current_transform(Transform::ROTATE_90)
            .min_image_extent(vk::Extent2D { width: 1, height: 1 })
            .max_image_extent(vk::Extent2D { width: 4096, height: 4096 })
            .min_image_count(2)
            .max_image_count(2)
            .supported_composite_alpha(Alpha::INHERIT);
        let formats = [
            vk::SurfaceFormatKHR::default().format(F::B8G8R8A8_SRGB),
            vk::SurfaceFormatKHR::default().format(F::R8G8B8A8_UNORM),
        ];
        let choose = |caps: &_, vsync| Config::choose(caps, &formats, &[Mode::FIFO, Mode::MAILBOX], landscape, vsync);
        let rotated = choose(&caps, false).unwrap();
        assert_eq!(rotated.extent, vk::Extent2D { width: 1200, height: 2608 });
        assert_eq!(rotated.format.format, F::R8G8B8A8_UNORM);
        assert_eq!(rotated.alpha, Alpha::INHERIT);
        assert_eq!(rotated.count, 2);
        assert_eq!(rotated.mode, Mode::MAILBOX);

        caps.current_transform = Transform::IDENTITY;
        caps.current_extent = vk::Extent2D {
            width: u32::MAX,
            height: u32::MAX,
        };
        caps.max_image_count = 0;
        let flexible = choose(&caps, true).unwrap();
        assert_eq!(flexible.extent, landscape);
        assert_eq!(flexible.count, FRAMES_IN_FLIGHT as u32 + 1);
        assert_eq!(flexible.mode, Mode::FIFO);
        caps.current_extent = vk::Extent2D::default();
        assert!(matches!(choose(&caps, true), Err(vk::Result::NOT_READY)));
    }
}
