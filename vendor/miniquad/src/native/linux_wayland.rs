#![allow(dead_code)]

mod libwayland_client;

mod decorations;
mod extensions;
mod shm;

use libwayland_client::*;
use raw_window_handle::{WaylandDisplayHandle, WaylandWindowHandle};
use std::ptr::NonNull;

use crate::{event::EventHandler, native::NativeDisplayData, Context, GraphicsContext};

pub(crate) struct WaylandDisplay {
    client: LibWaylandClient,
    compositor: *mut wl_compositor,
    subcompositor: *mut wl_subcompositor,
    xdg_toplevel: *mut extensions::xdg_shell::xdg_toplevel,
    xdg_wm_base: *mut extensions::xdg_shell::xdg_wm_base,
    surface: *mut wl_surface,
    decoration_manager: *mut extensions::xdg_decoration::zxdg_decoration_manager_v1,
    viewporter: *mut extensions::viewporter::wp_viewporter,
    shm: *mut wl_shm,
    seat: *mut wl_seat,

    configured: bool,
    pointer: *mut wl_pointer,
    keyboard: *mut wl_keyboard,
    focused_window: *mut wl_surface,
    //xkb_state: xkb::XkbState,
    decorations: Option<decorations::Decorations>,
    closed: bool,

    data: NativeDisplayData,
}

impl crate::native::NativeDisplay for WaylandDisplay {
    fn screen_size(&self) -> (f32, f32) {
        (self.data.screen_width as _, self.data.screen_height as _)
    }
    fn dpi_scale(&self) -> f32 {
        self.data.dpi_scale
    }
    fn high_dpi(&self) -> bool {
        self.data.high_dpi
    }
    fn order_quit(&mut self) {
        self.data.quit_ordered = true;
    }
    fn request_quit(&mut self) {
        self.data.quit_requested = true;
    }
    fn cancel_quit(&mut self) {
        self.data.quit_requested = false;
    }

    fn set_cursor_grab(&mut self, _grab: bool) {}
    fn show_mouse(&mut self, _shown: bool) {}
    fn set_mouse_cursor(&mut self, _cursor_icon: crate::CursorIcon) {}
    fn set_window_size(&mut self, _new_width: u32, _new_height: u32) {}
    fn set_fullscreen(&mut self, _fullscreen: bool) {}
    fn clipboard_get(&mut self) -> Option<String> {
        None
    }
    fn clipboard_set(&mut self, _data: &str) {}
    fn as_any(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// A thing to pass around within *void pointer of wayland's event handler
struct WaylandPayload {
    display: WaylandDisplay,
    context: Option<GraphicsContext>,
    event_handler: Option<Box<dyn EventHandler>>,
}

impl WaylandPayload {
    pub fn context(&mut self) -> (&mut Context, &mut Option<Box<dyn EventHandler>>) {
        (self.context.as_mut().unwrap().with_display(&mut self.display), &mut self.event_handler)
    }
}

#[macro_export]
macro_rules! wl_request_constructor {
    ($libwayland:expr, $instance:expr, $request_name:expr, $interface:expr) => {
        wl_request_constructor!($libwayland, $instance, $request_name, $interface, ())
    };

    ($libwayland:expr, $instance:expr, $request_name:expr, $interface:expr, $($arg:expr),*) => {{
        let id: *mut wl_proxy;

        id = ($libwayland.wl_proxy_marshal_constructor)(
            $instance as _,
            $request_name,
            $interface as _,
            std::ptr::null_mut::<std::ffi::c_void>(),
            $($arg,)*
        );

        id as *mut _
    }};
}

#[macro_export]
macro_rules! wl_request {
    ($libwayland:expr, $instance:expr, $request_name:expr) => {
        wl_request!($libwayland, $instance, $request_name, ())
    };

    ($libwayland:expr, $instance:expr, $request_name:expr, $($arg:expr),*) => {{
        ($libwayland.wl_proxy_marshal)(
            $instance as _,
            $request_name,
            $($arg,)*
        )
    }};
}

static mut SEAT_LISTENER: wl_seat_listener = wl_seat_listener {
    capabilities: Some(seat_handle_capabilities),
    name: Some(seat_handle_name),
};

unsafe extern "C" fn seat_handle_capabilities(_data: *mut std::ffi::c_void, _seat: *mut wl_seat, _caps: wl_seat_capability) {}

extern "C" fn seat_handle_name(_data: *mut std::ffi::c_void, _seat: *mut wl_seat, _name: *const ::std::os::raw::c_char) {}

unsafe extern "C" fn registry_add_object(
    data: *mut std::ffi::c_void,
    registry: *mut wl_registry,
    name: u32,
    interface: *const ::std::os::raw::c_char,
    version: u32,
) {
    let payload: &mut WaylandPayload = &mut *(data as *mut _);
    let display = &mut payload.display;

    let interface = std::ffi::CStr::from_ptr(interface).to_str().unwrap();
    match interface {
        "wl_compositor" => {
            display.compositor = display.client.wl_registry_bind(registry, name, display.client.wl_compositor_interface, 1) as _;
        }
        "wl_subcompositor" => {
            display.subcompositor = display
                .client
                .wl_registry_bind(registry, name, display.client.wl_subcompositor_interface, 1) as _;
        }
        "xdg_wm_base" => {
            display.xdg_wm_base = display
                .client
                .wl_registry_bind(registry, name, &extensions::xdg_shell::xdg_wm_base_interface, 1) as _;
        }
        "zxdg_decoration_manager" => {
            display.decoration_manager =
                display
                    .client
                    .wl_registry_bind(registry, name, &extensions::xdg_decoration::zxdg_decoration_manager_v1_interface, 1) as _;
        }
        "wp_viewporter" => {
            display.viewporter = display
                .client
                .wl_registry_bind(registry, name, &extensions::viewporter::wp_viewporter_interface, 1) as _;
        }
        "wl_shm" => {
            display.shm = display.client.wl_registry_bind(registry, name, display.client.wl_shm_interface, 1) as _;
        }
        "wl_seat" => {
            let seat_version = 4.min(version);
            display.seat = display
                .client
                .wl_registry_bind(registry, name, display.client.wl_seat_interface, seat_version) as _;
            (display.client.wl_proxy_add_listener)(display.seat as _, &SEAT_LISTENER as *const _ as _, data);
        }

        _ => {}
    }
}

unsafe extern "C" fn registry_remove_object(_data: *mut std::ffi::c_void, _registry: *mut wl_registry, _name: u32) {}

unsafe extern "C" fn wm_base_ping(data: *mut std::ffi::c_void, base: *mut extensions::xdg_shell::xdg_wm_base, serial: u32) {
    let payload = &mut *(data as *mut WaylandPayload);
    wl_request!(payload.display.client, base, extensions::xdg_shell::xdg_wm_base::pong, serial);
}

unsafe extern "C" fn xdg_surface_handle_configure(data: *mut std::ffi::c_void, xdg_surface: *mut extensions::xdg_shell::xdg_surface, serial: u32) {
    assert!(!data.is_null());
    let payload: &mut WaylandPayload = &mut *(data as *mut _);

    wl_request!(payload.display.client, xdg_surface, extensions::xdg_shell::xdg_surface::ack_configure, serial);
    payload.display.configured = true;
}

unsafe extern "C" fn xdg_toplevel_handle_close(data: *mut std::ffi::c_void, _xdg_toplevel: *mut extensions::xdg_shell::xdg_toplevel) {
    assert!(!data.is_null());
    let payload: &mut WaylandPayload = &mut *(data as *mut _);

    payload.display.closed = true;
}

unsafe extern "C" fn xdg_toplevel_handle_configure(
    data: *mut std::ffi::c_void,
    _toplevel: *mut extensions::xdg_shell::xdg_toplevel,
    width: i32,
    height: i32,
    _states: *mut wl_array,
) -> () {
    assert!(!data.is_null());
    let payload: &mut WaylandPayload = &mut *(data as *mut _);
    let display = &mut payload.display;

    // A zero dimension in xdg_toplevel.configure lets the client pick its size.
    if width <= 0 || height <= 0 {
        return;
    }
    let (width, height) = if let Some(ref decorations) = display.decorations {
        let content_width = width - decorations::Decorations::WIDTH * 2;
        let content_height = height - decorations::Decorations::BAR_HEIGHT - decorations::Decorations::WIDTH;
        if content_width <= 0 || content_height <= 0 {
            return;
        }
        decorations.resize(&mut display.client, width, height);
        (content_width, content_height)
    } else {
        (width, height)
    };
    display.data.screen_width = width;
    display.data.screen_height = height;
    // A compositor may configure the window before the Vulkan device exists.
    if let (Some(context), Some(handler)) = (&mut payload.context, &mut payload.event_handler) {
        handler.resize_event(context.with_display(display), width as _, height as _);
    }
}

pub fn run<F>(conf: &crate::conf::Conf, f: &mut Option<F>) -> Option<()>
where
    F: 'static + FnOnce(&mut Context) -> Box<dyn EventHandler>,
{
    unsafe {
        let client = LibWaylandClient::try_load()?;

        let wdisplay = (client.wl_display_connect)(std::ptr::null_mut());
        if wdisplay.is_null() {
            println!("Failed to connect to Wayland payload.display.");
            return None;
        }

        let registry: *mut wl_proxy = wl_request_constructor!(client, wdisplay, WL_DISPLAY_GET_REGISTRY, client.wl_registry_interface);
        assert!(!registry.is_null());

        let registry_listener = wl_registry_listener {
            global: Some(registry_add_object),
            global_remove: Some(registry_remove_object),
        };

        let display = WaylandDisplay {
            client,
            compositor: std::ptr::null_mut(),
            subcompositor: std::ptr::null_mut(),
            xdg_toplevel: std::ptr::null_mut(),
            xdg_wm_base: std::ptr::null_mut(),
            surface: std::ptr::null_mut(),
            decoration_manager: std::ptr::null_mut(),
            viewporter: std::ptr::null_mut(),
            shm: std::ptr::null_mut(),
            seat: std::ptr::null_mut(),
            configured: false,
            pointer: std::ptr::null_mut(),
            keyboard: std::ptr::null_mut(),
            focused_window: std::ptr::null_mut(),
            //xkb_state: xkb::XkbState::new(),
            decorations: None,
            closed: false,
            data: NativeDisplayData {
                screen_width: conf.window_width.max(1),
                screen_height: conf.window_height.max(1),
                ..Default::default()
            },
        };
        let mut payload = WaylandPayload {
            display,
            context: None,
            event_handler: None,
        };
        (payload.display.client.wl_proxy_add_listener)(registry, &registry_listener as *const _ as _, &mut payload as *mut _ as _);
        if (payload.display.client.wl_display_roundtrip)(wdisplay) < 0
            || payload.display.compositor.is_null()
            || payload.display.xdg_wm_base.is_null()
        {
            (payload.display.client.wl_display_disconnect)(wdisplay);
            return None;
        }
        let wm_listener = extensions::xdg_shell::xdg_wm_base_listener { ping: Some(wm_base_ping) };
        (payload.display.client.wl_proxy_add_listener)(payload.display.xdg_wm_base as _, &wm_listener as *const _ as _, &mut payload as *mut _ as _);

        payload.display.surface = wl_request_constructor!(
            payload.display.client,
            payload.display.compositor,
            WL_COMPOSITOR_CREATE_SURFACE,
            payload.display.client.wl_surface_interface
        );
        assert!(payload.display.surface.is_null() == false);

        let xdg_surface: *mut extensions::xdg_shell::xdg_surface = wl_request_constructor!(
            payload.display.client,
            payload.display.xdg_wm_base,
            extensions::xdg_shell::xdg_wm_base::get_xdg_surface,
            &extensions::xdg_shell::xdg_surface_interface,
            payload.display.surface
        );
        assert!(xdg_surface.is_null() == false);

        let xdg_surface_listener = extensions::xdg_shell::xdg_surface_listener {
            configure: Some(xdg_surface_handle_configure),
        };

        (payload.display.client.wl_proxy_add_listener)(xdg_surface as _, &xdg_surface_listener as *const _ as _, &mut payload as *mut _ as _);

        payload.display.xdg_toplevel = wl_request_constructor!(
            payload.display.client,
            xdg_surface,
            extensions::xdg_shell::xdg_surface::get_toplevel,
            &extensions::xdg_shell::xdg_toplevel_interface
        );
        assert!(payload.display.xdg_toplevel.is_null() == false);

        let xdg_toplevel_listener = extensions::xdg_shell::xdg_toplevel_listener {
            configure: Some(xdg_toplevel_handle_configure),
            close: Some(xdg_toplevel_handle_close),
        };

        (payload.display.client.wl_proxy_add_listener)(
            payload.display.xdg_toplevel as _,
            &xdg_toplevel_listener as *const _ as _,
            &mut payload as *mut _ as _,
        );

        if !payload.display.decoration_manager.is_null() {
            let server_decoration: *mut extensions::xdg_decoration::zxdg_toplevel_decoration_v1 = wl_request_constructor!(
                payload.display.client,
                payload.display.decoration_manager,
                extensions::xdg_decoration::zxdg_decoration_manager_v1::get_toplevel_decoration,
                &extensions::xdg_decoration::zxdg_toplevel_decoration_v1_interface,
                payload.display.xdg_toplevel
            );
            assert!(server_decoration.is_null() == false);

            wl_request!(
                payload.display.client,
                server_decoration,
                extensions::xdg_decoration::zxdg_toplevel_decoration_v1::set_mode,
                extensions::xdg_decoration::ZXDG_TOPLEVEL_DECORATION_V1_MODE_SERVER_SIDE
            );
        } else if !payload.display.subcompositor.is_null() && !payload.display.viewporter.is_null() && !payload.display.shm.is_null() {
            payload.display.decorations = Some(decorations::Decorations::new(&mut payload.display, conf.window_width, conf.window_height));
        }

        wl_request!(payload.display.client, payload.display.surface, WL_SURFACE_COMMIT);
        // The first swapchain buffer may only be attached after ack_configure.
        while !payload.display.configured {
            if (payload.display.client.wl_display_dispatch)(wdisplay) < 0 || payload.display.closed {
                (payload.display.client.wl_display_disconnect)(wdisplay);
                return None;
            }
        }

        let display_handle = WaylandDisplayHandle::new(NonNull::new(wdisplay.cast()).unwrap());
        let surface = WaylandWindowHandle::new(NonNull::new(payload.display.surface.cast()).unwrap());
        payload.context = Some(GraphicsContext::new_vulkan(display_handle.into(), surface.into(), conf.platform.swap_interval.unwrap_or(1) != 0));
        payload.event_handler = Some((f.take().unwrap())(payload.context().0));

        let mut socket = libc::pollfd {
            fd: (payload.display.client.wl_display_get_fd)(wdisplay),
            events: libc::POLLIN,
            revents: 0,
        };
        while !payload.display.data.quit_ordered {
            // The Vulkan presentation queue is separate from the default
            // Wayland queue. Read input/configure events without waiting for one.
            if (payload.display.client.wl_display_prepare_read)(wdisplay) == 0 {
                (payload.display.client.wl_display_flush)(wdisplay);
                if libc::poll(&mut socket, 1, 0) > 0 {
                    if (payload.display.client.wl_display_read_events)(wdisplay) < 0 {
                        break;
                    }
                } else {
                    (payload.display.client.wl_display_cancel_read)(wdisplay);
                }
            }
            if (payload.display.client.wl_display_dispatch_pending)(wdisplay) < 0 || payload.display.closed {
                break;
            }
            let width = payload.display.data.screen_width;
            let height = payload.display.data.screen_height;
            let (context, handler) = payload.context();
            let handler = handler.as_mut().unwrap();
            handler.update(context);
            handler.draw(context);
            context.present(width as u32, height as u32);
        }
        payload.context.as_mut().unwrap().detach_surface();
        (payload.display.client.wl_display_disconnect)(wdisplay);
    }

    Some(())
}
