//! The pinned macroquad still calls these functions for screen capture and Linux synchronization.
//! These are Vulkan operations, with no GL loader or context.
#![allow(non_snake_case)]
use crate::graphics::with_gpu;

pub type GLenum = u32;
pub type GLuint = u32;
pub type GLuint64 = u64;
pub type GLint = i32;
pub const GL_CLAMP_TO_EDGE: u32 = 0x812F;
pub const GL_TEXTURE_2D: u32 = 0x0DE1;
pub const GL_REPEAT: u32 = 0x2901;
pub const GL_RGBA: u32 = 0x1908;
pub const GL_DEPTH_COMPONENT: u32 = 0x1902;
pub const GL_UNSIGNED_BYTE: u32 = 0x1401;
pub const GL_LINEAR: u32 = 0x2601;
pub const GL_RGB: u32 = 0x1907;
pub const GL_UNSIGNED_SHORT: u32 = 0x1403;
pub const GL_NEAREST: u32 = 0x2600;
pub const GL_RED: u32 = 0x1903;
pub const GL_ALPHA: u32 = 6406;
pub const GL_LUMINANCE_ALPHA: u32 = 6410;
pub const GL_MIRRORED_REPEAT: u32 = 0x8370;
pub const GL_RG: u32 = 0x8227;
pub const GL_R8: u32 = 0x8229;

pub unsafe fn glBindTexture(_target: GLenum, id: GLuint) {
    with_gpu(|g| g.capture_texture = id);
}
pub unsafe fn glCopyTexImage2D(_target: GLenum, _level: GLint, _format: GLenum, _x: GLint, _y: GLint, w: GLint, h: GLint, _border: GLint) {
    with_gpu(|g| g.capture(w as u32, h as u32));
}
pub unsafe fn glFlush() {
    with_gpu(|g| g.flush());
}
pub unsafe fn glFinish() {
    with_gpu(|g| {
        g.finish();
    });
}
