use super::MAX_SIZE;
use macroquad::prelude::*;
use std::collections::BTreeMap;

struct NoteBatch {
    texture: Texture2D,
    meshes: Vec<(Vec<Vertex>, Vec<u16>)>,
}

type NoteBufferMap = BTreeMap<(i8, u32), NoteBatch>;

#[derive(Default)]
pub struct NoteBuffer(NoteBufferMap);

impl NoteBuffer {
    pub fn push(&mut self, order: i8, texture: Texture2D, vertices: [Vertex; 4]) {
        let key = (order, texture.raw_miniquad_texture_handle().id());
        let batch = self.0.entry(key).or_insert_with(|| NoteBatch { texture, meshes: Vec::new() });
        let meshes = &mut batch.meshes;
        if meshes.last().is_none_or(|it| it.0.len() + 4 > MAX_SIZE * 4) {
            meshes.push(Default::default());
        }
        let last = meshes.last_mut().unwrap();
        let i = last.0.len() as u16;
        last.0.extend_from_slice(&vertices);
        last.1.extend_from_slice(&[i, i + 1, i + 2, i, i + 2, i + 3]);
    }

    pub fn draw_all(&mut self, _model: Mat4, _scissor: Option<(i32, i32, i32, i32)>) {
        let mut gl = unsafe { get_internal_gl() };
        gl.flush();
        let gl = gl.quad_gl;
        gl.draw_mode(DrawMode::Triangles);
        for NoteBatch { texture, meshes } in std::mem::take(&mut self.0).into_values() {
            gl.texture(Some(texture));
            for mesh in meshes {
                gl.geometry(&mesh.0, &mesh.1);
            }
        }
    }
}
