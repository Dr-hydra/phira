//! Adapt the GLSL ES 1.00 material API used by macroquad and chart files to Vulkan.
//! Naga compiles the translated GLSL. Keep the metadata's binding order even if
//! only a subset of the supplied textures and uniforms occur in the shaders.
use super::{ShaderError, ShaderMeta, ShaderType, UniformDesc, UniformType};
use regex::{Captures, Regex};
use std::{borrow::Cow, collections::HashMap, fmt::Write, sync::LazyLock};

pub(super) struct Program {
    pub vertex: wgpu::ShaderModule,
    pub fragment: wgpu::ShaderModule,
    pub attributes: HashMap<String, u32>,
    pub images: Vec<usize>,
    uniforms: Uniforms,
}

impl Program {
    pub fn new(device: &wgpu::Device, vertex: &str, fragment: &str, meta: ShaderMeta) -> Result<Self, ShaderError> {
        let uniforms = Uniforms::new(&meta.uniforms.uniforms);
        let mut interface = Interface::default();
        let vs = interface.compile(vertex, ShaderType::Vertex, &meta, &uniforms)?;
        let fs = interface.compile(fragment, ShaderType::Fragment, &meta, &uniforms)?;
        let create = |label, module| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Naga(Cow::Owned(module)),
            })
        };
        Ok(Self {
            vertex: create("material vertex", vs),
            fragment: create("material fragment", fs),
            attributes: interface.attributes,
            images: interface.images,
            uniforms,
        })
    }

    pub fn uniform_size(&self) -> usize {
        self.uniforms.size
    }

    pub fn pack_into(&self, bytes: &[u8], result: &mut [u8]) {
        self.uniforms.pack_into(bytes, result);
    }
}

/// Miniquad sends a tightly packed byte stream, whereas Vulkan requires std140
/// alignment for vectors, matrix columns and array elements.
struct Uniforms {
    block: String,
    copies: Vec<(usize, usize, usize)>,
    size: usize,
}

impl Uniforms {
    fn new(fields: &[UniformDesc]) -> Self {
        let mut block = String::from("layout(std140, set=0, binding=0) uniform MaterialUniforms {\n");
        let mut copies = Vec::new();
        let (mut src, mut dst) = (0, 0usize);
        for field in fields {
            let ty = match field.uniform_type {
                UniformType::Float1 => "float",
                UniformType::Float2 => "vec2",
                UniformType::Float3 => "vec3",
                UniformType::Float4 => "vec4",
                UniformType::Int1 => "int",
                UniformType::Int2 => "ivec2",
                UniformType::Int3 => "ivec3",
                UniformType::Int4 => "ivec4",
                UniformType::Mat4 => "mat4",
            };
            let size = field.uniform_type.size();
            let array = field.array_count > 1;
            let alignment = if array || size >= 12 { 16 } else { size };
            write!(block, "{ty} {}", field.name).unwrap();
            if array {
                write!(block, "[{}]", field.array_count).unwrap();
            }
            block.push_str(";\n");
            for _ in 0..field.array_count {
                dst = dst.next_multiple_of(alignment);
                copies.push((src, dst, size));
                src += size;
                dst += if array { size.next_multiple_of(16) } else { size };
            }
        }
        if fields.is_empty() {
            block.clear();
        } else {
            block.push_str("};\n");
        }
        Self {
            block,
            copies,
            size: dst.max(16).next_multiple_of(16),
        }
    }

    fn pack_into(&self, bytes: &[u8], result: &mut [u8]) {
        debug_assert_eq!(result.len(), self.size);
        for &(src, dst, size) in &self.copies {
            if let Some(value) = bytes.get(src..src + size) {
                result[dst..dst + size].copy_from_slice(value);
            }
        }
    }
}

#[derive(Default)]
struct Interface {
    attributes: HashMap<String, u32>,
    varyings: HashMap<String, (u32, String)>,
    images: Vec<usize>,
}

impl Interface {
    fn compile(&mut self, source: &str, shader_type: ShaderType, meta: &ShaderMeta, uniforms: &Uniforms) -> Result<naga::Module, ShaderError> {
        let vertex = matches!(shader_type, ShaderType::Vertex);
        let stage = if vertex {
            naga::ShaderStage::Vertex
        } else {
            naga::ShaderStage::Fragment
        };
        let error = |error_message| ShaderError::CompilationError { shader_type, error_message };
        let source = self.translate(source, vertex, meta, uniforms)?;
        let module = naga::front::glsl::Frontend::default()
            .parse(&stage.into(), &source)
            .map_err(|e| error(e.emit_to_string(&source)))?;
        // Reject malformed chart-supplied effects as a material error before
        // creating a pipeline (where validation errors are otherwise fatal).
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::default())
            .validate(&module)
            .map_err(|e| error(e.emit_to_string(&source)))?;
        Ok(module)
    }

    fn translate(&mut self, source: &str, vertex: bool, meta: &ShaderMeta, uniforms: &Uniforms) -> Result<String, ShaderError> {
        static STRIP: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"(?m)//.*|(?s:/\*.*?\*/)|^\s*#\s*version[^\n]*|\bprecision\s+\w+\s+\w+\s*;|\b(?:lowp|mediump|highp)\b").unwrap()
        });
        static DECL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b(attribute|varying|uniform)\s+(\w+)\s+(\w+)\s*(\[\s*\d+\s*\])?\s*;").unwrap());
        static SAMPLE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\btexture(?:2D)?(Lod|Proj)?\s*\(\s*(\w+)\s*,").unwrap());
        static COLOR: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\bcolor0\s*/\s*255(?:\.0*)?\b").unwrap());

        let source = STRIP.replace_all(source, " ");
        let mut out = format!("#version 450\n{}#define main mq_main\n", uniforms.block);
        if !vertex {
            out.push_str("layout(location=0) out vec4 mq_color;\n#define gl_FragColor mq_color\n");
        }
        let mut offset = 0;
        for decl in DECL.captures_iter(&source) {
            let span = decl.get(0).unwrap();
            out.push_str(&source[offset..span.start()]);
            offset = span.end();
            let (ty, name) = (&decl[2], &decl[3]);
            match &decl[1] {
                "attribute" => {
                    let location = self.attributes.len() as u32;
                    self.attributes.insert(name.into(), location);
                    writeln!(out, "layout(location={location}) in {ty} {name};").unwrap();
                }
                "varying" if vertex => {
                    let location = self.varyings.len() as u32;
                    self.varyings.insert(name.into(), (location, ty.into()));
                    writeln!(out, "layout(location={location}) out {ty} {name};").unwrap();
                }
                "varying" => {
                    let (location, _) = self
                        .varyings
                        .get(name)
                        .filter(|(_, t)| t == ty)
                        .ok_or_else(|| ShaderError::LinkError(format!("No matching vertex output for {ty} {name}")))?;
                    writeln!(out, "layout(location={location}) in {ty} {name};").unwrap();
                }
                "uniform" if ty == "sampler2D" => {
                    let index = meta
                        .images
                        .iter()
                        .position(|s| s == name)
                        .ok_or_else(|| ShaderError::LinkError(format!("Missing texture binding for {name}")))?;
                    let slot = self.images.iter().position(|&i| i == index).unwrap_or_else(|| {
                        self.images.push(index);
                        self.images.len() - 1
                    });
                    writeln!(out, "layout(set=1,binding={}) uniform texture2D mq_tex_{name};", slot * 2).unwrap();
                    writeln!(out, "layout(set=1,binding={}) uniform sampler mq_sampler_{name};", slot * 2 + 1).unwrap();
                }
                "uniform" => {
                    if !meta.uniforms.uniforms.iter().any(|field| field.name == name) {
                        // GL initializes uniforms with no supplied value to zero.
                        writeln!(out, "{ty} {name}{};", decl.get(4).map_or("", |m| m.as_str())).unwrap();
                    }
                }
                _ => unreachable!(),
            }
        }
        out.push_str(&source[offset..]);
        out.push_str("\n#undef main\n");
        if vertex {
            // Byte4 colors are already normalized by the Vulkan vertex fetch.
            out = COLOR.replace_all(&out, "color0").into_owned();
            // Keep all targets bottom-up until presentation, including targets sampled by later passes.
            out.push_str("void main() { mq_main(); gl_Position.y = -gl_Position.y; gl_Position.z = 0.5 * (gl_Position.z + gl_Position.w); }\n");
        } else {
            // Several effects targeting the original RGB framebuffer write only .rgb.
            out.push_str("void main() { mq_color = vec4(0, 0, 0, 1); mq_main(); }\n");
        }
        Ok(SAMPLE
            .replace_all(&out, |c: &Captures| {
                let suffix = c.get(1).map_or("", |m| m.as_str());
                let name = &c[2];
                format!("texture{suffix}(sampler2D(mq_tex_{name}, mq_sampler_{name}),")
            })
            .into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::UniformBlockLayout;

    #[test]
    fn pack_particle_and_array_uniforms() {
        let layout = Uniforms::new(&[
            UniformDesc::new("_mvp", UniformType::Mat4),
            UniformDesc::new("_local_coords", UniformType::Float1),
            UniformDesc::new("_emitter_position", UniformType::Float3),
            UniformDesc::new("samples", UniformType::Float2).array(2),
        ]);
        let bytes: Vec<u8> = (0..96).collect();
        let mut packed = vec![0; layout.size];
        layout.pack_into(&bytes, &mut packed);
        assert_eq!(packed.len(), 128);
        assert_eq!(packed[..68], bytes[..68]);
        assert_eq!(packed[68..80], [0; 12]);
        assert_eq!(packed[80..92], bytes[68..80]);
        assert_eq!(packed[96..104], bytes[80..88]);
        assert_eq!(packed[112..120], bytes[88..96]);
    }

    #[test]
    fn link_by_name_with_reordered_varyings_and_sparse_image_slots() {
        let meta = ShaderMeta {
            images: vec!["Texture".into(), "_ScreenTexture".into(), "texture".into()],
            uniforms: UniformBlockLayout {
                uniforms: vec![UniformDesc::new("Model", UniformType::Mat4)],
            },
        };
        let uniforms = Uniforms::new(&meta.uniforms.uniforms);
        let mut interface = Interface::default();
        let vertex = "#version 100
            uniform mat4 Model; attribute vec3 position; attribute vec4 color0;
            varying vec2 uv; varying lowp vec4 color; varying vec3 unused;
            void main() { gl_Position = Model * vec4(position, 1); uv = position.xy; color = color0 / 255.0; unused = position; }";
        let fragment = "# version 100
            precision mediump float; varying lowp vec4 color; varying vec2 uv;
            uniform sampler2D texture;
            void main() { gl_FragColor = texture2D(texture, uv) * color; }";
        interface.compile(vertex, ShaderType::Vertex, &meta, &uniforms).unwrap();
        let module = interface.compile(fragment, ShaderType::Fragment, &meta, &uniforms).unwrap();
        assert_eq!(interface.attributes["color0"], 1);
        assert_eq!(interface.images, [2]);
        let locations: Vec<_> = module.entry_points[0]
            .function
            .arguments
            .iter()
            .filter_map(|a| match a.binding {
                Some(naga::Binding::Location { location, .. }) => Some(location),
                _ => None,
            })
            .collect();
        assert_eq!(locations, [1, 0]);
        assert!(matches!(
            interface.compile("varying vec3 uv; void main() {}", ShaderType::Fragment, &meta, &uniforms),
            Err(ShaderError::LinkError(_))
        ));
    }
}
