//! Adapt the GLSL ES 1.00 material API used by macroquad and chart files to Vulkan.
//! Naga compiles the translated GLSL. Keep the metadata's binding order even if
//! only a subset of the supplied textures and uniforms occur in the shaders.
use super::{vk, ShaderError, ShaderMeta, ShaderType, UniformDesc, UniformType};
use naga::{back::spv, proc::BoundsCheckPolicy::Restrict};
use regex::{Captures, Regex};
use std::{collections::HashMap, fmt::Write, sync::LazyLock};

mod lookup;
mod loops;
pub(super) mod timeline;

pub(super) struct Program {
    device: ash::Device,
    pub vertex: vk::ShaderModule,
    pub fragment: vk::ShaderModule,
    pub attributes: HashMap<String, u32>,
    pub images: Vec<usize>,
    pub point_sample: Option<PixelRead>,
    pub may_discard: bool,
    pub lookup: Vec<[f32; 4]>,
    pub timeline: Option<Box<timeline::Plan>>,
    uniforms: Uniforms,
}

impl Program {
    pub fn new(
        device: &ash::Device,
        vertex: &str,
        fragment: &str,
        meta: ShaderMeta,
        can_use_storage: bool,
        effect: bool,
    ) -> Result<Self, ShaderError> {
        let uniforms = Uniforms::new(&meta.uniforms.uniforms);
        let mut interface = Interface {
            effect,
            ..Interface::default()
        };
        let vs = interface.compile(vertex, ShaderType::Vertex, &meta, &uniforms)?;
        let fs = interface.compile(fragment, ShaderType::Fragment, &meta, &uniforms)?;
        check_link(&vs.module, &fs.module)?;
        let may_discard = fs.info.get_entry_point(0).may_kill;
        let compile = |stage: &Stage, shader_type| {
            stage
                .spirv()
                .map_err(|error_message| ShaderError::CompilationError { shader_type, error_message })
        };
        let vs = compile(&vs, ShaderType::Vertex)?;
        let optimized = if can_use_storage { lookup::compile(&fs.module) } else { None };
        let create = |shader_type, words: &[u32]| {
            let info = vk::ShaderModuleCreateInfo::default().code(words);
            // Both stages have passed Naga validation and material layout checks.
            unsafe { device.create_shader_module(&info, None) }.map_err(|err| ShaderError::CompilationError {
                shader_type,
                error_message: format!("vkCreateShaderModule failed: {err}"),
            })
        };
        let vertex = create(ShaderType::Vertex, &vs)?;
        let fragment = optimized
            .and_then(|(words, rows)| create(ShaderType::Fragment, &words).ok().map(|module| (module, rows)))
            .map_or_else(
                || {
                    let words = compile(&fs, ShaderType::Fragment)?;
                    create(ShaderType::Fragment, &words).map(|module| (module, Vec::new()))
                },
                Ok,
            );
        let (fragment, lookup) = match fragment {
            Ok(module) => module,
            Err(err) => {
                unsafe { device.destroy_shader_module(vertex, None) };
                return Err(err);
            }
        };
        Ok(Self {
            device: device.clone(),
            vertex,
            fragment,
            attributes: interface.attributes,
            images: interface.images,
            point_sample: interface.point_sample,
            may_discard,
            timeline: if effect && lookup.is_empty() {
                timeline::Plan::new(fs, uniforms.time)
            } else {
                None
            },
            lookup,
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

impl Drop for Program {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_shader_module(self.fragment, None);
            self.device.destroy_shader_module(self.vertex, None);
        }
    }
}

struct Stage {
    module: naga::Module,
    info: naga::valid::ModuleInfo,
}

/// Presentation shaders use Vulkan GLSL and their own descriptor layout.
pub(super) fn compile_spirv(stage: naga::ShaderStage, source: &str) -> Result<Vec<u32>, String> {
    Stage::parse(stage, source)?.spirv()
}

impl Stage {
    fn parse(stage: naga::ShaderStage, source: &str) -> Result<Self, String> {
        let mut module = naga::front::glsl::Frontend::default()
            .parse(&stage.into(), source)
            .map_err(|e| e.emit_to_string(source))?;
        if !matches!(module.entry_points.as_slice(), [entry] if entry.name == "main" && entry.stage == stage) {
            return Err("Expected a single GLSL main entry point".into());
        }
        // The GLSL frontend emits unused overloads, including 1D textures
        // even when only sampler2D is used. Compact only validated input,
        // then regenerate the module info for the remapped handles.
        let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
        validator.validate(&module).map_err(|e| e.emit_to_string(source))?;
        naga::compact::compact(&mut module, naga::compact::KeepUnused::No);
        let info = validator.validate(&module).map_err(|e| e.emit_to_string(source))?;
        Ok(Self { module, info })
    }

    fn spirv(&self) -> Result<Vec<u32>, String> {
        let options = spv::Options {
            // Use Vulkan 1.0 core capabilities. A positive-height viewport already
            // preserves the bottom-up coordinate system of macroquad's targets.
            flags: spv::WriterFlags::CLAMP_FRAG_DEPTH,
            capabilities: Some(
                [
                    spv::Capability::Shader,
                    spv::Capability::Matrix,
                    spv::Capability::ImageQuery,
                    spv::Capability::DerivativeControl,
                ]
                .iter()
                .copied()
                .collect(),
            ),
            bounds_check_policies: naga::proc::BoundsCheckPolicies {
                index: Restrict,
                buffer: Restrict,
                image_load: Restrict,
                binding_array: Restrict,
            },
            force_loop_bounding: loops::needs_guards(&self.module, &self.info),
            ..Default::default()
        };
        let pipeline = spv::PipelineOptions {
            shader_stage: self.module.entry_points[0].stage,
            entry_point: "main".into(),
        };
        spv::write_vec(&self.module, &self.info, &options, Some(&pipeline)).map_err(|err| err.to_string())
    }
}

// Match the actual interfaces after preprocessing. An explicit layout or a
// conditional declaration can bypass the legacy varying-name translation.
fn check_link(vertex: &naga::Module, fragment: &naga::Module) -> Result<(), ShaderError> {
    let outputs = match vertex.entry_points[0].function.result.as_ref().map(|r| &vertex.types[r.ty].inner) {
        Some(naga::TypeInner::Struct { members, .. }) => members,
        _ => return Err(ShaderError::LinkError("Missing vertex outputs".into())),
    };
    for arg in &fragment.entry_points[0].function.arguments {
        if let Some(naga::Binding::Location { location, .. }) = arg.binding {
            if !outputs
                .iter()
                .any(|m| m.binding == arg.binding && vertex.types[m.ty].inner == fragment.types[arg.ty].inner)
            {
                return Err(ShaderError::LinkError(format!("Incompatible fragment input at location {location}")));
            }
        }
    }
    Ok(())
}

/// Miniquad sends a tightly packed byte stream, whereas Vulkan requires std140
/// alignment for vectors, matrix columns and array elements.
struct Uniforms {
    block: String,
    copies: Vec<(usize, usize, usize)>,
    size: usize,
    // Packed macroquad offset and the corresponding std140 member offset.
    time: Option<(usize, usize)>,
    screen_size: Option<usize>,
}

impl Uniforms {
    fn new(fields: &[UniformDesc]) -> Self {
        let mut block = String::from("layout(std140, set=0, binding=0) uniform MaterialUniforms {\n");
        let mut copies = Vec::new();
        let mut time = None;
        let mut screen_size = None;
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
                if field.name == "time" && field.uniform_type == UniformType::Float1 && !array {
                    time = Some((src, dst));
                }
                if field.name == "screenSize" && field.uniform_type == UniformType::Float2 && !array {
                    screen_size = Some(src);
                }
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
            time,
            screen_size,
        }
    }

    fn pack_into(&self, bytes: &[u8], result: &mut [u8]) {
        debug_assert_eq!(result.len(), self.size);
        for &(src, dst, size) in &self.copies {
            if let Some(value) = bytes.get(src..src + size) {
                result[dst..dst + size].copy_from_slice(value);
            } else {
                // Dynamic uniform memory may be reused from a previous frame.
                result[dst..dst + size].fill(0);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct PixelRead {
    slot: usize,
    size_offset: usize,
}

impl PixelRead {
    // The dimensions are already known on the CPU. A per-fragment
    // textureSize query inside a sampling loop is costly on mobile GPUs.
    pub fn matches(self, slot: usize, bytes: &[u8], image: &super::Image) -> bool {
        if self.slot != slot || image.levels != 1 {
            return false;
        }
        let dim = [image.width as f32, image.height as f32].map(f32::to_ne_bytes);
        bytes.get(self.size_offset..self.size_offset + 8) == Some(dim.as_flattened())
    }
}

#[derive(Default)]
struct Interface {
    effect: bool,
    attributes: HashMap<String, u32>,
    varyings: HashMap<String, (u32, String)>,
    images: Vec<usize>,
    point_sample: Option<PixelRead>,
}

impl Interface {
    fn compile(&mut self, source: &str, shader_type: ShaderType, meta: &ShaderMeta, uniforms: &Uniforms) -> Result<Stage, ShaderError> {
        let vertex = matches!(shader_type, ShaderType::Vertex);
        let stage = if vertex {
            naga::ShaderStage::Vertex
        } else {
            naga::ShaderStage::Fragment
        };
        let pixel_reads = self.effect
            && !vertex
            && !source
                .lines()
                .map(str::trim_start)
                .any(|line| line.starts_with('#') && !line.starts_with("#version"));
        let source = self.translate(source, vertex, meta, uniforms)?;
        let stage = Stage::parse(stage, &source).map_err(|error_message| ShaderError::CompilationError { shader_type, error_message })?;
        self.check_bindings(&stage.module, uniforms)?;
        if pixel_reads && !Self::shadows_screen(&stage.module) {
            if let Some(replacement) = self.pixel_reads(&source, meta, uniforms) {
                return Ok(replacement);
            }
        }
        if vertex {
            // The preprocessor can remove declarations seen by the translator.
            for arg in &stage.module.entry_points[0].function.arguments {
                if let (Some(name), Some(naga::Binding::Location { location, .. })) = (&arg.name, &arg.binding) {
                    self.attributes.insert(name.clone(), *location);
                }
            }
        }
        Ok(stage)
    }

    // The pixel helper accesses the globals. Do not capture a function's
    // own dimensions or a sampler parameter that happens to share a name.
    fn shadows_screen(module: &naga::Module) -> bool {
        let shadows = |name: &Option<String>| matches!(name.as_deref(), Some("screenSize" | "mq_tex_screenTexture" | "mq_sampler_screenTexture"));
        module
            .functions
            .iter()
            .any(|(_, f)| f.arguments.iter().any(|a| shadows(&a.name)) || f.local_variables.iter().any(|(_, v)| shadows(&v.name)))
    }

    // Some effects encode coordinates, flags and hit feedback in neighboring
    // RGB8 texels. Even a tiny linear-filter contribution can change a packed
    // integer. Use a second sampler on the same single-level chart target for
    // exact pixel centers only. Preserve filtering elsewhere, including calls
    // to the same helper with fractional coordinates.
    fn pixel_reads(&mut self, source: &str, meta: &ShaderMeta, uniforms: &Uniforms) -> Option<Stage> {
        let size_offset = uniforms.screen_size?;
        if meta.images != ["Texture", "_ScreenTexture", "screenTexture"]
            || !self.images.contains(&2)
            || source.contains("texture2D mq_tex_screenTexture,")
            || source.contains("mq_pixel")
            || uniforms.time.is_none()
        {
            return None;
        }
        static PIXEL: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"\btexture\(sampler2D\(mq_tex_screenTexture, mq_sampler_screenTexture\),\s*(vec2\s*\([^();#]{1,128}\))\s*/\s*screenSize\s*\)")
                .unwrap()
        });
        let std::borrow::Cow::Owned(mut replacement) = PIXEL.replace_all(source, "mq_pixel($1, screenSize)") else {
            return None;
        };
        let decl = "uniform sampler mq_sampler_screenTexture;";
        let at = replacement.find(decl)? + decl.len();
        let slot = self.images.len();
        replacement.insert_str(
            at,
            &format!(
                r#"
layout(set=1,binding={}) uniform texture2D mq_pixel_image;
layout(set=1,binding={}) uniform sampler mq_pixel_sampler;
vec4 mq_pixel(vec2 p, vec2 dim) {{
    vec2 uv = p / dim;
    if (all(equal(fract(p), vec2(0.5)))) {{
        return textureLod(sampler2D(mq_pixel_image, mq_pixel_sampler), uv, 0.0);
    }}
    return textureLod(sampler2D(mq_tex_screenTexture, mq_sampler_screenTexture), uv, 0.0);
}}
"#,
                slot * 2,
                slot * 2 + 1
            ),
        );
        let adapted = Stage::parse(naga::ShaderStage::Fragment, &replacement).ok()?;
        self.images.push(2);
        if self.check_bindings(&adapted.module, uniforms).is_err() {
            self.images.pop();
            return None;
        }
        self.point_sample = Some(PixelRead { slot, size_offset });
        Some(adapted)
    }

    // Chart GLSL can introduce its own layout declarations. Naga checks a
    // module in isolation, so also match each resource against our actual sets.
    fn check_bindings(&self, module: &naga::Module, uniforms: &Uniforms) -> Result<(), ShaderError> {
        use naga::{AddressSpace, ImageClass, ImageDimension, ResourceBinding, ScalarKind, TypeInner};
        for (_, global) in module.global_variables.iter() {
            let ty = &module.types[global.ty].inner;
            let valid = match (global.space, global.binding, ty) {
                (AddressSpace::Private, None, _) => true,
                (AddressSpace::Uniform, Some(ResourceBinding { group: 0, binding: 0 }), TypeInner::Struct { span, .. }) => {
                    *span as usize <= uniforms.size
                }
                (AddressSpace::Handle, Some(ResourceBinding { group: 1, binding }), ty) if (binding as usize / 2) < self.images.len() => {
                    if binding % 2 == 0 {
                        matches!(
                            ty,
                            TypeInner::Image {
                                dim: ImageDimension::D2,
                                arrayed: false,
                                class: ImageClass::Sampled {
                                    kind: ScalarKind::Float,
                                    multi: false
                                },
                            }
                        )
                    } else {
                        matches!(ty, TypeInner::Sampler { comparison: false })
                    }
                }
                _ => false,
            };
            if !valid {
                return Err(ShaderError::LinkError(format!("Invalid material resource {:?} at {:?}", global.name, global.binding)));
            }
        }
        Ok(())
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
        let mut next_attr = 0;
        for decl in DECL.captures_iter(&source) {
            let span = decl.get(0).unwrap();
            out.push_str(&source[offset..span.start()]);
            offset = span.end();
            let (ty, name) = (&decl[2], &decl[3]);
            match &decl[1] {
                "attribute" => {
                    writeln!(out, "layout(location={next_attr}) in {ty} {name};").unwrap();
                    next_attr += match ty {
                        "mat2" => 2,
                        "mat3" => 3,
                        "mat4" => 4,
                        _ => 1,
                    };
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
            // Only depth needs conversion from GL's [-w, w] to Vulkan's [0, w].
            out.push_str("void main() { mq_main(); gl_Position.z = 0.5 * (gl_Position.z + gl_Position.w); }\n");
        } else {
            // Several effects targeting the original RGB framebuffer write only .rgb.
            out.push_str("void main() { mq_color = vec4(0, 0, 0, 1); mq_main(); }\n");
        }
        let out = SAMPLE
            .replace_all(&out, |c: &Captures| {
                let suffix = c.get(1).map_or("", |m| m.as_str());
                let name = &c[2];
                format!("texture{suffix}(sampler2D(mq_tex_{name}, mq_sampler_{name}),")
            })
            .into_owned();

        // FXAA and some chart shaders pass a sampler to a helper function.
        // Keep its parameters and forwarded arguments split like the uniform.
        static PARAM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\bsampler2D\s+(\w+)\b").unwrap());
        static ARG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"([,(]\s*)(\w+)\b").unwrap());
        if !PARAM.is_match(&out) {
            return Ok(out);
        }
        let mut samplers: Vec<_> = self.images.iter().map(|&i| meta.images[i].as_str()).collect();
        samplers.extend(PARAM.captures_iter(&out).map(|c| c.get(1).unwrap().as_str()));
        let split = PARAM.replace_all(&out, |c: &Captures| {
            let name = &c[1];
            format!("texture2D mq_tex_{name}, sampler mq_sampler_{name}")
        });
        Ok(ARG
            .replace_all(&split, |c: &Captures| {
                let name = &c[2];
                if samplers.contains(&name) && split[c.get(0).unwrap().end()..].trim_start().starts_with([',', ')']) {
                    format!("{}mq_tex_{name}, mq_sampler_{name}", &c[1])
                } else {
                    c[0].to_owned()
                }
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
        layout.pack_into(&bytes[..80], &mut packed);
        assert_eq!(packed[96..], [0; 32]);
    }

    #[test]
    fn pixel_center_reads_require_unshadowed_chart_inputs() {
        let meta = ShaderMeta {
            images: vec!["Texture".into(), "_ScreenTexture".into(), "screenTexture".into()],
            uniforms: UniformBlockLayout {
                uniforms: vec![
                    UniformDesc::new("screenSize", UniformType::Float2),
                    UniformDesc::new("time", UniformType::Float1),
                ],
            },
        };
        let uniforms = Uniforms::new(&meta.uniforms.uniforms);
        let adapted = |effect, helper: &str, call: &str| {
            let source = format!(
                "uniform sampler2D screenTexture; uniform sampler2D _ScreenTexture; uniform vec2 screenSize;
                {helper}
                void main() {{ gl_FragColor={call}; }}"
            );
            let mut interface = Interface {
                effect,
                ..Default::default()
            };
            let stage = interface.compile(&source, ShaderType::Fragment, &meta, &uniforms).unwrap();
            stage.spirv().unwrap();
            interface.point_sample.is_some()
        };
        let read = "texture2D(screenTexture, vec2(.5,.5) / screenSize)";
        assert!(adapted(true, "", read));
        assert!(!adapted(false, "", read));
        assert!(!adapted(true, &format!("vec4 sampleAt(vec2 screenSize) {{return {read};}}"), "sampleAt(screenSize*.5)"));
        assert!(!adapted(true, &format!("vec4 sampleAt(sampler2D screenTexture) {{return {read};}}"), "sampleAt(_ScreenTexture)"));
        assert!(!adapted(true, "\n#define screenSize vec2(2.)", read));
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
            #if 0
            attribute vec2 absent;
            #endif
            varying vec2 uv; varying lowp vec4 color; varying vec3 unused;
            void main() { gl_Position = Model * vec4(position, 1); uv = position.xy; color = color0 / 255.0; unused = position; }";
        let fragment = "# version 100
            precision mediump float; varying lowp vec4 color; varying vec2 uv;
            uniform sampler2D texture;
            vec4 sampleAt(sampler2D tex, vec2 p) { return texture2D(tex, p); }
            void main() { gl_FragColor = sampleAt(texture, uv) * texture2D(texture, uv) * color; }";
        let vs = interface.compile(vertex, ShaderType::Vertex, &meta, &uniforms).unwrap();
        let fs = interface.compile(fragment, ShaderType::Fragment, &meta, &uniforms).unwrap();
        check_link(&vs.module, &fs.module).unwrap();
        assert!(!fs.info.get_entry_point(0).may_kill);
        let conditional = "void mask(){ if(gl_FragCoord.x<1.) discard; } void main(){ mask(); gl_FragColor=vec4(1.); }";
        let masked = interface.compile(conditional, ShaderType::Fragment, &meta, &uniforms).unwrap();
        assert!(masked.info.get_entry_point(0).may_kill);
        for stage in [&vs, &fs] {
            let words = stage.spirv().unwrap();
            assert_eq!(words[..2], [0x0723_0203, 0x0001_0000]);
        }
        assert_eq!(interface.attributes["color0"], 1);
        assert!(!interface.attributes.contains_key("absent"));
        assert_eq!(interface.images, [2]);
        let locations: Vec<_> = fs.module.entry_points[0]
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
        let extra_binding = "layout(set=2, binding=0) uniform Extra { vec4 tint; }; void main() { gl_FragColor = tint; }";
        assert!(matches!(interface.compile(extra_binding, ShaderType::Fragment, &meta, &uniforms), Err(ShaderError::LinkError(_))));
        let wrong_input = "layout(location=0) in vec4 wrong; void main() { gl_FragColor = wrong; }";
        let fs = interface.compile(wrong_input, ShaderType::Fragment, &meta, &uniforms).unwrap();
        assert!(matches!(check_link(&vs.module, &fs.module), Err(ShaderError::LinkError(_))));
    }
}
