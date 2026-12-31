//! Lower large, dense trees of constant vec4 returns to one read-only table.
//! Match validated IR after the GLSL preprocessor. The original shader is
//! retained as a fallback if recognition, validation or SPIR-V emission fails.
use super::Stage;
use naga::{BinaryOperator, Block, Expression as Expr, Function, Handle, Literal, Module, Scalar, Span, Statement, TypeInner, VectorSize};
use std::num::NonZeroU32;

struct Table {
    base: u32,
    rows: Vec<[f32; 4]>,
}

fn scalar(expr: &Expr) -> Option<f32> {
    match expr {
        Expr::Literal(Literal::F32(f)) if f.is_normal() || *f == 0.0 => Some(*f),
        _ => None,
    }
}

fn constant(f: &Function, value: Handle<Expr>) -> Option<[f32; 4]> {
    match &f.expressions[value] {
        Expr::Compose { components, .. } => {
            let [x, y, z, w] = components.as_slice() else { return None };
            let literal = |i| scalar(&f.expressions[i]);
            Some([literal(*x)?, literal(*y)?, literal(*z)?, literal(*w)?])
        }
        Expr::Splat { value, .. } => Some([scalar(&f.expressions[*value])?; 4]),
        _ => None,
    }
}

// The tree may only choose a branch or return a literal. In particular, a
// call, store, discard, loop or second statement anywhere declines conversion.
fn single(block: &Block) -> Option<&Statement> {
    let mut statements = block.iter().filter(|s| !matches!(s, Statement::Emit(_)));
    let stmt = statements.next()?;
    statements.next().is_none().then_some(stmt)
}

fn extract(module: &Module, f: &Function) -> Option<Table> {
    let [arg] = f.arguments.as_slice() else { return None };
    if !matches!(module.types[arg.ty].inner, TypeInner::Scalar(Scalar::F32))
        || !matches!(
            module.types[f.result.as_ref()?.ty].inner,
            TypeInner::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::F32
            }
        )
    {
        return None;
    }
    // Naga's GLSL frontend starts by copying a by-value argument to a local.
    // Every comparison must read precisely that unmodified local.
    let mut body = f.body.iter().filter(|s| !matches!(s, Statement::Emit(_)));
    let Statement::Store { pointer, value } = *body.next()? else {
        return None;
    };
    if !matches!(f.expressions[pointer], Expr::LocalVariable(_)) || !matches!(f.expressions[value], Expr::FunctionArgument(0)) {
        return None;
    }
    // Only discard pure Emit ranges. Reject extra calculations, unrelated
    // loads and any other operations even if a leaf would ignore them.
    for (_, expr) in f.expressions.iter() {
        match expr {
            Expr::Literal(Literal::F32(_)) | Expr::Compose { .. } | Expr::Splat { .. } | Expr::FunctionArgument(0) | Expr::LocalVariable(_) => {}
            Expr::Load { pointer: src } if *src == pointer => {}
            Expr::Binary {
                op: BinaryOperator::Less, ..
            } => {}
            _ => return None,
        }
    }
    let root = body.next()?;
    // Some generators append a final constant return for older compilers.
    // Verify it as well. Both sides of every branch below must already return.
    if let Some(last) = body.next() {
        let Statement::Return { value: Some(value) } = *last else { return None };
        constant(f, value)?;
        if body.next().is_some() {
            return None;
        }
    }

    // Integer splits in (0, 2^24] are exactly representable in a float.
    // Visiting the left side first produces ordered, disjoint half-open runs.
    let mut stack = vec![(root, 0, (1 << 24) + 1)];
    let mut runs = Vec::new();
    while let Some((stmt, lo, hi)) = stack.pop() {
        match *stmt {
            Statement::Block(ref block) => stack.push((single(block)?, lo, hi)),
            Statement::If {
                condition,
                ref accept,
                ref reject,
            } => {
                let Expr::Binary {
                    op: BinaryOperator::Less,
                    left,
                    right,
                } = f.expressions[condition]
                else {
                    return None;
                };
                if f.expressions[left] != (Expr::Load { pointer }) {
                    return None;
                }
                let bound = scalar(&f.expressions[right])?;
                let split = bound as u32;
                if split <= lo || split >= hi || bound != split as f32 {
                    return None;
                }
                stack.push((single(reject)?, split, hi));
                stack.push((single(accept)?, lo, split));
            }
            Statement::Return { value: Some(value) } if runs.len() < 65536 => runs.push((lo, constant(f, value)?)),
            _ => return None,
        }
    }
    // Avoid extra bindings for small helpers and bound expansion of sparse
    // branches. The first and last rows also cover out-of-range inputs.
    if runs.len() < 128 {
        return None;
    }
    let base = runs[1].0 - 1;
    let len = (runs.last()?.0 - base + 1) as usize;
    if len > 65536 || len > runs.len() * 4 {
        return None;
    }
    let mut rows = Vec::with_capacity(len);
    for pair in runs.windows(2) {
        rows.resize((pair[1].0 - base) as usize, pair[0].1);
    }
    rows.push(runs.last()?.1);
    Some(Table { base, rows })
}

fn lower(module: &mut Module, handle: Handle<Function>, table: &Table) -> Option<()> {
    let f = &mut module.functions[handle];
    let size = NonZeroU32::new(table.rows.len() as u32)?;
    let ty = module.types.insert(
        naga::Type {
            name: None,
            inner: TypeInner::Array {
                base: f.result.as_ref()?.ty,
                size: naga::ArraySize::Constant(size),
                stride: 16,
            },
        },
        Span::UNDEFINED,
    );
    let buffer = module.global_variables.append(
        naga::GlobalVariable {
            name: None,
            space: naga::AddressSpace::Storage {
                access: naga::StorageAccess::LOAD,
            },
            binding: Some(naga::ResourceBinding { group: 2, binding: 0 }),
            ty,
            init: None,
        },
        Span::UNDEFINED,
    );

    // For a nonnegative bounded key, truncating before integer subtraction
    // preserves the exact side of every threshold, including adjacent floats.
    // All ordered '<' tests fail on NaN, selecting the final row.
    f.local_variables.clear();
    f.named_expressions.clear();
    let e = &mut f.expressions;
    e.clear();
    let table_ptr = e.append(Expr::GlobalVariable(buffer), Span::UNDEFINED);
    let key = e.append(Expr::FunctionArgument(0), Span::UNDEFINED);
    let low = e.append(Expr::Literal(Literal::F32(table.base as f32)), Span::UNDEFINED);
    let high = e.append(Expr::Literal(Literal::F32((table.base + size.get() - 1) as f32)), Span::UNDEFINED);
    let base = e.append(Expr::Literal(Literal::U32(table.base)), Span::UNDEFINED);
    let start = e.len();
    let mut emit = |expr| e.append(expr, Span::UNDEFINED);
    let below_high = emit(Expr::Binary {
        op: BinaryOperator::Less,
        left: key,
        right: high,
    });
    let capped = emit(Expr::Select {
        condition: below_high,
        accept: key,
        reject: high,
    });
    let below_low = emit(Expr::Binary {
        op: BinaryOperator::Less,
        left: capped,
        right: low,
    });
    let bounded = emit(Expr::Select {
        condition: below_low,
        accept: low,
        reject: capped,
    });
    let integer = emit(Expr::As {
        expr: bounded,
        kind: naga::ScalarKind::Uint,
        convert: Some(4),
    });
    let index = emit(Expr::Binary {
        op: BinaryOperator::Subtract,
        left: integer,
        right: base,
    });
    let pointer = emit(Expr::Access { base: table_ptr, index });
    let value = emit(Expr::Load { pointer });
    f.body = Block::from_vec(vec![Statement::Emit(e.range_from(start)), Statement::Return { value: Some(value) }]);
    Some(())
}

pub(super) fn compile(original: &Module) -> Option<(Vec<u32>, Vec<[f32; 4]>)> {
    let (handle, table) = original
        .functions
        .iter()
        .find_map(|(handle, f)| extract(original, f).map(|table| (handle, table)))?;
    let mut module = original.clone();
    lower(&mut module, handle, &table)?;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .ok()?;
    let words = Stage { module, info }.spirv().ok()?;
    Some((words, table.rows))
}

#[cfg(test)]
mod tests {
    use super::super::super::*;
    use super::super::{Interface, Uniforms};
    use super::compile;

    fn source() -> String {
        fn tree(lo: u32, hi: u32) -> String {
            if hi - lo == 1 {
                return format!("return vec4({lo}.,2.,3.,255.);");
            }
            let mid = (lo + hi) / 2;
            let split = if mid == 64 { "EDGE".to_owned() } else { format!("{}.", mid * 2 + 20) };
            format!("if(n<{split}){{{}}}else{{{}}}", tree(lo, mid), tree(mid, hi))
        }
        format!(
            "#define EDGE 148.\nuniform float key;\nvec4 pick(float n){{{}return vec4(0.);}}\nvoid main(){{gl_FragColor=pick(key)/255.;}}",
            tree(0, 128)
        )
    }

    fn meta() -> ShaderMeta {
        ShaderMeta {
            images: vec![],
            uniforms: UniformBlockLayout {
                uniforms: vec![UniformDesc::new("key", UniformType::Float1)],
            },
        }
    }

    #[test]
    fn only_optimize_complete_constant_trees_with_dense_integral_splits() {
        let meta = meta();
        let uniforms = Uniforms::new(&meta.uniforms.uniforms);
        let optimize = |shader: &str| {
            let stage = Interface::default().compile(shader, ShaderType::Fragment, &meta, &uniforms).unwrap();
            compile(&stage.module)
        };
        let src = source();
        let (_, rows) = optimize(&src).unwrap();
        assert_eq!(rows.len(), 254);
        assert_eq!(rows[0], [0., 2., 3., 255.]);
        assert_eq!(rows[126][0], 63.);
        assert_eq!(rows[127][0], 64.);
        assert_eq!(rows[253][0], 127.);
        for (pattern, replacement) in [
            ("EDGE 148.", "EDGE 148.5"),
            ("EDGE 148.", "EDGE 1000."),
            ("n<EDGE", "n<=EDGE"),
            ("n<22.", "n<0."),
            ("n<274.", "n<1000000."),
            ("vec4(7.,", "vec4(n,"),
            ("return vec4(55.", "discard; return vec4(55."),
            ("if(n<40.", "n += 2.; if(n<40."),
            ("return vec4(7.,2.,3.,255.);", ""),
        ] {
            let altered = src.replacen(pattern, replacement, 1);
            assert_ne!(altered, src);
            assert!(optimize(&altered).is_none(), "unexpected conversion for {}", replacement);
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn lookup_matches_original_at_boundaries_and_nonfinite_keys() {
        let mut ctx = GraphicsContext::init(Gpu::new(GraphicsContext::instance(), None, false));
        let supported = with_gpu(|g| g.can_use_storage);
        let keys = [
            f32::NEG_INFINITY,
            -4.,
            0.,
            21.5,
            22.,
            147.99998,
            148.,
            148.5,
            273.99997,
            274.,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ];
        let dst = Texture::new_render_texture(
            &mut ctx,
            TextureParams {
                width: keys.len() as u32 + 1,
                height: 1,
                ..Default::default()
            },
        );
        let target = RenderPass::new(&mut ctx, dst, None);
        let sample = Texture::from_rgba8(&mut ctx, 1, 1, &[9, 21, 33, 255]);
        let image_shader = Shader::new(
            &mut ctx,
            "attribute vec2 pos; void main(){gl_Position=vec4(pos,0.,1.);}",
            "uniform sampler2D img; void main(){gl_FragColor=texture2D(img,vec2(.5));}",
            ShaderMeta {
                images: vec!["img".into()],
                uniforms: UniformBlockLayout { uniforms: vec![] },
            },
        )
        .unwrap();
        let image_pipeline = Pipeline::new(&mut ctx, &[BufferLayout::default()], &[VertexAttribute::new("pos", VertexFormat::Float2)], image_shader);
        let bindings = Bindings {
            vertex_buffers: vec![Buffer::immutable(&mut ctx, BufferType::VertexBuffer, &[-1f32, -1., 3., -1., -1., 3.])],
            index_buffer: Buffer::immutable(&mut ctx, BufferType::IndexBuffer, &[0u16, 1, 2]),
            images: vec![sample],
        };
        let fragment = source();
        for optimized in [false, true] {
            if optimized && !supported {
                break;
            }
            with_gpu(|g| g.can_use_storage = optimized);
            let shader = Shader::new(&mut ctx, "attribute vec2 pos; void main(){gl_Position=vec4(pos,0.,1.);}", &fragment, meta()).unwrap();
            let pipeline = Pipeline::new(&mut ctx, &[BufferLayout::default()], &[VertexAttribute::new("pos", VertexFormat::Float2)], shader);
            assert_eq!(with_gpu(|g| g.pipelines[g.handles[pipeline.0].0].lookup_set.is_some()), optimized);
            ctx.begin_pass(target, PassAction::default());
            ctx.apply_bindings(&bindings);
            // Exercise sampled -> lookup-only -> same sampled material in
            // one pass. Binding set 2 can disturb the old set 1.
            ctx.apply_pipeline(&image_pipeline);
            ctx.apply_scissor_rect(0, 0, 1, 1);
            ctx.draw(0, 3, 1);
            ctx.apply_pipeline(&pipeline);
            for (x, key) in keys.iter().enumerate() {
                ctx.apply_uniforms(key);
                ctx.apply_scissor_rect(x as i32, 0, 1, 1);
                ctx.draw(0, 3, 1);
            }
            ctx.apply_pipeline(&image_pipeline);
            ctx.apply_scissor_rect(keys.len() as i32, 0, 1, 1);
            ctx.draw(0, 3, 1);
            ctx.end_render_pass();
            let mut pixels = vec![0; (keys.len() + 1) * 4];
            dst.read_pixels(&mut pixels);
            assert_eq!(&pixels[keys.len() * 4..], &[9, 21, 33, 255]);
            for (&key, pixel) in keys.iter().zip(pixels.chunks_exact(4)) {
                let row = (1..128).find(|&i| key < (20 + i * 2) as f32).unwrap_or(128) - 1;
                assert_eq!(pixel, [row as u8, 2, 3, 255], "optimized={}, key={}", optimized, key);
            }
        }
        target.delete(&mut ctx);
        sample.delete();
    }
}
