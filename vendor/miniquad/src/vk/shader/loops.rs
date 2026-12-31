//! Naga can add a second, defensive counter to every loop in a stage.
//! Only omit it when *all* loops in validated IR have a small static bound.
//! Any unrecognized pattern keeps the default guards for the entire stage.
use naga::{
    valid::{FunctionInfo, ModuleInfo},
    BinaryOperator, Block, Expression as E, Function, Literal, Module, Scalar, Statement as S, TypeInner, UnaryOperator,
};

pub(super) fn needs_guards(module: &Module, info: &ModuleInfo) -> bool {
    let mut count = 0;
    let mut proven = |f: &Function, usage: &FunctionInfo| {
        let mut stack = vec![(&f.body, false)];
        while let Some((block, nested)) = stack.pop() {
            for stmt in block.iter() {
                match stmt {
                    S::Block(b) => stack.push((b, nested)),
                    S::If { accept, reject, .. } => {
                        stack.push((accept, nested));
                        stack.push((reject, nested));
                    }
                    S::Switch { cases, .. } => stack.extend(cases.iter().map(|case| (&case.body, nested))),
                    S::Loop { body, continuing, break_if } => {
                        count += 1;
                        // Limit analysis work and target texture-filtering functions.
                        // Keep the original code shape for procedural helpers, nested
                        // loops and continue paths sensitive to driver unrolling.
                        if nested
                            || count > 32
                            || break_if.is_some()
                            || !f.expressions.iter().any(|(_, expr)| matches!(expr, E::ImageSample { .. }))
                            || !canonical(module, f, usage, body, continuing)
                        {
                            return false;
                        }
                        stack.push((body, true));
                    }
                    S::Emit(_) | S::Break | S::Return { .. } | S::Kill | S::Store { .. } | S::Call { .. } => {}
                    _ => return false,
                }
            }
        }
        true
    };
    !module.functions.iter().all(|(h, f)| proven(f, &info[h]))
        || !module
            .entry_points
            .iter()
            .enumerate()
            .all(|(i, ep)| proven(&ep.function, info.get_entry_point(i)))
        || count == 0
}

fn canonical(module: &Module, f: &Function, usage: &FunctionInfo, body: &Block, continuing: &Block) -> bool {
    let e = &f.expressions;
    // Require a fresh local i32 load followed immediately by if (!(i < N)) break.
    let [S::Emit(test), S::Emit(compare), S::If { condition, accept, reject }, ..] = &body[..] else {
        return false;
    };
    if !matches!(&accept[..], [S::Break]) || !reject.is_empty() {
        return false;
    }
    let E::Unary {
        op: UnaryOperator::LogicalNot,
        expr,
    } = e[*condition]
    else {
        return false;
    };
    let E::Binary {
        op: BinaryOperator::Less,
        left,
        right,
    } = e[expr]
    else {
        return false;
    };
    let E::Load { pointer } = e[left] else { return false };
    let E::LocalVariable(var) = e[pointer] else { return false };
    let local = &f.local_variables[var];
    if !matches!(module.types[local.ty].inner, TypeInner::Scalar(Scalar::I32))
        || !matches!(local.init.map(|h| &e[h]), Some(E::Literal(Literal::I32(0))))
        || !matches!(e[right], E::Literal(Literal::I32(1..=1024)))
        || test.first_and_last() != Some((left, left))
        || compare.first_and_last() != Some((expr, *condition))
    {
        return false;
    }

    // The only back edge must reload and increment the same variable
    // unconditionally. Starting at zero and stopping at N prevents overflow.
    let [S::Emit(load), S::Emit(add), S::Store { pointer: dst, value }] = &continuing[..] else {
        return false;
    };
    let E::Binary {
        op: BinaryOperator::Add,
        left,
        right,
    } = e[*value]
    else {
        return false;
    };
    if *dst != pointer
        || e[left] != (E::Load { pointer })
        || e[right] != E::Literal(Literal::I32(1))
        || load.first_and_last() != Some((left, left))
        || add.first_and_last() != Some((*value, *value))
    {
        return false;
    }

    // The validator counts every direct reference, including stores and
    // out/inout arguments. Account for the one continuing store and ordinary
    // loads. Reject additional pointers to the same local anywhere in f.
    let mut refs = 1;
    for (h, expr) in e.iter() {
        match expr {
            E::LocalVariable(v) if *v == var && h != pointer => return false,
            E::Load { pointer: p } if *p == pointer => refs += 1,
            _ => {}
        }
    }
    refs == usage[pointer].ref_count
}

#[cfg(test)]
mod tests {
    use super::super::Stage;
    use super::needs_guards;

    #[test]
    fn only_omit_guards_for_proven_filter_loops() {
        let guarded = |body: &str| {
            let src = format!(
                r#"#version 450
                layout(location=0) out vec4 color;
                layout(set=0,binding=0) uniform texture2D tex;
                layout(set=0,binding=1) uniform sampler smp;
                void alter(inout int x) {{ x--; }}
                float helper(float x) {{ while (x < 3.) x -= 4.; return x; }}
                void main() {{
                    float x = texture(sampler2D(tex, smp), gl_FragCoord.xy).r;
                    {body}
                    color = vec4(x);
                }}"#
            );
            let stage = Stage::parse(naga::ShaderStage::Fragment, &src).unwrap();
            needs_guards(&stage.module, &stage.info)
        };
        let finite = "for(int i=0;i<33;i++){ if(x>3.) break; x+=float(i); }";
        assert!(!guarded(finite));
        for body in [
            "for(int i=0;i<33;i++){ if(x>3.) i--; }",
            "for(int i=0;i<33;i++){ alter(i); }",
            "for(int i=0;i<33;i++){ switch(i){case 0: alter(i); break; default: x++;} }",
            "for(int i=0;i<33;){ if(x<5.) continue; i++; }",
            "for(int i=0;i<33;i++){ if(x<5.) continue; x++; }",
            "int i=0; if(x>0.) alter(i); for(;i<33;i++) x++;",
            "for(int i=0;i<2147483647;i+=2) x++;",
            "for(int i=0;i<33;i--) x++;",
            "for(int i=0;i<int(x);i++) x++;",
            "for(int i=0;i<5;i++) for(int j=0;j<4;j++) x++;",
            "for(int i=0;i<5;i++) x+=float(i); x+=helper(x);",
            "for(int i=0;i<5;i++) x+=float(i); for(;;) x++;",
        ] {
            assert!(guarded(body), "missing loop guards for {}", body);
        }
    }
}
