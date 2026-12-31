//! Compile smaller variants for large effects that dispatch to different scenes
//! by playback time. Analyze the validated IR, not the spelling of chart GLSL.
//! Keep the original shader available for every draw, including seeks.
use super::Stage;
use naga::{
    valid::{Capabilities, FunctionInfo, ValidationFlags, Validator},
    AddressSpace, BinaryOperator as Op, Expression as E, Function, GlobalVariable, Handle, Literal, Module, Scalar, Statement as S, TypeInner,
};
use std::ops::Range;

const MAX_VARIANTS: usize = 5;
type Window = Range<f32>;
type Branch = (usize, Vec<Window>);

pub(crate) struct Plan {
    pub offset: usize,
    module: Module,
    function: Handle<Function>,
    branches: Vec<Branch>,
}

// Only recognize comparisons to exact float literals. Using the next f32
// for a strict lower bound keeps <, <=, > and >= precise at scene changes.
// Exclude denormals and zero thresholds (driver flush-to-zero behavior).
fn windows(f: &Function, is_time: &[bool], h: Handle<E>, depth: usize) -> Option<Vec<Window>> {
    let E::Binary { op, left, right } = f.expressions[h] else { return None };
    if matches!(op, Op::LogicalAnd | Op::LogicalOr) && depth < 3 {
        let mut a = windows(f, is_time, left, depth + 1)?;
        let b = windows(f, is_time, right, depth + 1)?;
        if op == Op::LogicalOr {
            a.extend(b);
            return Some(a);
        }
        return Some(
            a.iter()
                .flat_map(|x| b.iter().map(move |y| x.start.max(y.start)..x.end.min(y.end)))
                .filter(|r| !r.is_empty())
                .collect(),
        );
    }
    let E::Literal(Literal::F32(t)) = f.expressions[right] else {
        return None;
    };
    if !is_time[left.index()] || !t.is_normal() || !t.next_up().is_normal() {
        return None;
    }
    let split = match op {
        Op::Less | Op::GreaterEqual => t,
        Op::LessEqual | Op::Greater => t.next_up(),
        _ => return None,
    };
    let range = if matches!(op, Op::Less | Op::LessEqual) {
        f32::NEG_INFINITY..split
    } else {
        split..f32::INFINITY
    };
    Some(vec![range])
}

// Track only top-level loads of the actual UBO member, or a scalar local
// assigned directly from it. The single store must dominate each accepted
// load. All references to its pointer must be that store or plain loads, so
// an out argument, second assignment or another pointer invalidates the alias.
fn branches(f: &Function, info: &FunctionInfo, ubo: Handle<GlobalVariable>, member: u32) -> Vec<Branch> {
    let e = &f.expressions;
    let mut aliases = vec![false; e.len()];
    let mut time = vec![false; e.len()];
    let mut loads = vec![0; e.len()];
    let mut pointers = vec![0; f.local_variables.len()];
    for (_, expr) in e.iter() {
        match *expr {
            E::LocalVariable(v) => pointers[v.index()] += 1,
            E::Load { pointer } => loads[pointer.index()] += 1,
            _ => {}
        }
    }
    let mut result = Vec::new();
    for (i, stmt) in f.body.iter().enumerate() {
        match stmt {
            S::Emit(range) => {
                for h in range.clone() {
                    if let E::Load { pointer } = e[h] {
                        time[h.index()] = aliases[pointer.index()]
                            || matches!(e[pointer], E::AccessIndex { base, index } if index == member && e[base] == E::GlobalVariable(ubo));
                    }
                }
            }
            S::Store { pointer, value } if time[value.index()] => {
                if let E::LocalVariable(v) = e[*pointer] {
                    aliases[pointer.index()] = pointers[v.index()] == 1 && info[*pointer].ref_count == loads[pointer.index()] + 1;
                }
            }
            S::If { condition, reject, .. } if reject.is_empty() => {
                if let Some(ranges) = windows(f, &time, *condition, 0) {
                    result.push((i, ranges));
                    if result.len() > 32 {
                        return Vec::new();
                    }
                }
            }
            _ => {}
        }
    }
    result
}

fn expressions(module: &Module) -> usize {
    module.functions.iter().map(|(_, f)| f.expressions.len()).sum()
}

impl Plan {
    pub(super) fn new(stage: Stage, time: Option<(usize, usize)>) -> Option<Box<Self>> {
        let (offset, packed) = time?;
        // Below this size the driver generally handles uniform branches
        // well. Bound optional compiler work on unusually large input too.
        if !(6_000..=64_000).contains(&expressions(&stage.module)) {
            return None;
        }
        Self::analyze(stage, offset, packed).map(Box::new)
    }

    fn analyze(stage: Stage, offset: usize, packed: usize) -> Option<Self> {
        let Stage { module, info } = stage;
        let (ubo, member) = module.global_variables.iter().find_map(|(handle, g)| {
            if g.space != AddressSpace::Uniform || g.binding != Some(naga::ResourceBinding { group: 0, binding: 0 }) {
                return None;
            }
            let TypeInner::Struct { members, .. } = &module.types[g.ty].inner else {
                return None;
            };
            let idx = members.iter().position(|m| {
                m.offset as usize == packed && m.name.as_deref() == Some("time") && module.types[m.ty].inner == TypeInner::Scalar(Scalar::F32)
            })?;
            Some((handle, idx as u32))
        })?;
        let (function, branches) = module
            .functions
            .iter()
            .map(|(h, f)| (h, branches(f, &info[h], ubo, member)))
            .filter(|(_, b)| b.len() >= 3)
            .max_by_key(|(_, b)| b.len())?;
        Some(Self {
            offset,
            module,
            function,
            branches,
        })
    }

    // Split only where a condition can change. Merging neighboring segments
    // unions their live branches, including overlaps during transitions.
    fn segments(&self) -> Vec<(Window, u32)> {
        let mut cuts = vec![f32::NEG_INFINITY, f32::INFINITY];
        for (_, ranges) in &self.branches {
            for r in ranges {
                cuts.extend([r.start, r.end]);
            }
        }
        cuts.sort_unstable_by(f32::total_cmp);
        cuts.dedup();
        let mut parts: Vec<_> = cuts
            .windows(2)
            .map(|w| {
                let mut mask = 0;
                for (i, (_, ranges)) in self.branches.iter().enumerate() {
                    if ranges.iter().any(|r| r.contains(&w[0])) {
                        mask |= 1u32 << i;
                    }
                }
                (w[0]..w[1], mask)
            })
            .collect();
        while parts.len() > 1 {
            let (at, pair) = parts
                .windows(2)
                .enumerate()
                .min_by_key(|(_, pair)| {
                    let a = pair[0].1;
                    let b = pair[1].1;
                    let union = (a | b).count_ones();
                    (union - a.count_ones().max(b.count_ones()), union)
                })
                .unwrap();
            let union = pair[0].1 | pair[1].1;
            if parts.len() <= MAX_VARIANTS && union != pair[0].1 && union != pair[1].1 {
                break;
            }
            let (right, mask) = parts.remove(at + 1);
            parts[at].0.end = right.end;
            parts[at].1 |= mask;
        }
        parts
    }

    fn prune(&self, live: u32) -> Option<Stage> {
        let mut module = self.module.clone();
        let f = &mut module.functions[self.function];
        for (i, (index, _)) in self.branches.iter().enumerate().rev() {
            if live & (1u32 << i) == 0 {
                // Naga requires a matching statement for every CallResult,
                // even for dead expressions awaiting compaction. Preserve
                // the type of the result when removing its enclosing block.
                let mut work = vec![&f.body[*index..=*index]];
                while let Some(block) = work.pop() {
                    for stmt in block {
                        match stmt {
                            S::Call {
                                function, result: Some(h), ..
                            } => {
                                f.expressions[*h] = E::ZeroValue(self.module.functions[*function].result.as_ref()?.ty);
                            }
                            S::Block(block) => work.push(block),
                            S::If { accept, reject, .. } => {
                                work.push(accept);
                                work.push(reject);
                            }
                            S::Loop { body, continuing, .. } => {
                                work.push(body);
                                work.push(continuing);
                            }
                            S::Switch { cases, .. } => work.extend(cases.iter().map(|c| &c.body[..])),
                            _ => {}
                        }
                    }
                }
                f.body.cull(*index..=*index);
            }
        }
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
        validator.validate(&module).ok()?;
        naga::compact::compact(&mut module, naga::compact::KeepUnused::No);
        let info = validator.validate(&module).ok()?;
        Some(Stage { module, info })
    }

    pub fn into_variants(self: Box<Self>) -> impl ExactSizeIterator<Item = Option<(Window, Vec<u32>)>> {
        let size = expressions(&self.module);
        self.segments().into_iter().map(move |(range, live)| {
            let stage = self.prune(live)?;
            // Avoid paying driver compilation and pipeline memory costs for
            // variants that removed less than a fifth of the original IR.
            if expressions(&stage.module) * 5 > size * 4 {
                return None;
            }
            Some((range, stage.spirv().ok()?))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dispatch(init: &str, offset: usize) -> Option<Plan> {
        let source = format!(
            r#"#version 450
            layout(location=0) out vec4 color;
            layout(set=0, binding=0) uniform Globals {{ vec2 shift; float time; }};
            void change(inout float v) {{ v += 2.; }}
            float first() {{ return shift.x; }}
            float middle() {{ return shift.y; }}
            float last() {{ return shift.x + shift.y; }}
            void main() {{
                {init}
                float a = 0.;
                if (t <= 1.) a = first();
                if (t > 1. && t < 3. || t >= 8.) a += middle();
                if (t >= 2. && t < 8.) a += last();
                color = vec4(a);
            }}"#
        );
        Plan::analyze(Stage::parse(naga::ShaderStage::Fragment, &source).unwrap(), 8, offset)
    }

    #[test]
    fn ranges_cover_overlaps_and_preserve_exact_float_edges() {
        let plan = dispatch("float t=time;", 8).unwrap();
        assert_eq!(plan.branches[0].1[0].end, 1.0f32.next_up());
        let parts = plan.segments();
        assert!(parts.len() <= MAX_VARIANTS);
        let mut removed = false;
        for (range, mask) in parts {
            let stage = plan.prune(mask).unwrap();
            stage.spirv().unwrap();
            let names: Vec<_> = stage.module.functions.iter().filter_map(|(_, f)| f.name.as_deref()).collect();
            for t in [-1., 1., 1.0f32.next_up(), 2., 3., 7.99, 8., 10.] {
                if !range.contains(&t) {
                    continue;
                }
                for (function, active) in [
                    ("first", t <= 1.),
                    ("middle", t > 1. && t < 3. || t >= 8.),
                    ("last", (2.0..8.0).contains(&t)),
                ] {
                    assert!(!active || names.contains(&function));
                    removed |= !names.contains(&function);
                }
            }
        }
        assert!(removed);
    }

    #[test]
    fn reject_mismatched_uniform_and_writable_or_indirect_time() {
        assert!(dispatch("float t=time;", 0).is_none());
        for init in [
            "float t=shift.x;",
            "float t=time+shift.y;",
            "float t=time; t = shift.y;",
            "float t=time; if(shift.x>0.) change(t);",
            "float t; if(shift.x>0.) t=time;",
        ] {
            assert!(dispatch(init, 8).is_none(), "accepted {}", init);
        }
    }
}
