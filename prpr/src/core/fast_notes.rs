//! Compact line-local data for decorative sprites with fixed local transforms.
//! The line itself may still move, rotate, scroll, change opacity or be mirrored.
//! Build lazily, after the parser has marked simultaneous notes.
use super::{AnimFloat, Note, NoteKind, RenderConfig, Resource};
use crate::config::Mods;
use macroquad::prelude::*;

#[derive(Clone)]
struct Sprite {
    time: f64,
    height: f64,
    speed: f64,
    position: Vec2,
    size: Vec2,
    tint: Color,
}

#[derive(Clone)]
struct Group {
    kind: NoteKind,
    multiple: bool,
    sprites: Vec<Sprite>,
}

#[derive(Clone, Default)]
pub(super) struct Decorations {
    sides: [Vec<Group>; 2],
}

fn fixed(anim: &AnimFloat) -> bool {
    anim.keyframes.len() <= 1 && anim.next.is_none()
}

impl Decorations {
    pub fn new(notes: &[Note]) -> Option<Self> {
        if notes.is_empty() {
            return None;
        }
        let mut result = Self::default();
        for note in notes {
            let obj = &note.object;
            // Only fake notes have no mutable judgement state. Holds, notes
            // with animations and mixed lines retain the general renderer.
            if !note.fake
                || matches!(note.kind, NoteKind::Hold { .. })
                || !obj.rotation.is_default()
                || !fixed(&obj.alpha)
                || !fixed(&obj.translation.0)
                || !fixed(&obj.translation.1)
                || !fixed(&obj.scale.0)
                || !fixed(&obj.scale.1)
            {
                return None;
            }
            let runs = &mut result.sides[note.above as usize];
            if runs
                .last()
                .is_none_or(|g| g.kind.order() != note.kind.order() || g.multiple != note.multiple_hint)
            {
                runs.push(Group {
                    kind: note.kind.clone(),
                    multiple: note.multiple_hint,
                    sprites: Vec::new(),
                });
            }
            let pos = obj.translation.now();
            let size = obj.scale.now_with_def(1., 1.);
            runs.last_mut().unwrap().sprites.push(Sprite {
                time: note.time,
                height: note.height,
                speed: note.speed,
                position: vec2(pos.x, pos.y),
                size: vec2(size.x, size.y),
                tint: Color {
                    a: obj.now_alpha(),
                    ..note.color
                },
            });
        }
        Some(result)
    }

    pub fn render(&self, res: &Resource, cfg: &RenderConfig<'_>, above: bool) -> bool {
        let ctrl = &cfg.ctrl_obj;
        let m = res.model_stack.last().unwrap();
        if cfg.appear_before.is_finite()
            || cfg.incline_sin != 0.
            || res.config.mods.intersects(Mods::FADE_IN | Mods::FADE_OUT)
            || !ctrl.alpha.is_default()
            || !ctrl.y.is_default()
            || !ctrl.size.is_default()
            || !ctrl.pos.is_default()
            || m.m31 != 0.
            || m.m32 != 0.
            || m.m33 != 1.
        {
            return false;
        }
        let x = vec2(m.m11, m.m21);
        let y = vec2(m.m12, m.m22);
        let origin = vec2(m.m13, m.m23);
        let mut buf = res.note_buffer.borrow_mut();
        let aspect = res.aspect_ratio as f64;
        let line_height = cfg.line_height / aspect;
        for group in &self.sides[above as usize] {
            let (style, scale) = if group.multiple && res.config.double_hint {
                let style = &res.res_pack.note_style_mh;
                (style, style.click.width() / res.res_pack.note_style.click.width() * res.note_width)
            } else {
                (&res.res_pack.note_style, res.note_width)
            };
            let tex = match group.kind {
                NoteKind::Click => *style.click,
                NoteKind::Flick => *style.flick,
                NoteKind::Drag => *style.drag,
                NoteKind::Hold { .. } => unreachable!(),
            };
            let order = group.kind.order();
            let basis_x = x * scale;
            let basis_y = y * (tex.height() * scale / tex.width());
            for n in &group.sprites {
                let delta = n.height / aspect * n.speed - line_height * n.speed;
                if !cfg.draw_below && (res.time >= n.time || delta <= -0.001) {
                    continue;
                }
                let center = x * n.position.x + y * (n.position.y / res.aspect_ratio + delta as f32) + origin;
                let half_y = if res.info.note_uniform_scale { basis_y * n.size.y } else { basis_y };
                let tint = Color {
                    a: n.tint.a * res.alpha,
                    ..n.tint
                };
                buf.push_rect(order, tex, center, basis_x * n.size.x, half_y, tint);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{AnimVector, HitSound, Keyframe, Object, Vector};
    use crate::judge::JudgeStatus;

    fn sprite(above: bool) -> Note {
        Note {
            object: Object {
                translation: AnimVector::fixed(Vector::new(0.125, -0.75)),
                alpha: AnimFloat::fixed(0.25),
                ..Default::default()
            },
            kind: NoteKind::Click,
            hitsound: HitSound::None,
            time: 1.0,
            height: 3.0,
            speed: 2.0,
            color: RED,
            fx_color: None,
            judge_area: 1.0,
            above,
            multiple_hint: false,
            fake: true,
            judge: JudgeStatus::NotJudged,
        }
    }

    #[test]
    fn static_sprites_keep_sides_tint_and_hint_order() {
        let mut notes = [sprite(true), sprite(true), sprite(false), sprite(true)];
        notes[1].multiple_hint = true;
        let cached = Decorations::new(&notes).unwrap();
        assert_eq!(cached.sides[0].len(), 1);
        let groups = &cached.sides[1];
        assert_eq!(groups.len(), 3);
        assert!(!groups[0].multiple && groups[1].multiple && !groups[2].multiple);
        let note = &groups[0].sprites[0];
        assert_eq!(note.position, vec2(0.125, -0.75));
        assert_eq!(note.size, Vec2::ONE);
        assert_eq!(note.tint, Color { a: 0.25, ..RED });
    }

    #[test]
    fn timed_visibility_tracks_boundary_rewind_and_restart() {
        let mut notes = [sprite(true), sprite(true), sprite(true)];
        for (n, (when, tween)) in notes.iter_mut().zip([(2., 0), (1., 0), (0.5, 2)]) {
            n.fake = false;
            n.object.alpha = AnimFloat::new(vec![Keyframe::new(0., 0., tween), Keyframe::new(when, 0.75, 0)]);
        }
        let mut cache = crate::core::JudgeLineCache::new(&mut notes);
        for (time, expected) in [(0.99, [0., 0.]), (1., [0., 0.75]), (3., [0.75, 0.75]), (1.5, [0., 0.75]), (0., [0., 0.])] {
            cache.update_appearances(&mut notes, time);
            assert_eq!([notes[0].object.now_alpha(), notes[1].object.now_alpha()], expected);
            assert_eq!(notes[2].object.alpha.time, 0., "a linear fade needs ordinary animation updates");
        }
        cache.update_appearances(&mut notes, 4.);
        cache.reset(&mut notes);
        assert_eq!(notes[0].object.now_alpha(), 0.);
        assert_eq!(notes[1].object.now_alpha(), 0.);
    }

    #[test]
    fn mixed_animated_or_judged_notes_use_the_general_path() {
        let mut note = sprite(true);
        note.fake = false;
        assert!(Decorations::new(&[sprite(true), note]).is_none());
        let mut hold = sprite(true);
        hold.kind = NoteKind::Hold {
            end_time: 2.,
            end_height: 4.,
        };
        assert!(Decorations::new(&[hold]).is_none());
        let mut animated = sprite(false);
        animated.object.alpha = AnimFloat::new(vec![Keyframe::new(0., 0., 0), Keyframe::new(0.5, 1., 0)]);
        assert!(Decorations::new(&[animated]).is_none());
        let mut chained = sprite(true);
        chained.object.scale.0.next = Some(Box::new(AnimFloat::fixed(0.5)));
        assert!(Decorations::new(&[chained]).is_none());
    }
}
