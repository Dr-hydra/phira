use super::{chart::ChartSettings, BpmList, CtrlObject, JudgeLine, Matrix, Object, Point, Resource, Vector};
pub use crate::{
    config::Mods,
    judge::{HitSound, JudgeStatus, LIMIT_BAD},
    parse::RPE_HEIGHT,
};
use macroquad::prelude::*;

const HOLD_PARTICLE_INTERVAL: f64 = 0.15;
const FADEOUT_TIME: f64 = 0.16;
const BAD_TIME: f64 = 0.5;

#[derive(Clone, Debug)]
pub enum NoteKind {
    Click,
    Hold { end_time: f64, end_height: f64 },
    Flick,
    Drag,
}

impl NoteKind {
    pub fn order(&self) -> i8 {
        match self {
            Self::Hold { .. } => 0,
            Self::Drag => 1,
            Self::Click => 2,
            Self::Flick => 3,
        }
    }
}

pub struct Note {
    pub object: Object,
    pub kind: NoteKind,
    pub hitsound: HitSound,
    pub time: f64,
    pub height: f64,
    pub speed: f64,
    pub color: Color,
    pub fx_color: Option<Color>,
    pub judge_area: f32,

    /// From the other side of the line
    pub above: bool,
    pub multiple_hint: bool,
    pub fake: bool,
    pub judge: JudgeStatus,
}

pub struct RenderConfig<'a> {
    pub settings: &'a ChartSettings,
    pub ctrl_obj: &'a mut CtrlObject,
    pub line_height: f64,
    pub appear_before: f64,
    pub draw_below: bool,
    pub incline_sin: f32,
}

#[cfg(any(target_os = "windows", target_os = "android", all(target_os = "linux", not(target_env = "ohos"))))]
#[inline]
fn affine(m: &Matrix) -> bool {
    m.m31 == 0. && m.m32 == 0. && m.m33 == 1.
}

#[cfg(any(target_os = "windows", target_os = "android", all(target_os = "linux", not(target_env = "ohos"))))]
#[inline]
fn note_axes(parent: &Matrix, tr: Vector, scale: Vector, angle: f32, half_size: Vec2) -> (Vec2, Vec2, Vec2) {
    let x = vec2(parent.m11, parent.m21);
    let y = vec2(parent.m12, parent.m22);
    let center = x * tr.x + y * tr.y + vec2(parent.m13, parent.m23);
    if angle == 0. {
        return (center, x * (scale.x * half_size.x), y * (scale.y * half_size.y));
    }
    // Match Object::now_rotation().append_nonuniform_scaling(): local
    // rotation comes before scale, even when the two scales differ.
    let (sin, cos) = angle.to_radians().sin_cos();
    let half_x = (x * (scale.x * cos) + y * (scale.y * sin)) * half_size.x;
    let half_y = (y * (scale.y * cos) - x * (scale.x * sin)) * half_size.y;
    (center, half_x, half_y)
}

#[allow(clippy::too_many_arguments)]
fn draw_tex(res: &Resource, texture: Texture2D, order: i8, x: f32, y: f32, color: Color, mut params: DrawTextureParams, clip: bool) {
    let Vec2 { x: w, y: h } = params.dest_size.unwrap();
    if h < 0. {
        return;
    }
    let mut p = [Point::new(x, y), Point::new(x + w, y), Point::new(x + w, y + h), Point::new(x, y + h)];
    if clip {
        if y + h <= 0. {
            return;
        }
        if y <= 0. {
            let r = -y / (y + h);
            p[0].y = 0.;
            p[1].y = 0.;
            let mut source = params.source.unwrap_or_else(|| Rect::new(0., 0., 1., 1.));
            source.y += source.h * r;
            params.source = Some(source);
        }
    }
    #[cfg(any(target_os = "windows", target_os = "android", all(target_os = "linux", not(target_env = "ohos"))))]
    {
        let parent = res.model_stack.last().unwrap();
        if affine(parent) {
            let tr = (p[0].coords + p[2].coords) * 0.5;
            let half_size = vec2(if params.flip_x { -w } else { w }, p[2].y - p[0].y) * 0.5;
            let (center, half_x, half_y) = note_axes(parent, tr, Vector::new(1., 1.), 0., half_size);
            let uv = params.source.unwrap_or_else(|| Rect::new(0., 0., 1., 1.));
            res.note_buffer
                .borrow_mut()
                .push_region(order, texture, center, half_x, half_y, color, uv);
            return;
        }
    }
    params.flip_y = true;
    draw_tex_pts(res, texture, order, p, color, params);
}
fn draw_tex_pts(res: &Resource, texture: Texture2D, order: i8, p: [Point; 4], color: Color, params: DrawTextureParams) {
    let mut p = p.map(|it| res.world_to_screen(it));
    if p[0].x.min(p[1].x.min(p[2].x.min(p[3].x))) > 1.
        || p[0].x.max(p[1].x.max(p[2].x.max(p[3].x))) < -1.
        || p[0].y.min(p[1].y.min(p[2].y.min(p[3].y))) > 1.
        || p[0].y.max(p[1].y.max(p[2].y.max(p[3].y))) < -1.
    {
        return;
    }
    let Rect { x: sx, y: sy, w: sw, h: sh } = params.source.unwrap_or(Rect { x: 0., y: 0., w: 1., h: 1. });

    if params.flip_x {
        p.swap(0, 1);
        p.swap(2, 3);
    }
    if params.flip_y {
        p.swap(0, 3);
        p.swap(1, 2);
    }

    #[rustfmt::skip]
    let vertices = [
        Vertex::new(p[0].x, p[0].y, 0., sx     , sy     , color),
        Vertex::new(p[1].x, p[1].y, 0., sx + sw, sy     , color),
        Vertex::new(p[2].x, p[2].y, 0., sx + sw, sy + sh, color),
        Vertex::new(p[3].x, p[3].y, 0., sx     , sy + sh, color),
    ];
    res.note_buffer.borrow_mut().push(order, texture, vertices);
}

fn draw_center(res: &Resource, tex: Texture2D, order: i8, scale: f32, color: Color) {
    let hf = vec2(scale, tex.height() * scale / tex.width());
    draw_tex(
        res,
        tex,
        order,
        -hf.x,
        -hf.y,
        color,
        DrawTextureParams {
            dest_size: Some(hf * 2.),
            ..Default::default()
        },
        false,
    );
}

impl Note {
    pub fn rotation(&self, line: &JudgeLine) -> f32 {
        line.object.rotation.now() + if self.above { 0. } else { 180. }
    }

    pub fn plain(&self) -> bool {
        !self.fake && !matches!(self.kind, NoteKind::Hold { .. }) && self.object.translation.1.keyframes.len() <= 1
        // && self.ctrl_obj.is_default()
    }

    pub fn update(&mut self, res: &mut Resource, parent_rot: f32, parent_tr: &Matrix, ctrl_obj: &mut CtrlObject, line_height: f64) {
        self.object.set_time(res.time);
        if let Some(color) = if let JudgeStatus::Hold(perfect, at, ..) = &mut self.judge {
            if res.time > *at {
                *at += HOLD_PARTICLE_INTERVAL / res.config.speed as f64;
                Some(self.fx_color.unwrap_or_else(|| {
                    if *perfect {
                        res.res_pack.info.fx_perfect()
                    } else {
                        res.res_pack.info.fx_good()
                    }
                }))
            } else {
                None
            }
        } else {
            None
        } {
            self.init_ctrl_obj(ctrl_obj, line_height);
            res.with_model(parent_tr * self.now_transform(res, ctrl_obj, 0., 0.), |res| {
                res.emit_at_origin(parent_rot + if self.above { 0. } else { 180. }, color)
            });
        }
    }

    pub fn dead(&self) -> bool {
        (!matches!(self.kind, NoteKind::Hold { .. }) || matches!(self.judge, JudgeStatus::Judged)) && self.object.dead()
        // && self.ctrl_obj.dead()
    }

    fn init_ctrl_obj(&self, ctrl_obj: &mut CtrlObject, line_height: f64) {
        ctrl_obj.set_height((self.height - line_height + self.object.translation.1.now() as f64 / self.speed) * RPE_HEIGHT as f64 / 2.);
    }

    #[inline]
    fn transform_parts(&self, res: &Resource, ctrl_obj: &CtrlObject, base: f32, incline_sin: f32) -> (Vector, Vector) {
        let mut tr = self.object.translation.now();
        let incline_val = 1. - incline_sin * (base * res.aspect_ratio + tr.y) * RPE_HEIGHT / 2. / 360.;
        tr.y /= res.aspect_ratio;
        tr.x *= if matches!(self.kind, NoteKind::Hold { .. }) {
            1.
        } else {
            incline_val * ctrl_obj.pos.now_opt().unwrap_or(1.)
        };
        tr.y += base;
        let ctrl_size = ctrl_obj.size.now_opt().unwrap_or(1.0);
        let sx = self.object.scale.0.now_opt().unwrap_or(1.0) * ctrl_size;
        let sy = if res.info.note_uniform_scale {
            self.object.scale.1.now_opt().unwrap_or(1.0) * ctrl_size
        } else {
            1.0
        };
        (tr, Vector::new(sx, sy))
    }

    pub fn now_transform(&self, res: &Resource, ctrl_obj: &CtrlObject, base: f32, incline_sin: f32) -> Matrix {
        let (tr, scale) = self.transform_parts(res, ctrl_obj, base, incline_sin);
        self.object.now_rotation().append_nonuniform_scaling(&scale).append_translation(&tr)
    }

    pub fn render(&self, res: &mut Resource, config: &mut RenderConfig, bpm_list: &mut BpmList) {
        if matches!(self.judge, JudgeStatus::Judged) && !matches!(self.kind, NoteKind::Hold { .. }) {
            return;
        }
        let alpha = self.object.now_alpha();
        if alpha == 0. && !matches!(self.kind, NoteKind::Hold { .. }) {
            return;
        }
        if config.appear_before.is_finite() {
            // TODO optimize
            let beat = bpm_list.beat(self.time);
            let time = bpm_list.time_beats(beat - config.appear_before);
            if time > res.time {
                return;
            }
        }
        let scale = (if res.config.double_hint && self.multiple_hint {
            res.res_pack.note_style_mh.click.width() / res.res_pack.note_style.click.width()
        } else {
            1.0
        }) * res.note_width;
        let ctrl_obj = &mut config.ctrl_obj;
        self.init_ctrl_obj(ctrl_obj, config.line_height);
        let mut color = Color { a: alpha, ..self.color };
        color.a *= res.alpha * ctrl_obj.alpha.now_opt().unwrap_or(1.);
        let spd = self.speed * ctrl_obj.y.now_opt().unwrap_or(1.) as f64;

        let line_height = config.line_height / res.aspect_ratio as f64 * spd;
        let height = self.height / res.aspect_ratio as f64 * spd;

        let base = height - line_height;
        let cover_base = if !config.settings.hold_partial_cover {
            height - line_height
        } else {
            match self.kind {
                NoteKind::Hold { end_time: _, end_height } => {
                    let end_height = end_height / res.aspect_ratio as f64 * spd;
                    end_height - line_height
                }
                _ => height - line_height,
            }
        };

        if !config.draw_below
            && (((res.time - FADEOUT_TIME >= self.time || self.fake && res.time >= self.time) && !matches!(self.kind, NoteKind::Hold { .. }))
                || (self.time > res.time && cover_base <= -0.001))
        {
            return;
        }
        let order = self.kind.order();
        let style = if res.config.double_hint && self.multiple_hint {
            &res.res_pack.note_style_mh
        } else {
            &res.res_pack.note_style
        };
        let mod_alpha = if res.config.has_mod(Mods::FADE_OUT) {
            ((self.time - res.time - LIMIT_BAD) / LIMIT_BAD).clamp(0., 1.)
        } else if res.config.has_mod(Mods::FADE_IN) {
            (1. - (self.time - res.time - LIMIT_BAD) / LIMIT_BAD).clamp(0., 1.)
        } else {
            1.
        };
        let draw = |res: &mut Resource, tex: Texture2D| {
            let mut color = color;
            if !config.draw_below {
                let alpha = (self.time - res.time).min(0.) / FADEOUT_TIME + 1.;
                color.a *= if self.fake && res.time >= self.time { 0. } else { alpha as f32 };
            }
            color.a *= mod_alpha as f32;
            #[cfg(any(target_os = "windows", target_os = "android", all(target_os = "linux", not(target_env = "ohos"))))]
            {
                let parent = res.model_stack.last().unwrap();
                if affine(parent) {
                    let half_size = vec2(scale, tex.height() * scale / tex.width());
                    if half_size.y < 0. {
                        return;
                    }
                    let (tr, axes) = self.transform_parts(res, ctrl_obj, base as f32, config.incline_sin);
                    let (center, half_x, half_y) = note_axes(parent, tr, axes, self.object.rotation.now(), half_size);
                    res.note_buffer.borrow_mut().push_rect(order, tex, center, half_x, half_y, color);
                    return;
                }
            }
            res.with_model(self.now_transform(res, ctrl_obj, base as f32, config.incline_sin), |res| {
                draw_center(res, tex, order, scale, color);
            });
        };
        match self.kind {
            NoteKind::Click => {
                draw(res, *style.click);
            }
            NoteKind::Hold { end_time, end_height } => {
                res.with_model(self.now_transform(res, ctrl_obj, 0., 0.), |res| {
                    let style = if res.config.double_hint && self.multiple_hint {
                        &res.res_pack.note_style_mh
                    } else {
                        &res.res_pack.note_style
                    };
                    if matches!(self.judge, JudgeStatus::Judged) {
                        // miss
                        color.a *= 0.5;
                    }
                    if res.time >= end_time {
                        return;
                    }
                    let end_height = end_height / res.aspect_ratio as f64 * spd;
                    color.a *= mod_alpha as f32;

                    let h = if self.time <= res.time { line_height } else { height };
                    let bottom = (h - line_height) as f32;
                    let top = (end_height - line_height) as f32;
                    let tex = &style.hold;
                    let ratio = style.hold_ratio();
                    // body
                    // TODO (end_height - height) is not always total height
                    draw_tex(
                        res,
                        **(if res.res_pack.info.hold_repeat {
                            style.hold_body.as_ref().unwrap()
                        } else {
                            tex
                        }),
                        order,
                        -scale,
                        bottom,
                        color,
                        DrawTextureParams {
                            source: Some({
                                if res.res_pack.info.hold_repeat {
                                    let hold_body = style.hold_body.as_ref().unwrap();
                                    let width = hold_body.width();
                                    let height = hold_body.height();
                                    Rect::new(0., 0., 1., (top - bottom) / scale / 2. * width / height)
                                } else {
                                    style.hold_body_rect()
                                }
                            }),
                            dest_size: Some(vec2(scale * 2., top - bottom)),
                            ..Default::default()
                        },
                        false,
                    );
                    // head
                    if res.time < self.time || res.res_pack.info.hold_keep_head {
                        let r = style.hold_head_rect();
                        let hf = vec2(scale, r.h / r.w * scale * ratio);
                        draw_tex(
                            res,
                            **tex,
                            order,
                            -scale,
                            bottom - if res.res_pack.info.hold_compact { hf.y } else { hf.y * 2. },
                            color,
                            DrawTextureParams {
                                source: Some(r),
                                dest_size: Some(hf * 2.),
                                ..Default::default()
                            },
                            false,
                        );
                    }
                    // tail
                    let r = style.hold_tail_rect();
                    let hf = vec2(scale, r.h / r.w * scale * ratio);
                    draw_tex(
                        res,
                        **tex,
                        order,
                        -scale,
                        top - if res.res_pack.info.hold_compact { hf.y } else { 0. },
                        color,
                        DrawTextureParams {
                            source: Some(r),
                            dest_size: Some(hf * 2.),
                            ..Default::default()
                        },
                        false,
                    );
                });
            }
            NoteKind::Flick => {
                draw(res, *style.flick);
            }
            NoteKind::Drag => {
                draw(res, *style.drag);
            }
        }
    }
}

pub struct BadNote {
    pub time: f64,
    pub kind: NoteKind,
    pub matrix: Matrix,
}

impl BadNote {
    pub fn render(&self, res: &mut Resource) -> bool {
        if res.time > self.time + BAD_TIME {
            return false;
        }
        res.with_model(self.matrix, |res| {
            let style = &res.res_pack.note_style;
            draw_center(
                res,
                match &self.kind {
                    NoteKind::Click => *style.click,
                    NoteKind::Drag => *style.drag,
                    NoteKind::Flick => *style.flick,
                    _ => unreachable!(),
                },
                self.kind.order(),
                res.note_width,
                Color::new(0.423529, 0.262745, 0.262745, ((self.time - res.time).max(-1.) / BAD_TIME + 1.) as f32),
            );
        });
        true
    }
}

#[cfg(all(
    test,
    any(target_os = "windows", target_os = "android", all(target_os = "linux", not(target_env = "ohos")))
))]
mod tests {
    use super::*;

    #[test]
    fn instance_axes_match_matrix_path_with_mirroring_and_nonuniform_scale() {
        let parent = Matrix::new(0.8, -0.6, 0.2, -0.6, -0.8, 0.1, 0., 0., 1.);
        let tr = Vector::new(-0.35, 0.5);
        let scale = Vector::new(-1.2, 0.65);
        let size = vec2(0.15, 0.045);
        for angle in [0., 36., -106.] {
            let (center, half_x, half_y) = note_axes(&parent, tr, scale, angle, size);
            let transform = parent
                * nalgebra::Rotation2::new(angle.to_radians())
                    .to_homogeneous()
                    .append_nonuniform_scaling(&scale)
                    .append_translation(&tr);
            for (x, y) in [(-1., 1.), (1., 1.), (1., -1.), (-1., -1.)] {
                let expected = transform.transform_point(&Point::new(x * size.x, y * size.y));
                let actual = center + half_x * x + half_y * y;
                assert!((actual - vec2(expected.x, expected.y)).length() < 1e-6);
            }
        }
        let mut projective = parent;
        projective.m32 = 0.2;
        assert!(!affine(&projective));
    }
}
