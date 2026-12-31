use super::{draw_background, ending::RecordUpdateState, game::GameMode, GameScene, NextScene, Scene};
use crate::{
    config::Config,
    core::{Resource, BOLD_FONT},
    ext::{poll_future, semi_black, semi_white, spawn_task, LocalTask, RectExt, SafeTexture, BLACK_TEXTURE},
    fs::FileSystem,
    info::ChartInfo,
    judge::Judge,
    scene::game::SimpleRecord,
    task::Task,
    time::TimeManager,
    ui::{clip_rounded_rect, rounded_rect_shadow, LoadingParams, ShadowConfig, Ui, PREFER_REDUCED_MOTION},
};
use ::rand::{seq::SliceRandom, thread_rng};
use anyhow::{Context, Result};
use macroquad::prelude::*;
use regex::Regex;
use std::sync::{atomic::Ordering, Arc};
use tracing::warn;

const BEFORE_TIME: f32 = 1.;
const FADE_IN_TIME: f32 = 0.6;

pub type UploadFn = Arc<dyn Fn(Vec<u8>) -> Task<Result<RecordUpdateState>>>;
pub type UpdateFn = Box<dyn FnMut(f64, &mut Resource, &mut Judge)>;
/// Save a local result and return the prior high score, including for guest play.
pub type SaveFn = Box<dyn Fn(SimpleRecord) -> Result<u32>>;

fn transition_time() -> Option<f32> {
    if PREFER_REDUCED_MOTION.load(Ordering::Relaxed) {
        None
    } else {
        Some(1.4)
    }
}

fn wait_time() -> f32 {
    if PREFER_REDUCED_MOTION.load(Ordering::Relaxed) {
        0.
    } else {
        0.4
    }
}

pub struct BasicPlayer {
    pub avatar: Option<SafeTexture>,
    pub id: i32,
    pub rks: f32,
    pub historic_best: u32,
}

pub struct LoadingScene {
    info: ChartInfo,
    background: SafeTexture,
    illustration: SafeTexture,
    pub load_task: LocalTask<Result<GameScene>>,
    next_scene: Option<NextScene>,
    finish_time: f32,
    target: Option<RenderTarget>,
    charter: String,

    theme_color: Color,
    use_black: bool,
}

// Snapshot framebuffer pixels (including high DPI) and the device limit on
// the render thread. Background image work must not query macroquad.
struct CoverTarget {
    screen: (u32, u32),
    limit: u32,
}

impl CoverTarget {
    fn current() -> Self {
        // SAFETY: called while polling a local scene on the render thread.
        // No context reference survives this statement or crosses an await.
        let (width, height) = unsafe { get_internal_gl() }.quad_context.screen_size();
        let max_texture = miniquad::max_texture_size();
        Self {
            screen: (width as u32, height as u32),
            limit: if max_texture == 0 {
                u16::MAX as u32
            } else {
                max_texture.min(u16::MAX as u32)
            },
        }
    }

    fn dimensions(&self, width: u32, height: u32) -> (u32, u32) {
        // CropCenter fills both axes. Keep 12.5% headroom for transitions
        // and do not shrink to a transient zero-sized window.
        let (sw, sh) = self.screen;
        let fill = if sw == 0 || sh == 0 {
            1.
        } else {
            (sw as f64 / width as f64).max(sh as f64 / height as f64) * 1.125
        };
        let scale = fill.min(1.).min(self.limit as f64 / width.max(height) as f64);
        let scaled = |n: u32| ((n as f64 * scale).round() as u32).max(1);
        (scaled(width), scaled(height))
    }
}

struct PreparedCover {
    cover: image::RgbaImage,
    blurred: Vec<u8>,
    color: [u8; 3],
}

fn prepare_cover(bytes: Vec<u8>, target: CoverTarget) -> Result<PreparedCover> {
    let mut image = image::load_from_memory(&bytes).context("Failed to decode image")?;
    drop(bytes);
    let (w, h) = target.dimensions(image.width(), image.height());
    let scale = w.max(h) as f32 / image.width().max(image.height()) as f32;
    if (w, h) != (image.width(), image.height()) {
        image = image.thumbnail_exact(w, h);
    }

    let cover = image.into_rgba8();
    // fastblur owns a vector of triples. Preserve the original alpha only on
    // the sharp cover and keep the background opaque, as before.
    let mut rgb: Vec<[u8; 3]> = cover.pixels().map(|p| [p[0], p[1], p[2]]).collect();
    let color = color_thief::get_palette(rgb.as_flattened(), color_thief::ColorFormat::Rgb, 10, 2)?[0];
    fastblur::gaussian_blur(&mut rgb, w as usize, h as usize, 50. * scale);
    let mut blurred = Vec::with_capacity(cover.len());
    for [r, g, b] in rgb {
        blurred.extend_from_slice(&[r, g, b, 255]);
    }
    Ok(PreparedCover {
        cover,
        blurred,
        color: [color.r, color.g, color.b],
    })
}

impl LoadingScene {
    /// Target dimensions for a local chart cover. Call only on the render thread.
    pub fn cover_size(width: u32, height: u32) -> (u32, u32) {
        CoverTarget::current().dimensions(width, height)
    }

    pub async fn load(fs: &mut dyn FileSystem, path: &str) -> Result<(SafeTexture, SafeTexture, Color)> {
        let bytes = fs.load_file(path).await?;
        let target = CoverTarget::current();
        let PreparedCover {
            cover,
            blurred,
            color: [r, g, b],
        } = spawn_task(move || prepare_cover(bytes, target)).await?;
        let (w, h) = cover.dimensions();
        Ok((
            Texture2D::from_rgba8(w as _, h as _, &cover).into(),
            Texture2D::from_rgba8(w as _, h as _, &blurred).into(),
            Color::from_rgba(r, g, b, 255),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn new(
        mode: GameMode,
        mut info: ChartInfo,
        config: Config,
        mut fs: Box<dyn FileSystem>,
        player: Option<BasicPlayer>,
        upload_fn: Option<UploadFn>,
        update_fn: Option<UpdateFn>,
        save_fn: Option<SaveFn>,

        preloaded: Option<(SafeTexture, SafeTexture, Color)>,
    ) -> Result<Self> {
        let (background, theme_color) = match preloaded {
            Some((ill, bg, color)) => (Some((ill, bg)), color),
            None => match Self::load(fs.as_mut(), &info.illustration).await {
                Ok((ill, bg, color)) => (Some((ill, bg)), color),
                Err(err) => {
                    warn!("failed to load background: {err:?}");
                    (None, WHITE)
                }
            },
        };
        let use_black = (theme_color.r * 0.299 + theme_color.g * 0.587 + theme_color.b * 0.114) > 186. / 255.;
        let (illustration, background) = background.unwrap_or_else(|| (BLACK_TEXTURE.clone(), BLACK_TEXTURE.clone()));
        if info.tip.is_none() {
            info.tip = Some(crate::config::TIPS.choose(&mut thread_rng()).unwrap().to_owned());
        }
        let future =
            Box::pin(GameScene::new(mode, info.clone(), config, fs, player, background.clone(), illustration.clone(), upload_fn, update_fn, save_fn));
        let charter = Regex::new(r"\[!:[0-9]+:([^:]*)\]").unwrap().replace_all(&info.charter, "$1").to_string();

        Ok(Self {
            info,
            background,
            illustration,
            load_task: Some(future),
            next_scene: None,
            finish_time: f32::INFINITY,
            target: None,
            charter,

            theme_color,
            use_black,
        })
    }
}

impl Scene for LoadingScene {
    fn enter(&mut self, tm: &mut TimeManager, target: Option<RenderTarget>) -> Result<()> {
        self.target = target;
        tm.reset();
        Ok(())
    }

    fn pause(&mut self, tm: &mut TimeManager) -> Result<()> {
        tm.pause();
        Ok(())
    }

    fn resume(&mut self, tm: &mut TimeManager) -> Result<()> {
        tm.resume();
        Ok(())
    }

    fn update(&mut self, tm: &mut TimeManager) -> Result<()> {
        if let Some(future) = self.load_task.as_mut() {
            loop {
                match poll_future(future.as_mut()) {
                    None => {
                        if self.target.is_none() {
                            break;
                        }
                        std::thread::yield_now();
                    }
                    Some(game_scene) => {
                        self.load_task = None;
                        self.next_scene =
                            Some(game_scene.map_or_else(|e| NextScene::PopWithResult(Box::new(e)), |it| NextScene::Replace(Box::new(it))));
                        self.finish_time = tm.now() as f32 + BEFORE_TIME;
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    fn render(&mut self, tm: &mut TimeManager, ui: &mut Ui) -> Result<()> {
        let mut cam = ui.camera();
        let asp = -cam.zoom.y;
        let top = 1. / asp;
        let t = tm.now() as f32;
        cam.render_target = self.target;
        set_camera(&cam);
        draw_background(*self.background);

        ui.alpha((t / FADE_IN_TIME).min(1.), |ui| {
            let dx = if t > self.finish_time {
                transition_time().map_or(1., |tt| {
                    let p = ((t - self.finish_time) / tt).min(1.);
                    p.powi(3) * 2.
                })
            } else {
                0.
            };

            ui.dx(-dx);

            let r = Rect::default().nonuniform_feather(0.65, top * 0.7);
            let config = ShadowConfig {
                radius: 0.008,
                ..Default::default()
            };
            let bar_height = 0.16;
            let ir = Rect { h: r.h - bar_height, ..r };

            let (main, sub) = Ui::main_sub_colors(self.use_black, 1.);

            rounded_rect_shadow(ui, r, &config);
            clip_rounded_rect(ui, r, config.radius, |ui| {
                ui.fill_rect(r, Color { a: 0.6, ..self.theme_color });
                ui.fill_rect(ir, (*self.illustration, ir));
                ui.fill_rect(ir, (semi_black(0.5), (ir.x, ir.bottom()), Color::default(), (ir.x, ir.y)));
            });

            let ct = ir.bottom() + bar_height / 2.;
            let lf = r.x + 0.04;
            let rt = r.x + r.w * 0.65;
            let mw = rt - lf - 0.02;
            ui.text(&self.info.name)
                .pos(lf, ct)
                .anchor(0., 1.)
                .size(0.7)
                .color(main)
                .max_width(mw)
                .draw();
            ui.text(&self.info.composer)
                .pos(lf, ct + 0.012)
                .anchor(0., 0.)
                .size(0.4)
                .color(sub)
                .max_width(mw)
                .draw();

            let lf = rt + 0.03;
            let dy = bar_height / 6.;
            let size = 0.45;
            ui.text("Chart")
                .pos(lf, ct - dy)
                .anchor(0., 0.5)
                .no_baseline()
                .size(size)
                .color(sub)
                .draw_using(&BOLD_FONT);
            ui.text("Cover")
                .pos(lf, ct + dy)
                .anchor(0., 0.5)
                .no_baseline()
                .size(size)
                .color(sub)
                .draw_using(&BOLD_FONT);

            let lf = lf + 0.12;
            let mw = r.right() - lf - 0.01;
            ui.text(&self.charter)
                .pos(lf, ct - dy)
                .anchor(0., 0.5)
                .no_baseline()
                .size(size)
                .color(main)
                .max_width(mw)
                .draw();
            ui.text(&self.info.illustrator)
                .pos(lf, ct + dy)
                .anchor(0., 0.5)
                .no_baseline()
                .size(size)
                .color(main)
                .max_width(mw)
                .draw();

            let r = 0.07;
            ui.loading(
                1. - r,
                top - r,
                t,
                if t > self.finish_time {
                    let p = ((t - self.finish_time) / 0.4).min(1.);
                    semi_white((1. - p).powi(3))
                } else {
                    WHITE
                },
                LoadingParams {
                    radius: 0.04,
                    width: 0.01,
                    ..Default::default()
                },
            );

            ui.text(self.info.tip.as_ref().unwrap())
                .pos(-0.95, top - 0.05)
                .anchor(0., 1.)
                .size(0.47)
                .color(WHITE)
                .draw();
        });

        Ok(())
    }

    fn next_scene(&mut self, tm: &mut TimeManager) -> NextScene {
        if matches!(self.next_scene, Some(NextScene::PopWithResult(_))) {
            return self.next_scene.take().unwrap();
        }
        if tm.now() as f32 > self.finish_time + transition_time().unwrap_or_default() + wait_time() {
            if let Some(scene) = self.next_scene.take() {
                return scene;
            }
        }
        NextScene::None
    }
}

#[cfg(test)]
mod tests {
    use super::CoverTarget;

    #[test]
    fn cover_size_keeps_crop_resolution_without_upscaling() {
        let target = CoverTarget {
            screen: (1920, 1080),
            limit: 8192,
        };
        assert_eq!(target.dimensions(6016, 3384), (2160, 1215));
        assert_eq!(target.dimensions(4000, 4000), (2160, 2160));
        assert_eq!(target.dimensions(6000, 2000), (3645, 1215));
        assert_eq!(target.dimensions(1600, 900), (1600, 900));
        let capped = CoverTarget { limit: 4096, ..target };
        assert_eq!(capped.dimensions(3000, 6000), (2048, 4096));
        let minimized = CoverTarget { screen: (0, 0), ..capped };
        assert_eq!(minimized.dimensions(1920, 1080), (1920, 1080));
    }
}
