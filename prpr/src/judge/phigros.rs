//! Manual timing rules. Times in the windows below are wall-clock seconds.
//! Positions use the same chart units as the Phigros chart importer.
use super::{button_to_id, Judge, JudgeMode, JudgeStatus, Judgement, Judgements, Pending, TOUCHES};
use crate::core::{Chart, JudgeLine, Matrix, Note, NoteKind, Point, Resource, Vector};
use macroquad::prelude::{get_frame_time, is_mouse_button_down, mouse_position, touches, MouseButton, Touch, TouchPhase};
use std::mem;

#[cfg(test)]
mod tests;

const UNIT: f32 = 2. * 9. / 160.;
const PRESS_RADIUS: f32 = 1.9;
const SWIPE_RADIUS: f32 = 2.1;
const CHORD: f32 = 0.010;
const DRAG: f32 = 0.100;
const CATCH_LEAD: f32 = 0.005;
const HOLD_TAIL: f64 = 0.220;
const RELEASE_FRAMES: u8 = 3;

#[derive(Clone, Copy)]
struct Windows {
    perfect: f32,
    good: f32,
    bad: f32,
}

impl Windows {
    const NORMAL: Self = Self {
        perfect: 0.080,
        good: 0.180,
        bad: 0.220,
    };

    fn challenge(half_frame: f64) -> Self {
        let half_frame = half_frame as f32;
        Self {
            perfect: 0.040 + half_frame,
            good: 0.090 + half_frame,
            bad: 0.140 + half_frame,
        }
    }

    fn flick(self) -> f32 {
        self.perfect * 1.75
    }

    // Positive lead means an early input. Only the early side has a Bad band.
    fn accepts_press(self, lead: f32, dx: f32) -> bool {
        let edge = (dx - 0.9).max(0.) * self.perfect * 0.5;
        dx < PRESS_RADIUS && lead > -self.good && lead < self.bad && lead <= self.bad - edge
    }

    fn press(self, lead: f32, hold: bool) -> Option<Judgement> {
        if lead.abs() < self.perfect {
            Some(Judgement::Perfect)
        } else if lead.abs() < self.good {
            Some(Judgement::Good)
        } else if !hold && lead >= self.good && lead < self.bad {
            Some(Judgement::Bad)
        } else {
            None
        }
    }
}

#[derive(Default)]
struct FrameHistory {
    samples: [f64; 10],
    next: usize,
    count: usize,
}

// Population standard deviation of signed head offsets, accumulated online.
// Catch notes and misses have no measured press and must not add zero samples.
#[derive(Default)]
struct Timing {
    count: u32,
    mean: f64,
    m2: f64,
}

impl Timing {
    fn add(&mut self, offset: f64) {
        self.count += 1;
        let delta = offset - self.mean;
        self.mean += delta / f64::from(self.count);
        self.m2 += delta * (offset - self.mean);
    }

    fn std_dev(&self) -> f64 {
        (self.m2 / f64::from(self.count.max(1))).max(0.).sqrt()
    }
}

impl FrameHistory {
    fn push(&mut self, dt: f64) -> f64 {
        if dt.is_finite() && dt > 0. {
            self.samples[self.next] = dt;
            self.next = (self.next + 1) % self.samples.len();
            self.count = (self.count + 1).min(self.samples.len());
        }
        self.samples.iter().sum::<f64>() / (2 * self.count.max(1)) as f64
    }
}

#[derive(Clone, Copy)]
struct Frame {
    time: f64,
    speed: f64,
    windows: Windows,
}

impl Frame {
    // Phigros compares single-precision song and note clocks. Rounding only
    // after subtraction changes which side of the 10 ms tie a drag falls on.
    fn lead(self, note: &Note) -> f32 {
        (note.time as f32 - self.time as f32) / self.speed as f32
    }

    fn in_press_window(self, note: &Note) -> bool {
        let now = self.time as f32;
        let at = note.time as f32;
        let speed = self.speed as f32;
        at > now - self.windows.good * speed && at < now + self.windows.bad * speed
    }
}

// Keep the order of finger-down events. A pointer may begin and end in one
// render frame, or have many move events before one position is sampled.
struct Finger {
    id: u64,
    point: Point,
    previous: Point,
    movement: Vector,
    press: Option<Point>,
    stopped: bool,
    flick: bool,
}

impl Finger {
    fn new(id: u64, point: Point, pressed: bool) -> Self {
        Self {
            id,
            point,
            previous: point,
            movement: Vector::zeros(),
            press: pressed.then_some(point),
            stopped: true,
            flick: false,
        }
    }

    fn sample(&mut self, point: Point, seconds: f32, dpi: u32) {
        // Two frame intervals smooth out high-frequency digitizer noise.
        let movement = (point - self.previous) / UNIT;
        self.previous = self.point;
        self.point = point;
        let last = mem::replace(&mut self.movement, movement);
        let projection = last.try_normalize(0.1).map_or(0., |direction| movement.dot(&direction));
        let threshold = 0.06 * (if dpi == 0 { 380 } else { dpi }) as f32 / 380. * (60. * seconds);
        if self.stopped || projection < threshold {
            self.flick = movement.norm_squared() >= (threshold * 5.).powi(2);
            self.stopped = !self.flick;
        }
    }
}

#[derive(Default)]
struct Input {
    fingers: Vec<Finger>,
    keys_pressed: u32,
    keys_held: u32,
}

impl Input {
    fn read(&mut self, res: &Resource, dt: f32) {
        let mut snapshot = touches();
        if is_mouse_button_down(MouseButton::Left) {
            snapshot.push(Touch {
                id: button_to_id(MouseButton::Left),
                position: mouse_position().into(),
                time: f64::NEG_INFINITY,
                phase: TouchPhase::Moved,
            });
        }
        let transform = Judge::touch_transform(res.config.flip_x());
        let position = |touch: &Touch| {
            let mut touch = touch.clone();
            transform(&mut touch);
            Point::new(touch.position.x, -touch.position.y)
        };
        TOUCHES.with(|state| {
            let state = state.borrow();
            self.keys_pressed = if res.config.use_keyboard { state.keys_down } else { 0 };
            self.keys_held = if res.config.use_keyboard {
                self.keys_held.saturating_add_signed(state.key_delta)
            } else {
                0
            };
            self.sync(&state.touches, &snapshot, dt, res.dpi, position);
        });
    }

    fn sync(&mut self, events: &[Touch], snapshot: &[Touch], dt: f32, dpi: u32, position: impl Fn(&Touch) -> Point) {
        self.fingers.retain_mut(|finger| {
            finger.press = None;
            snapshot
                .iter()
                .any(|t| t.id == finger.id && !matches!(t.phase, TouchPhase::Ended | TouchPhase::Cancelled))
        });
        for touch in events.iter().filter(|t| t.phase == TouchPhase::Started) {
            self.fingers.retain(|f| f.id != touch.id);
            self.fingers.push(Finger::new(touch.id, position(touch), true));
        }
        for touch in snapshot {
            if matches!(touch.phase, TouchPhase::Cancelled) {
                self.fingers.retain(|f| f.id != touch.id);
            } else if !matches!(touch.phase, TouchPhase::Ended) {
                let point = position(touch);
                if let Some(finger) = self.fingers.iter_mut().find(|f| f.id == touch.id) {
                    finger.sample(point, dt, dpi);
                } else {
                    // A finger already down on resume can catch a drag but cannot tap again.
                    self.fingers.push(Finger::new(touch.id, point, touch.phase == TouchPhase::Started));
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Id {
    line: usize,
    note: u32,
}

impl Id {
    fn get(self, chart: &Chart) -> &Note {
        &chart.lines[self.line].notes[self.note as usize]
    }

    fn get_mut(self, chart: &mut Chart) -> &mut Note {
        &mut chart.lines[self.line].notes[self.note as usize]
    }
}

struct Active {
    id: Id,
    // A press claims a drag once, independently of catching it by contact.
    // An early hold also consumes one press until the end of the input pass.
    press_claimed: bool,
    missing: u8,
}

#[derive(Clone, Copy)]
struct Candidate {
    index: usize,
    lead: f32,
    distance: f32,
    press_note: bool,
}

impl Candidate {
    // A drag shields later heads even inside their Good or Perfect window.
    // A nearby head takes priority only within the timing tie below. A late
    // drag can yield to a closer upcoming head, so the comparison is signed.
    fn beats(self, other: Self, swipe: bool) -> bool {
        if self.lead >= other.lead.abs() + CHORD {
            return false;
        }
        if !swipe && !other.press_note {
            return true;
        }
        (swipe || self.press_note) && (self.lead - other.lead).abs() <= CHORD && self.distance < other.distance
    }
}

#[derive(Clone, Copy)]
enum Action {
    Tap(Point),
    Flick(Point),
    Key,
}

#[derive(Default)]
struct Output {
    heads: Vec<(Id, bool)>,
    results: Vec<Pending>,
}

impl Output {
    fn start_hold(&mut self, id: Id, note: &mut Note, time: f64, grade: Judgement) {
        let perfect = grade == Judgement::Perfect;
        self.heads.push((id, perfect));
        note.judge = JudgeStatus::Hold(perfect, time, time, false, f64::INFINITY);
    }

    fn finish(&mut self, id: Id, judge: &mut JudgeStatus, grade: Judgement, time: Option<f64>) {
        *judge = JudgeStatus::Judged;
        self.results.push((grade, id.line, id.note, time));
    }
}

/// Sorted once at load. Active holds stay in a small working set, so a long
/// sustain does not force rescanning every note that followed it.
pub(super) struct Engine {
    challenge: bool,
    history: FrameHistory,
    timing: Timing,
    order: Vec<Id>,
    next: usize,
    active: Vec<Active>,
    inverse: Vec<Option<Matrix>>,
    input: Input,
}

impl Engine {
    pub(super) fn new(chart: &Chart, mode: JudgeMode) -> Self {
        let mut order: Vec<_> = chart
            .lines
            .iter()
            .enumerate()
            .flat_map(|(line, data)| {
                data.notes
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| !n.fake)
                    .map(move |(index, _)| Id { line, note: index as u32 })
            })
            .collect();
        order.sort_by(|a, b| a.get(chart).time.total_cmp(&b.get(chart).time));
        Self {
            challenge: mode == JudgeMode::PhigrosChallenge,
            history: FrameHistory::default(),
            timing: Timing::default(),
            order,
            next: 0,
            active: Vec::new(),
            inverse: vec![None; chart.lines.len()],
            input: Input::default(),
        }
    }

    pub(super) fn challenge(&self) -> bool {
        self.challenge
    }

    pub(super) fn std_dev(&self) -> f64 {
        self.timing.std_dev()
    }

    pub(super) fn reset(&mut self) {
        self.next = 0;
        self.active.clear();
        self.timing = Timing::default();
        self.reset_input();
    }

    pub(super) fn reset_input(&mut self) {
        self.input.fingers.clear();
        self.input.keys_pressed = 0;
        self.input.keys_held = 0;
        self.history = FrameHistory::default();
    }

    pub(super) fn advance_to(&mut self, chart: &Chart, time: f64) {
        self.reset();
        self.next = self.order.partition_point(|id| id.get(chart).time < time);
    }

    pub(super) fn update(&mut self, res: &mut Resource, chart: &mut Chart, events: &mut Judgements) -> Vec<Pending> {
        let dt = get_frame_time();
        let dt = if dt.is_finite() && dt > 0. { dt.min(1. / 3.) } else { 1. / 60. };
        self.input.read(res, dt);
        let frame = self.frame(res.time, f64::from(res.config.speed), f64::from(dt));
        let output = self.step(chart, frame, |line, lines| line.now_transform(res, lines));
        for (id, perfect) in output.heads {
            id.get(chart).hitsound.play(res);
            events.push((frame.time, id.line as u32, id.note, Err(perfect)));
        }
        output.results
    }

    fn frame(&mut self, time: f64, speed: f64, dt: f64) -> Frame {
        let windows = if self.challenge {
            Windows::challenge(self.history.push(dt))
        } else {
            Windows::NORMAL
        };
        Frame { time, speed, windows }
    }

    fn step(&mut self, chart: &mut Chart, frame: Frame, transform: impl Fn(&JudgeLine, &[JudgeLine]) -> Matrix) -> Output {
        let mut output = Output::default();
        let lookahead = frame.windows.bad.max(frame.windows.flick()).max(DRAG);
        while let Some(&id) = self.order.get(self.next) {
            let note = id.get(chart);
            if frame.lead(note) > lookahead {
                break;
            }
            if matches!(note.judge, JudgeStatus::NotJudged) {
                self.active.push(Active {
                    id,
                    press_claimed: false,
                    missing: 0,
                });
            }
            self.next += 1;
        }
        if self.active.is_empty() {
            return output;
        }
        if !self.input.fingers.is_empty() {
            // Set parents first, regardless of line order. Only invert transforms
            // for lines that actually have notes in the current window.
            for line in &mut chart.lines {
                line.object.set_time(frame.time);
            }
            self.inverse.fill(None);
            for active in &self.active {
                let id = active.id;
                if self.inverse[id.line].is_none() {
                    self.inverse[id.line] = transform(&chart.lines[id.line], &chart.lines).try_inverse();
                }
                id.get_mut(chart).object.translation.0.set_time(frame.time);
            }
        }
        for i in 0..self.input.fingers.len() {
            if let Some(point) = self.input.fingers[i].press {
                self.press(chart, frame, Action::Tap(point), &mut output);
            }
            if self.input.fingers[i].flick {
                let point = self.input.fingers[i].point;
                if let Some(candidate) = self.choose(chart, frame, Action::Flick(point)) {
                    self.active[candidate.index].id.get_mut(chart).judge = JudgeStatus::PreJudge;
                    self.input.fingers[i].flick = false;
                }
            }
        }
        for _ in 0..self.input.keys_pressed {
            self.press(chart, frame, Action::Key, &mut output);
        }
        for active in &mut self.active {
            let id = active.id;
            let note = id.get_mut(chart);
            let lead = frame.lead(note);
            // An early hold press can arm the head, but the hold only starts
            // once the song reaches its Good window. It never earns a Bad.
            if matches!(note.kind, NoteKind::Hold { .. }) && matches!(note.judge, JudgeStatus::PreJudge) {
                active.press_claimed = false;
                if let Some(grade) = frame.windows.press(lead, true) {
                    output.start_hold(id, note, frame.time, grade);
                } else {
                    if lead < -frame.windows.good {
                        output.finish(id, &mut note.judge, Judgement::Miss, None);
                    }
                    continue;
                }
            }
            let covered = |radius| {
                self.input.keys_held > 0
                    || self.input.fingers.iter().any(|finger| {
                        // The press and the contact pass must see the same
                        // position even when Android batches a move with down.
                        let point = finger.press.unwrap_or(finger.point);
                        Self::distance(self.inverse[id.line].as_ref(), note, point).is_some_and(|(dx, _)| dx < radius)
                    })
            };
            match note.judge {
                JudgeStatus::Hold(perfect, _, hit, scored, _) => {
                    if let NoteKind::Hold { end_time, .. } = note.kind {
                        if !scored {
                            if covered(PRESS_RADIUS) {
                                active.missing = 0;
                            } else {
                                active.missing += 1;
                            }
                            if active.missing > RELEASE_FRAMES {
                                output.finish(id, &mut note.judge, Judgement::Miss, None);
                                continue;
                            }
                            if (end_time - frame.time) / frame.speed < HOLD_TAIL {
                                let grade = if perfect { Judgement::Perfect } else { Judgement::Good };
                                output.results.push((grade, id.line, id.note, Some(hit)));
                                // Preserve particles and the undimmed tail until the visual end.
                                if let JudgeStatus::Hold(_, _, _, locked, _) = &mut note.judge {
                                    *locked = true;
                                }
                            }
                        }
                        if frame.time >= end_time {
                            note.judge = JudgeStatus::Judged;
                        }
                    }
                }
                JudgeStatus::Judged => {}
                JudgeStatus::NotJudged | JudgeStatus::PreJudge => {
                    let limit = match note.kind {
                        NoteKind::Drag => DRAG,
                        NoteKind::Flick => frame.windows.flick(),
                        _ => frame.windows.good,
                    };
                    if matches!(note.judge, JudgeStatus::NotJudged) && lead.abs() <= limit {
                        let caught = match note.kind {
                            NoteKind::Drag => self.input.keys_pressed > 0 || covered(SWIPE_RADIUS),
                            NoteKind::Flick => self.input.keys_held > 0 && lead.abs() < limit,
                            _ => false,
                        };
                        if caught {
                            note.judge = JudgeStatus::PreJudge;
                        }
                    }
                    if matches!(note.judge, JudgeStatus::PreJudge) && lead < CATCH_LEAD {
                        output.finish(id, &mut note.judge, Judgement::Perfect, None);
                    } else if lead < -limit {
                        output.finish(id, &mut note.judge, Judgement::Miss, None);
                    }
                }
            }
        }
        self.active.retain(|active| !matches!(active.id.get(chart).judge, JudgeStatus::Judged));
        for &(_, line, note, hit) in &output.results {
            if let Some(at) = hit {
                self.timing.add((at - chart.lines[line].notes[note as usize].time) / frame.speed);
            }
        }
        // A miss and a hit on the same frame affect combo differently
        // depending on their order. Use the judgement pass order, not z-order.
        if output.results.len() > 1 {
            output
                .results
                .sort_by_key(|&(_, line, index, _)| match chart.lines[line].notes[index as usize].kind {
                    NoteKind::Click => 0,
                    NoteKind::Drag => 1,
                    NoteKind::Hold { .. } => 2,
                    NoteKind::Flick => 3,
                });
        }
        output
    }

    fn distance(inverse: Option<&Matrix>, note: &Note, point: Point) -> Option<(f32, f32)> {
        let local = inverse?.transform_point(&point);
        let dx = (local.x - note.object.translation.0.now()).abs() / (UNIT * note.judge_area);
        let dy = local.y.abs() / UNIT;
        (note.judge_area > 0. && dx.is_finite() && dy.is_finite()).then_some((dx, dy))
    }

    fn choose(&self, chart: &Chart, frame: Frame, action: Action) -> Option<Candidate> {
        let mut chosen = None;
        let swipe = matches!(action, Action::Flick(_));
        let windows = frame.windows;
        for (index, active) in self.active.iter().enumerate() {
            let note = active.id.get(chart);
            let lead = frame.lead(note);
            let press_note = matches!(note.kind, NoteKind::Click | NoteKind::Hold { .. });
            if matches!(note.judge, JudgeStatus::Judged | JudgeStatus::Hold(..)) {
                continue;
            }
            if !swipe && (active.press_claimed || !frame.in_press_window(note)) {
                continue;
            }
            let distance = match action {
                Action::Key => {
                    if matches!(note.kind, NoteKind::Flick) || !windows.accepts_press(lead, 0.) {
                        continue;
                    }
                    0.
                }
                Action::Tap(point) | Action::Flick(point) => {
                    if swipe && (!matches!(note.kind, NoteKind::Flick) || !matches!(note.judge, JudgeStatus::NotJudged)) {
                        continue;
                    }
                    let Some((dx, dy)) = Self::distance(self.inverse[active.id.line].as_ref(), note, point) else {
                        continue;
                    };
                    if swipe {
                        if lead.abs() >= windows.flick() || dx >= SWIPE_RADIUS {
                            continue;
                        }
                    } else if !windows.accepts_press(lead, dx) {
                        continue;
                    }
                    dx + dy / 2.2
                }
            };
            let candidate = Candidate {
                index,
                lead,
                distance,
                press_note,
            };
            if chosen.is_none_or(|old| candidate.beats(old, swipe)) {
                chosen = Some(candidate);
            }
        }
        chosen
    }

    fn press(&mut self, chart: &mut Chart, frame: Frame, action: Action, output: &mut Output) {
        let Some(candidate) = self.choose(chart, frame, action) else { return };
        let active = &mut self.active[candidate.index];
        let id = active.id;
        let note = id.get_mut(chart);
        let hold = match note.kind {
            NoteKind::Click => false,
            NoteKind::Hold { .. } => true,
            NoteKind::Drag => {
                active.press_claimed = true;
                return;
            }
            NoteKind::Flick => return,
        };
        let Some(grade) = frame.windows.press(candidate.lead, hold) else {
            if hold {
                active.press_claimed = true;
                note.judge = JudgeStatus::PreJudge;
            }
            return;
        };
        if hold {
            output.start_hold(id, note, frame.time, grade);
        } else {
            output.finish(id, &mut note.judge, grade, Some(frame.time));
        }
    }
}
