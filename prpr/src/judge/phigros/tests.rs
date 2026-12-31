use super::*;
use crate::{core::ChartExtra, parse::parse_phigros};
use serde_json::json;
use Judgement::*;

fn chart(notes: &[(u8, f64, f32)]) -> Chart {
    // At 120 BPM the importer maps 64 ticks to one second.
    let notes = notes
        .iter()
        .map(|&(kind, time, x)| {
            json!({
                "type": kind, "time": time * 64., "positionX": x, "holdTime": if kind == 3 {64} else {0},
                "speed": 1, "floorPosition": time
            })
        })
        .collect::<Vec<_>>();
    let chart = json!({
        "formatVersion": 3, "offset": 0, "judgeLineList": [{
            "bpm": 120, "notesAbove": notes, "notesBelow": [],
            "speedEvents": [{"startTime":0,"endTime":512,"value":1}],
            "judgeLineDisappearEvents": [{"startTime":0,"endTime":512,"start":1,"end":1}],
            "judgeLineMoveEvents": [{"startTime":0,"endTime":512,"start":0.5,"end":0.5,"start2":0.5,"end2":0.5}],
            "judgeLineRotateEvents": [{"startTime":0,"endTime":512,"start":0,"end":0}]
        }]
    });
    parse_phigros(&chart.to_string(), ChartExtra::default()).unwrap()
}

fn tap(id: u64, x: f32) -> Finger {
    Finger::new(id, Point::new(x * UNIT, 0.), true)
}

fn run(engine: &mut Engine, chart: &mut Chart, time: f64) -> Output {
    let frame = engine.frame(time, 1., 1. / 60.);
    engine.step(chart, frame, |_, _| Matrix::identity())
}

fn grades(output: Output) -> Vec<Judgement> {
    output.results.into_iter().map(|item| item.0).collect()
}

#[test]
fn windows_have_strict_boundaries_and_bad_is_early_tap_only() {
    for (w, p, g, b) in [(Windows::NORMAL, 0.080, 0.180, 0.220), (Windows::challenge(0.), 0.040, 0.090, 0.140)] {
        for sign in [-1., 1.] {
            for hold in [true, false] {
                assert_eq!(w.press(sign * (p - 1e-6), hold), Some(Perfect));
                assert_eq!(w.press(sign * p, hold), Some(Good));
                assert_eq!(w.press(sign * (g - 1e-6), hold), Some(Good));
                assert_eq!(w.press(sign * g, hold), (sign > 0. && !hold).then_some(Bad));
                assert_eq!(w.press(sign * b, hold), None);
            }
        }
        assert!(w.accepts_press(b - 0.001, 0.9));
        assert!(!w.accepts_press(b - 0.001, 1.8));
        assert!(!w.accepts_press(-g, 0.));
        assert!(!w.accepts_press(0., 1.9));
        assert!(w.accepts_press(0., 1.899));
    }
}

#[test]
fn challenge_compensates_half_of_last_ten_frames_only() {
    let mut chart = chart(&[(1, 1., 0.)]);
    let mut engine = Engine::new(&chart, JudgeMode::PhigrosChallenge);
    for _ in 0..10 {
        let w = engine.frame(0., 1., 1. / 60.).windows;
        assert_eq!(w.press(0.047, false), Some(Perfect));
        assert_eq!(w.press(0.097, false), Some(Good));
        assert_eq!(w.press(0.147, false), Some(Bad));
        assert_eq!(w.flick(), (0.040 + 1. / 120.) * 1.75);
    }
    let mixed = engine.frame(0., 1., 1. / 120.).windows;
    assert_eq!(mixed.perfect, 0.040 + 9.5 / 1200.);
    for _ in 0..9 {
        engine.frame(0., 1., 1. / 120.);
    }
    let frame = engine.frame(0.953, 1., 1. / 120.);
    engine.input.fingers.push(tap(1, 0.));
    assert_eq!(grades(engine.step(&mut chart, frame, |_, _| Matrix::identity())), [Good]);
    engine.reset();
    assert_eq!(engine.frame(0., 1., 1. / 30.).windows.perfect, 0.040 + 1. / 60.);
}

#[test]
fn manual_judgements_have_no_late_bonus_or_second_chance_after_bad() {
    let mut chart = chart(&[(1, 1., 0.), (1, 2., 0.), (1, 3., 0.)]);
    let mut engine = Engine::new(&chart, JudgeMode::Phigros);
    engine.input.fingers.push(tap(0, 0.));
    for (time, expected) in [(0.79, vec![Bad]), (1., vec![]), (2.10, vec![Good]), (3.19, vec![Miss])] {
        assert_eq!(grades(run(&mut engine, &mut chart, time)), expected);
    }
}

#[test]
fn chords_use_time_then_distance_with_one_press_per_head() {
    let mut chart = chart(&[(1, 1., 1.), (1, 1.008, -0.5), (1, 1.030, 0.)]);
    let mut engine = Engine::new(&chart, JudgeMode::Phigros);
    engine.input.fingers.push(tap(7, 0.));
    let hit = run(&mut engine, &mut chart, 1.);
    assert_eq!(hit.results.len(), 1);
    assert_eq!(chart.lines[0].notes[hit.results[0].2 as usize].time, 1.008);
    engine.input.fingers = vec![tap(4, 0.), tap(3, 0.)];
    let hits = run(&mut engine, &mut chart, 1.03);
    assert_eq!(hits.results[0].2, 0);
    assert_eq!(grades(hits), [Perfect, Perfect]);
}

#[test]
fn drag_caught_by_contact_still_shields_one_press_from_a_later_head() {
    for mode in [JudgeMode::Phigros, JudgeMode::PhigrosChallenge] {
        // The following tap can be inside Perfect, Good, or early Bad.
        for next in [1.025, 1.065, 1.119, 1.1875] {
            let mut chart = chart(&[(2, 1., 0.), (1, next, 0.)]);
            let mut engine = Engine::new(&chart, mode);
            engine.input.fingers.push(Finger::new(0, Point::origin(), false));
            assert!(run(&mut engine, &mut chart, 0.915).results.is_empty());
            assert!(matches!(chart.lines[0].notes[0].judge, JudgeStatus::PreJudge));
            engine.input.fingers = vec![tap(1, 0.)];
            assert!(run(&mut engine, &mut chart, 0.980).results.is_empty());
            engine.input.fingers.clear();
            assert_eq!(grades(run(&mut engine, &mut chart, 0.996)), [Perfect]);
            engine.input.fingers.push(tap(2, 0.));
            assert_eq!(run(&mut engine, &mut chart, next).results, [(Perfect, 0, 1, Some(next))]);
        }
    }
}

#[test]
fn drag_protection_does_not_block_a_second_press_or_a_chord() {
    for (mode, second) in [(JudgeMode::Phigros, Good), (JudgeMode::PhigrosChallenge, Bad)] {
        let mut chart = chart(&[(2, 1., 0.), (1, 1.119, 0.), (2, 2., 0.), (1, 2., 0.)]);
        let mut engine = Engine::new(&chart, mode);
        engine.input.fingers = vec![tap(1, 0.), tap(2, 0.)];
        assert_eq!(run(&mut engine, &mut chart, 0.98).results, [(second, 0, 1, Some(0.98))]);
        engine.input.fingers.clear();
        assert_eq!(grades(run(&mut engine, &mut chart, 1.)), [Perfect]);
        engine.input.fingers.push(tap(3, 0.));
        assert_eq!(grades(run(&mut engine, &mut chart, 2.)), [Perfect, Perfect]);
    }
}

#[test]
fn drag_selection_uses_the_song_clock_for_ties_and_late_presses() {
    for mode in [JudgeMode::Phigros, JudgeMode::PhigrosChallenge] {
        // 4.2.0 uses the two rounded clock readings at the 10 ms boundary.
        for (drag, blue, now, hit_blue) in [
            (1., 1.01, 0.98, true),
            (1., 1.010_001, 0.98, false),
            (17.88, 17.89, 17.86, false),
            (1., 1.12, 1.055, false),
            (1., 1.12, 1.055_01, true),
        ] {
            let mut chart = chart(&[(2, drag, 0.), (1, blue, 0.)]);
            let mut engine = Engine::new(&chart, mode);
            engine.input.fingers.push(tap(0, 0.));
            let hit = run(&mut engine, &mut chart, now);
            assert_eq!(hit.results.iter().any(|note| note.2 == 1), hit_blue, "{drag} {blue} {now}");
        }
    }
}

#[test]
fn dense_drags_protect_separate_presses_until_their_own_scoring_frame() {
    for mode in [JudgeMode::Phigros, JudgeMode::PhigrosChallenge] {
        let mut chart = chart(&[(2, 17.88, 0.), (2, 17.915, 0.), (1, 17.95, 0.)]);
        let mut engine = Engine::new(&chart, mode);
        engine.input.fingers = vec![tap(0, 0.), tap(1, 0.)];
        assert_eq!(run(&mut engine, &mut chart, 17.91).results, [(Perfect, 0, 0, None)]);
        engine.input.fingers.clear();
        assert_eq!(run(&mut engine, &mut chart, 17.915).results, [(Perfect, 0, 1, None)]);
        engine.input.fingers.push(tap(2, 0.));
        assert_eq!(run(&mut engine, &mut chart, 17.95).results, [(Perfect, 0, 2, Some(17.95))]);
    }
}

#[test]
fn armed_hold_leaves_the_next_finger_free_to_claim_a_drag() {
    for (mode, early, grade) in [(JudgeMode::Phigros, 0.80, Good), (JudgeMode::PhigrosChallenge, 0.88, Bad)] {
        let mut chart = chart(&[(3, 1., 0.), (2, 1.015, 1.), (1, 1.082, 1.)]);
        let mut engine = Engine::new(&chart, mode);
        engine.input.fingers = vec![tap(1, 0.), tap(2, 1.)];
        let armed = run(&mut engine, &mut chart, early);
        assert!(armed.heads.is_empty() && armed.results.is_empty());
        engine.input.fingers = vec![tap(3, 2.2)];
        let hit = run(&mut engine, &mut chart, 0.96);
        assert_eq!(hit.heads.len(), 1);
        assert_eq!(grades(hit), [grade]);
        engine.input.fingers.clear();
        assert_eq!(grades(run(&mut engine, &mut chart, 1.015)), [Perfect]);
    }
}

#[test]
fn drag_receives_the_same_down_sample_that_protected_the_tap() {
    for keyboard in [false, true] {
        let mut chart = chart(&[(2, 1., 0.), (1, 1.119, 0.)]);
        let mut engine = Engine::new(&chart, JudgeMode::Phigros);
        if keyboard {
            engine.input.keys_pressed = 1;
        } else {
            let down = Touch {
                id: 1,
                position: macroquad::math::vec2(0., 0.),
                phase: TouchPhase::Started,
                time: 0.,
            };
            let moved = Touch {
                position: macroquad::math::vec2(4. * UNIT, 0.),
                phase: TouchPhase::Moved,
                ..down.clone()
            };
            engine
                .input
                .sync(&[down, moved.clone()], &[moved], 1. / 60., 380, |t| Point::new(t.position.x, t.position.y));
        }
        assert!(run(&mut engine, &mut chart, 0.980).results.is_empty());
        engine.reset_input();
        assert_eq!(grades(run(&mut engine, &mut chart, 0.996)), [Perfect]);
        engine.input.fingers.push(tap(1, 0.));
        assert_eq!(grades(run(&mut engine, &mut chart, 1.119)), [Perfect]);
    }
}

#[test]
fn drag_window_is_fixed_and_reserved_notes_survive_a_skipped_frame() {
    for mode in [JudgeMode::Phigros, JudgeMode::PhigrosChallenge] {
        let mut chart = chart(&[(2, 1., 0.), (2, 2., 0.)]);
        let mut engine = Engine::new(&chart, mode);
        let mut finger = tap(1, 2.);
        finger.press = None;
        engine.input.fingers.push(finger);
        assert!(run(&mut engine, &mut chart, 0.899).results.is_empty());
        engine.input.fingers.clear();
        assert_eq!(grades(run(&mut engine, &mut chart, 1.101)), [Miss]);
        engine.input.fingers.push(tap(1, 2.));
        assert!(run(&mut engine, &mut chart, 1.901).results.is_empty());
        engine.input.fingers.clear();
        assert_eq!(grades(run(&mut engine, &mut chart, 2.150)), [Perfect]);
    }
}

#[test]
fn hold_can_recover_for_three_frames_and_scores_once_before_visual_end() {
    for mode in [JudgeMode::Phigros, JudgeMode::PhigrosChallenge] {
        let mut chart = chart(&[(3, 1., 0.)]);
        let mut engine = Engine::new(&chart, mode);
        engine.input.fingers.push(tap(1, 0.));
        assert!(run(&mut engine, &mut chart, 0.81).heads.is_empty());
        let head = run(&mut engine, &mut chart, 0.915);
        assert_eq!(head.heads.len(), 1);
        assert!(!head.heads[0].1);
        engine.input.fingers.clear();
        for time in [1., 1.017, 1.034] {
            assert!(run(&mut engine, &mut chart, time).results.is_empty());
        }
        engine.input.fingers.push(tap(2, 0.));
        assert!(run(&mut engine, &mut chart, 1.05).results.is_empty());
        assert!(run(&mut engine, &mut chart, 1.779).results.is_empty());
        engine.input.fingers.clear();
        let tail = run(&mut engine, &mut chart, 1.781);
        assert_eq!(tail.results, [(Good, 0, 0, Some(0.915))]);
        for time in [1.8, 1.85, 1.9, 1.95, 2., 2.1] {
            assert!(run(&mut engine, &mut chart, time).results.is_empty());
        }
        assert!(matches!(chart.lines[0].notes[0].judge, JudgeStatus::Judged));
    }
}

#[test]
fn early_hold_arms_until_good_without_another_press() {
    for (mode, early, valid) in [(JudgeMode::Phigros, 0.8, 0.83), (JudgeMode::PhigrosChallenge, 0.87, 0.91)] {
        let mut chart = chart(&[(3, 1., 0.)]);
        let mut engine = Engine::new(&chart, mode);
        engine.input.fingers.push(tap(1, 0.));
        let pending = run(&mut engine, &mut chart, early);
        assert!(pending.heads.is_empty() && pending.results.is_empty());
        engine.input.fingers[0].press = None;
        let started = run(&mut engine, &mut chart, valid);
        assert_eq!(started.heads.len(), 1);
        assert!(!started.heads[0].1);
        assert!(run(&mut engine, &mut chart, 1.0).heads.is_empty());
        assert_eq!(run(&mut engine, &mut chart, 1.79).results, [(Good, 0, 0, Some(valid))]);
    }
}

#[test]
fn pause_drops_swipes_but_keeps_notes_and_an_active_hold() {
    let mut chart = chart(&[(3, 1., 0.), (4, 1.5, 0.)]);
    let mut judge = Judge::new_with_mode(&chart, JudgeMode::PhigrosChallenge);
    let engine = judge.phigros.as_mut().unwrap();
    engine.input.fingers.push(tap(0, 0.));
    assert!(run(engine, &mut chart, 1.).heads[0].1);
    engine.input.fingers[0].flick = true;
    engine.input.keys_held = 1;
    judge.suspend_input();
    let engine = judge.phigros.as_mut().unwrap();
    assert!(engine.input.fingers.is_empty());
    assert_eq!(engine.input.keys_held, 0);
    assert_eq!(engine.history.count, 0);
    engine.input.fingers.push(Finger::new(0, Point::origin(), false));
    assert!(run(engine, &mut chart, 1.5).results.is_empty());
    assert_eq!(grades(run(engine, &mut chart, 1.8)), [Perfect, Miss]);
}

#[test]
fn hold_has_no_bad_and_breaks_on_fourth_uncovered_frame() {
    let mut chart = chart(&[(3, 1., 0.)]);
    let mut engine = Engine::new(&chart, JudgeMode::Phigros);
    engine.input.fingers.push(tap(1, 0.));
    let early = run(&mut engine, &mut chart, 0.80);
    assert!(early.heads.is_empty() && early.results.is_empty());
    assert!(run(&mut engine, &mut chart, 1.).heads[0].1);
    engine.input.fingers = vec![tap(2, 2.)];
    for time in [1.007, 1.014, 1.021] {
        assert!(run(&mut engine, &mut chart, time).results.is_empty());
    }
    assert_eq!(grades(run(&mut engine, &mut chart, 1.028)), [Miss]);
    assert!(run(&mut engine, &mut chart, 2.5).results.is_empty());
}

#[test]
fn flick_requires_speed_and_a_reversal_or_stop_before_repeating() {
    let mut chart = chart(&[(4, 1., 0.), (4, 1.03, 0.)]);
    let mut engine = Engine::new(&chart, JudgeMode::Phigros);
    engine.input.fingers.push(tap(1, 0.));
    let step = |engine: &mut Engine, chart: &mut Chart, time, x: f32| {
        let finger = &mut engine.input.fingers[0];
        finger.press = None;
        finger.sample(Point::new(x * UNIT, 0.), 1. / 60., 380);
        grades(run(engine, chart, time))
    };
    assert!(step(&mut engine, &mut chart, 0.98, 0.15).is_empty());
    assert_eq!(step(&mut engine, &mut chart, 1., 0.5), [Perfect]);
    assert!(step(&mut engine, &mut chart, 1.017, 0.9).is_empty());
    assert!(step(&mut engine, &mut chart, 1.034, 1.3).is_empty());
    assert_eq!(step(&mut engine, &mut chart, 1.051, -0.2), [Perfect]);
}

#[test]
fn flick_width_and_time_are_independent_of_tap_and_drag() {
    for (mode, expected) in [(JudgeMode::Phigros, Perfect), (JudgeMode::PhigrosChallenge, Miss)] {
        let mut chart = chart(&[(4, 1., 0.)]);
        let mut engine = Engine::new(&chart, mode);
        let mut finger = tap(1, 2.05);
        finger.flick = true;
        engine.input.fingers.push(finger);
        assert!(run(&mut engine, &mut chart, 0.9).results.is_empty());
        engine.input.fingers.clear();
        assert_eq!(grades(run(&mut engine, &mut chart, 1.105)), [expected]);
    }
}

#[test]
fn keyboard_respects_speed_and_out_of_range_notes_do_not_steal_presses() {
    let mut chart = chart(&[(1, 1., 0.), (1, 1.25, 7.)]);
    let mut engine = Engine::new(&chart, JudgeMode::Phigros);
    engine.input.keys_pressed = 1;
    let frame = engine.frame(1.19, 0.5, 1. / 60.);
    let mut result = engine.step(&mut chart, frame, |_, _| Matrix::identity());
    result.results.sort_by_key(|hit| hit.2);
    assert_eq!(grades(result), [Miss, Good]);
}

#[test]
fn rotation_judge_area_and_touch_lifecycle() {
    let mut chart = chart(&[(1, 1., 0.), (1, 1.005, 0.)]);
    chart.lines[0].notes[0].judge_area = 1.5;
    let mut engine = Engine::new(&chart, JudgeMode::Phigros);
    let down = Touch {
        id: 15,
        position: macroquad::math::vec2(0.7, 2.4 * UNIT),
        phase: TouchPhase::Started,
        time: 0.,
    };
    let mut up = down.clone();
    up.phase = TouchPhase::Ended;
    let position = |t: &Touch| Point::new(t.position.x, t.position.y);
    engine.input.sync(&[down, up.clone()], &[up], 1. / 60., 380, position);
    let frame = engine.frame(1., 1., 1. / 60.);
    let out = engine.step(&mut chart, frame, |_, _| nalgebra::Rotation2::new(std::f32::consts::FRAC_PI_2).to_homogeneous());
    assert_eq!(out.results, [(Perfect, 0, 0, Some(1.))]);
    engine.input.sync(&[], &[], 1. / 60., 380, position);
    assert!(engine.input.fingers.is_empty());
}

#[test]
fn reset_seek_and_fake_notes_do_not_replay_input() {
    let mut chart = chart(&[(1, 1., 0.), (1, 2., 0.), (1, 3., 0.)]);
    chart.lines[0].notes[1].fake = true;
    let mut judge = Judge::new_with_mode(&chart, JudgeMode::PhigrosChallenge);
    judge.advance_to(&mut chart, 1.5);
    let engine = judge.phigros.as_mut().unwrap();
    engine.input.fingers.push(tap(3, 0.));
    assert!(run(engine, &mut chart, 2.).results.is_empty());
    assert_eq!(grades(run(engine, &mut chart, 3.)), [Perfect]);
    judge.reset();
    chart.reset();
    let engine = judge.phigros.as_mut().unwrap();
    assert!(engine.input.fingers.is_empty());
    assert_eq!(grades(run(engine, &mut chart, 1.2)), [Miss]);
}

#[test]
fn identical_early_inputs_diverge_between_modes_and_report_measured_spread() {
    for (mode, counts, score) in [
        (JudgeMode::Phigros, [9, 1, 0, 0], 968_500),
        (JudgeMode::PhigrosChallenge, [7, 2, 1, 0], 830_000),
    ] {
        let mut chart = chart(&[
            (2, 2., 0.),
            (1, 3., -5.),
            (2, 4., 0.),
            (2, 5., 0.),
            (3, 6., 4.),
            (4, 7., -4.),
            (2, 8., 0.),
            (2, 9., 0.),
            (1, 10., 4.),
            (4, 11., 4.),
        ]);
        let mut judge = Judge::new_with_mode(&chart, mode);
        for (time, x, swipe) in [
            (2., 0., false),
            (2.93, -5., false),
            (4., 0., false),
            (5., 0., false),
            (5.93, 4., false),
            (6.8, 4., false),
            (7., -4., true),
            (8., 0., false),
            (9., 0., false),
            (9.875, 4., false),
            (11., 4., true),
        ] {
            let engine = judge.phigros.as_mut().unwrap();
            let mut finger = tap(1, x);
            finger.flick = swipe;
            engine.input.fingers = vec![finger];
            for (grade, line, id, at) in run(engine, &mut chart, time).results {
                let offset = at.map_or(0., |at| at - chart.lines[line].notes[id as usize].time);
                judge.commit(time, grade, line as u32, id, offset);
            }
        }
        judge.suspend_input();
        let result = judge.result();
        assert_eq!(result.counts, counts);
        assert_eq!(result.score, score);
        // The only timed heads were 70 ms, 70 ms and 125 ms early.
        assert!((result.std - 0.055 * 2_f32.sqrt() / 3.).abs() < 1e-6);
        judge.reset();
        assert_eq!(judge.result().std, 0.);
    }
}

#[test]
fn score_matches_selected_rules_and_result_screen() {
    let chart = chart(&[(1, 1., 0.), (1, 2., 0.), (1, 3., 0.), (1, 4., 0.)]);
    for mode in [JudgeMode::Phira, JudgeMode::Phigros, JudgeMode::PhigrosChallenge] {
        let mut judge = Judge::new_with_mode(&chart, mode);
        assert_eq!(judge.phigros.is_none(), mode == JudgeMode::Phira);
        for (i, grade) in [Perfect, Good, Miss, Perfect].into_iter().enumerate() {
            judge.commit(i as f64, grade, 0, i as u32, if grade == Good { -0.12 } else { 0. });
        }
        let score = if mode == JudgeMode::PhigrosChallenge { 662_500 } else { 646_250 };
        assert_eq!(judge.score(), score);
        let result = judge.result();
        assert_eq!(result.score, score);
        assert_eq!((result.early, result.late, result.max_combo), (1, 0, 2));
    }
}
