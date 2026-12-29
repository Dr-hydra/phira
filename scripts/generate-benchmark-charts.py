#!/usr/bin/env python3
"""Generate the three silent Phira RPE benchmark charts using Python 3.10+."""

import argparse
import json
import struct
import wave
import zlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

SAMPLE_RATE = 44_100
BPM = 120
STRESS_NPS = 768
TAPS_PER_SECOND = 32
NOTES_PER_PLANE = 1000


@dataclass(frozen=True)
class Chart:
    group: str
    duration: int
    # Each stage adds planes to the previous stage. Each plane holds 1,000 sprites.
    stages: tuple[tuple[int, int, tuple[int, int, int]], ...] = ()
    stage_length: int = 0
    fake_second: int = 0
    note_alpha: int = 0
    line_alpha: int = 0
    visible_time: int = 0

    @property
    def planes(self):
        return self.stages[-1][1] if self.stages else 0


CHARTS = (
    Chart("Stress", 70),
    Chart("Overdraw", 66, (
        (4, 1, (105, 215, 255)), (18, 5, (90, 255, 192)),
        (32, 12, (247, 174, 83)), (46, 24, (255, 93, 156)),
    ), stage_length=14, fake_second=62, note_alpha=64, line_alpha=1, visible_time=70),
    Chart("Limit", 46, (
        (4, 48, (80, 170, 255)), (16, 72, (245, 200, 90)), (28, 96, (255, 65, 180)),
    ), stage_length=12, fake_second=41, note_alpha=15, line_alpha=255, visible_time=46),
)


def silence(frames):
    buf = BytesIO()
    with wave.open(buf, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        audio.writeframes(bytes(frames * 2))
    return buf.getvalue()


def cover():
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", 640, 360, 8, 2, 0, 0, 0)
    rows = (b"\x00" + bytes((16, 35, 60)) * 640) * 360
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def beat(tick, denominator=1):
    """Express tick / denominator seconds as an RPE beat triple at 120 BPM."""
    whole, part = divmod(tick * 2, denominator)
    return [whole, part, denominator]


def event(start, end, value, final=None):
    return dict(startTime=start, endTime=end, start=value, end=value if final is None else final, easingType=1)


def tap(t, x, size, visible, *, offset=0, alpha=255, tint=None):
    note = dict(type=1, startTime=t, endTime=t, positionX=x, above=1, yOffset=offset, size=size,
                speed=1, alpha=alpha, visibleTime=visible, isFake=int(tint is not None))
    if tint is None:
        note["hitsound"] = "silent.wav"
    else:
        note["tint"] = tint
    return note


def motion(seconds, amplitude, phase, base=0):
    wave = (-1, 0, 1, 0)
    points = [base + amplitude * wave[(t + phase) % 4] for t in range(seconds + 1)]
    return [event(beat(t), beat(t + 1), points[t], points[t + 1]) for t in range(seconds)]


def stress_time(tick):
    # Preserve the reference file's 384 subdivisions per beat.
    whole, part = divmod(tick, STRESS_NPS // 2)
    return [whole, part, STRESS_NPS // 2]


def stress_notes(index):
    # 16 lines with two lanes each. Permute each 32-hit row to avoid chords.
    notes = []
    for row in range(64 * 24):
        for lane in range(2):
            phase = ((index * 2 + lane) * 11) % 32
            t = stress_time(3 * STRESS_NPS + row * 32 + phase)
            notes.append(tap(t, (lane - .5) * 39, .155, 1.5))
    return sorted(notes, key=lambda note: note["startTime"])


def fake_notes(chart, index, tint):
    # Odd ticks keep the decorative notes distinct from the playable ones.
    # Their timestamps follow the last stage. Zero line speed and fixed yOffset
    # keep the whole moving grid visible throughout each active stage.
    denominator = 2 * chart.planes * NOTES_PER_PLANE
    dx, dy = (index * 13) % 25 - 12, (index * 5) % 13 - 6
    for j in range(NOTES_PER_PLANE):
        row, col = divmod(j, 25)
        t = beat(chart.fake_second * denominator + 2 * (index * NOTES_PER_PLANE + j) + 1, denominator)
        yield tap(t, (col - 12) * 45 + dx, .78, chart.visible_time, offset=16 + row * 14 + dy,
                  alpha=chart.note_alpha, tint=tint)


def lines(chart):
    def fixed(value):
        return [event(start, end, value)]

    def line(i, notes, x, y, alpha, speed, width):
        layer = dict(moveXEvents=x, moveYEvents=y, rotateEvents=fixed(0), alphaEvents=alpha, speedEvents=fixed(speed))
        extra = dict(scaleXEvents=fixed(width), scaleYEvents=fixed(.7))
        common = dict(Texture="line.png", Group=0, father=-1, rotateWithFather=False, isCover=1, zOrder=i)
        if not chart.stages:
            return dict(Name=f"Rail {i + 1:02d}", **common, anchor=[.5, .5], eventLayers=[layer], extended=extra,
                        numOfNotes=len(notes), notes=notes)
        return dict(Name=f"Plane {i:02d}", **common, eventLayers=[layer], notes=notes, numOfNotes=len(notes), extended=extra)

    if not chart.stages:
        start, end = stress_time(0), stress_time(chart.duration * STRESS_NPS)
        for i in range(16):
            yield line(i, stress_notes(i), fixed((i - 7.5) * 78), fixed(-300 - (i % 4) * 12), fixed(255), 3.35, .018)
        return

    start, end = beat(0), beat(chart.duration)
    stop = beat(chart.stages[-1][0] + chart.stage_length)
    previous = 0
    for at, count, tint in chart.stages:
        # Negative line alpha disables note rendering in prpr.
        alpha = [event(start, beat(at), -255), event(beat(at), stop, chart.line_alpha), event(stop, end, -255)]
        for i in range(previous, count):
            yield line(i, list(fake_notes(chart, i, tint)), motion(chart.duration, 18, i),
                       motion(chart.duration, 8, i // 4, -275), alpha, 0, .002)
        previous = count
    real = [tap(beat(t, TAPS_PER_SECOND), ((t * 7) % 16 - 7.5) * 72, .32, 1)
            for t in range(2 * TAPS_PER_SECOND, (chart.duration - 2) * TAPS_PER_SECOND)]
    yield line(chart.planes, real, fixed(0), fixed(-340), fixed(240), 5.1, .295)


def metadata(chart):
    if chart.stages:
        name, level = "VK " + chart.group, f"SP {chart.planes}K"
        sequence = ", ".join(f"{n}K at {t}s" for t, n, _ in chart.stages)
        intro = f"Auto. 32 real taps/s. Moving fake notes: {sequence}."
        tip = f"Use Auto. Stages change every {chart.stage_length} seconds."
    else:
        name, level = "VK Stress 768", "SP 768 NPS"
        intro = "Auto benchmark. 49,152 taps in 64 seconds. Measure seconds 5 through 55."
        tip = "Use Auto. 768 taps per second."
    info = dict(name=name, composer="Silence", charter="Frame test", illustrator="Solid color", level=level,
                difficulty=0, chart="chart.json", music="clock.wav", illustration="cover.png", previewStart=4,
                previewEnd=16, aspectRatio=16/9, forceAspectRatio=True, backgroundDim=.1, lineLength=6.0,
                offset=0.0, noteUniformScale=True, intro=intro, tip=tip, tags=[])
    meta = {k: info[k] for k in ("name", "composer", "charter", "illustrator", "level")}
    meta.update(RPEVersion=160, song=info["music"], background=info["illustration"], offset=0,
                id=name.upper().replace(" ", "-"))
    header = dict(META=meta, BPMList=[dict(bpm=BPM, startTime=beat(0) if chart.stages else stress_time(0))],
                  judgeLineGroup=[chart.group])
    return "".join(f"{key}: {json.dumps(value)}\n" for key, value in info.items()), header


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verified_lines(chart):
    """Check generated timings, stage transitions and the default 16:9 view."""
    real_ticks, starts = [], []
    stop = chart.stages[-1][0] + chart.stage_length if chart.stages else 0
    for i, line in enumerate(lines(chart)):
        fake = i < chart.planes
        notes = line["notes"]
        check(line["numOfNotes"] == len(notes), "Invalid note count")
        if fake:
            events = line["eventLayers"][0]["alphaEvents"]
            check(len(notes) == 1000 and events[0]["start"] < 0 < events[1]["start"] and events[2]["start"] < 0,
                  "Invalid plane size or alpha")
            check(events[1]["endTime"] == beat(stop), "Invalid plane end")
            starts.append(events[1]["startTime"])
        for j, note in enumerate(notes):
            check(note["type"] == 1 and note["isFake"] == fake and note["startTime"] == note["endTime"], "Invalid tap")
            b, part, den = note["startTime"]
            if fake:
                ticks = (b * den + part) // 2
                check(den == 2 * chart.planes * NOTES_PER_PLANE and ticks == chart.fake_second * den + 2 * (i * 1000 + j) + 1,
                      "Duplicate or misplaced decoration")
                check(stop < ticks / den <= min(note["visibleTime"], chart.duration) and note["alpha"] == chart.note_alpha,
                      "Decoration expires during a stage")
                radius = .13175016 * note["size"]
                check(abs(note["positionX"]) + 18 + 675 * radius < 675 and
                      abs(note["yOffset"] - 275) + 8 + 800 * radius * (100 / 998) < 320, "Decoration outside viewport")
            else:
                check(note["hitsound"] == "silent.wav", "Missing silent hit sound")
                nps = TAPS_PER_SECOND if chart.stages else STRESS_NPS
                tick, remainder = divmod((b * den + part) * nps, 2 * den)
                check(not remainder, "Tap is off the time grid")
                real_ticks.append(tick)
        yield line
    first, last, rate = (2, chart.duration - 2, TAPS_PER_SECOND) if chart.stages else (3, 67, STRESS_NPS)
    check(sorted(real_ticks) == list(range(first * rate, last * rate)), "Missing or overlapping playable tap")
    for at, count, _ in chart.stages:
        check(sum(start <= beat(at) for start in starts) == count, "Incorrect number of visible planes")


def encode(data):
    return json.dumps(data, separators=(",", ":")).encode("utf-8")


def generate(chart):
    info, header = metadata(chart)
    archive = BytesIO()
    # The original Limit chart separates planes with newlines. Preserve the exact
    # payload of all three benchmarks while streaming one plane at a time.
    newline = b"\n" if chart.group == "Limit" else b""
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=2 if newline else 6) as z:
        z.writestr("info.yml", info)
        with z.open("chart.json", "w") as out:
            out.write(encode(header)[:-1] + b',"judgeLineList":[' + newline)
            for i, line in enumerate(verified_lines(chart)):
                if i:
                    out.write(b"," + newline)
                out.write(encode(line))
            out.write(newline + b"]}")
        z.writestr("cover.png", cover())
        z.writestr("clock.wav", silence(SAMPLE_RATE * chart.duration))
        z.writestr("silent.wav", silence(SAMPLE_RATE // 100))
    with ZipFile(archive) as z:
        check(z.testzip() is None and len(z.namelist()) == 5, "Incomplete archive")
        for name, count in (("clock.wav", SAMPLE_RATE * chart.duration), ("silent.wav", SAMPLE_RATE // 100)):
            with wave.open(BytesIO(z.read(name))) as audio:
                check(audio.getframerate() == SAMPLE_RATE and audio.getnframes() == count and
                      not any(audio.readframes(count)), f"Invalid silent audio in {name}")
    return archive.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmark-charts"),
                        help="output directory (default: ./benchmark-charts). Existing files are skipped.")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    for chart in CHARTS:
        path = output / f"VK-{chart.group}.pez"
        if path.exists():
            print(f"Skipped existing {path}")
            continue
        data = generate(chart)
        with path.open("xb") as f:
            f.write(data)
        print(f"Created {path} ({chart.duration} s, {len(data):,} bytes)")


if __name__ == "__main__":
    main()
