"""Replay nominal trials in three synchronized panels. No neural inference during rendering."""

from contextlib import closing
from itertools import batched
import os
from pathlib import Path

from matplotlib.font_manager import findfont, FontProperties
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from residual_assembly.environments.block_insertion import BlockInsertion
from residual_assembly.evaluation.approach import prepare, scenario
from residual_assembly.evidence import check, digest, load, save
from residual_assembly.evaluation.inspection import fingerprint, samples
from residual_assembly.evaluation.release import bundled, read_trials

FPS = 20
INK = "#10263b"
AQUA = "#87ebd1"
GOLD = "#ffc578"


def force_label(value):
    return "<0.01" if 0 < value < .005 else f"{value:.2f}"


def panel_fonts():
    return [ImageFont.truetype(findfont(FontProperties(family="DejaVu Sans", weight=weight)), size)
            for size, weight in ((19, "normal"), (21, "bold"), (16, "bold"))]


def camera(env, cam, options, angle):
    options.geomgroup[0] = 0
    cam.lookat[:] = env.scene.goal + [0, 0, .018]
    cam.azimuth = angle
    cam.elevation = -7
    cam.distance = .34


def replay_step(env, row):
    """Apply the logged command once and verify the resulting 21 observations."""
    action = np.array([float(row[k]) for k in ("osc_x", "osc_y", "osc_z", "grip")])
    obs, reward, *_ = env.step(action)
    expected = [float(row[f"{key}_{axis}"]) for key in
                ("ee_m", "force_N", "torque_Nm", "insert_m", "left_m", "right_m", "goal_m")
                for axis in "xyz"]
    np.testing.assert_array_equal(obs, expected)
    return reward


def frames(env, cfg, renderer, cam, opt, case, fonts, *, draw):
    folder = Path("runs") / case["path"]
    _, start, _, _ = prepare(env, cfg.gains, int(case["angle"]))
    check(start == load(folder.parent/"initial.json"), "Replay start changed")
    rows, contacts = (samples(folder/f"{name}.csv") for name in ("trace", "contacts"))
    check(len(rows) == 100 and len(contacts) == 2500, "Incomplete action log")
    hold = [not r["failed"] for r in rows[-5:]]
    check(all(hold) == (case["success"] == "True"), "Hold score changed")
    for i, row in enumerate(rows):
        reward = replay_step(env, row)
        check(row["step"] == i+1 and abs(row["time_s"]-(i+1)/FPS) < 1e-9 and
              reward == row["reward"] and row["depth_mm"] == env.depth_mm, "Frame alignment changed")
        block = contacts[25*i:25*(i+1)]
        for side in ("left_N", "right_N"):
            values = [r[side] for r in block]
            check(values == [r[side] for r in env.samples] and max(values) == row[side],
                  "Contact trace mismatch")
        renderer.update_scene(env.d, camera=cam, scene_option=opt)
        yield draw(renderer.render(), dict(case, hold=hold), row, fonts)


LABELS = {"pd": ("01    Fixed PD", GOLD), "p9": ("02    PD + TD3    /    Phase 9", AQUA),
          "A": ("03    PD + TD3    /    Phase 14A", "#aecbff")}
HOLD_FRAMES = 30  # Pause after each 5-second episode in the overview only.


def clip_name(angle):
    return "angle_" + ("000" if angle == 0 else f"{'pos' if angle > 0 else 'neg'}{abs(angle)}") + ".mp4"


def status(step, confirmed, held):
    done = confirmed is not None and step >= confirmed
    text = f"First {confirmed/FPS:.2f} s" if done else "Seeking" if step < 100 else "Not confirmed"
    if step == 100:
        text += "  /  HELD" if held else "  /  NOT HELD"
    return text


def overlay(pixels, trial, r, fonts):
    regular, bold, small = fonts
    bg = Image.new("RGB", (640, 592), INK)
    bg.paste(Image.fromarray(pixels[20:420]), (0, 54))
    pen = ImageDraw.Draw(bg)
    step = r["step"]
    title, color = LABELS[trial["model"]]
    if trial["step"] is not None:
        title += f"  ·  {trial['step']//1000}k"
    pen.rectangle((0, 0, 639, 4), fill=color)
    pen.text((19, 16), title, font=bold, fill=color)
    pen.text((619, 18), f"{trial['angle']:+d}°    {step/FPS:.2f} s", font=regular, fill="white", anchor="ra")
    pen.rectangle((0, 452, round(639*step/100), 455), fill=color)
    peak = max(r["left_N"], r["right_N"])
    for x, label, value in ((19, "3D ERROR", f"{r['error_mm']:.2f} mm"),
                            (216, "DEPTH", f"{r['depth_mm']:.2f} mm"),
                            (408, "STEP PEAK", f"{force_label(peak)} N")):
        pen.text((x, 471), label, fill="#b4c7d9", font=small)
        pen.text((x, 496), value, fill=GOLD if x == 408 and peak > 0 else "white", font=bold)
    pen.line((19, 535, 621, 535), fill="#34506b")
    first, held = trial["confirmation_5mm"], trial["held_5mm"]
    pen.text((19, 550), status(step, first, held), font=bold,
             fill=GOLD if step == 100 and not held else AQUA if first and first <= step else "#c1cede")
    pen.text((620, 553), f"Step {step:03d} / 100", font=regular, fill="white", anchor="ra")
    pen.line((639, 0, 639, 591), fill="#526577", width=2)
    return np.asarray(bg)


def writer(path):
    return imageio.get_writer(path, fps=FPS, format="ffmpeg", codec="libx264", pixelformat="yuv420p",
                              quality=8, output_params=["-threads", "3", "-movflags", "+faststart", "-g", "20"])


def inspect_clip(path, count):
    """Decode the saved file. Check for static or blank panels including the overview."""
    with imageio.get_reader(path, format="ffmpeg") as reader:
        check(reader.get_meta_data()["fps"] == FPS, "Bad video frame rate")
        n = 0
        for frame in reader:
            check(frame.shape == (592, 1920, 3), "Bad video dimensions")
            local = n % (100+HOLD_FRAMES)
            if local == 0:
                first = frame[64:446].astype(float)
            if local == 99:
                for panel in np.hsplit(first-frame[64:446], 3):
                    check(np.abs(panel).mean() > .1, f"Static video panel in {path}")
            n += 1
        check(n == count, f"Incomplete video {path}: {n} frames")
    return dict(file=path.name, frames=n, sha256=digest(path))


def render(batch, dest):
    check(os.environ.get("MUJOCO_GL") == "egl", "Use NVIDIA EGL for video")
    cfg, files = bundled()
    groups = list(batched(read_trials(batch, nominal_only=True), 3))
    media = dest/"videos"
    media.mkdir()
    cam, opt, fonts = mujoco.MjvCamera(), mujoco.MjvOption(), panel_fonts()
    overview = media/"overview.mp4"
    clips = []
    with closing(BlockInsertion(cfg.scene, seed=cfg.run.seed)) as env, writer(overview) as reel:
        camera(env, cam, opt, 90)
        with mujoco.Renderer(env.m, height=448, width=640) as renderer:
            for group in groups:
                angle = group[0]["angle_deg"]
                path = media/clip_name(angle)

                def playback(t):
                    key = t["model"]
                    root = batch/"traces/seed-0"/scenario(angle).name/key
                    check(t["step"] == (None if key == "pd" else files[key][1])
                          and all(t[k] == v for k, v in fingerprint(root).items()), "Changed video source")
                    case = dict(t, angle=angle, path=str(root.relative_to("runs")), success=str(t["held_5mm"]))
                    return frames(env, cfg, renderer, cam, opt, case, fonts, draw=overlay)

                # One live simulator only. Finish the first two replays before advancing the third.
                left, middle = list(playback(group[0])), list(playback(group[1]))
                with writer(path) as stream:
                    for triple in zip(left, middle, playback(group[2]), strict=True):
                        frame = np.hstack(triple)
                        stream.append_data(frame)
                        reel.append_data(frame)
                del left, middle
                for _ in range(HOLD_FRAMES):
                    reel.append_data(frame)
                if angle == 55:
                    Image.fromarray(frame).save(dest/"comparison.png")
                clips.append(dict(angle=angle, **inspect_clip(path, 100)))
                print("PASS", path, flush=True)
    save(media/"clips.json", dict(fps=FPS, pause_frames=HOLD_FRAMES, clips=clips,
                                   source=digest(batch/"nominal.csv"), mujoco=mujoco.__version__,
                                   overview=inspect_clip(overview, len(groups)*(100+HOLD_FRAMES))))
