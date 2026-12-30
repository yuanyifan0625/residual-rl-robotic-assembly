"""Contracts for the portable three-controller experiment."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess

from residual_assembly.evaluation.release import choose


class SelectionTests(unittest.TestCase):
    def test_paired_contrasts_count_only_strict_improvements_over_the_same_pd_start(self):
        from residual_assembly.visualization.release import contrasts
        rows = [dict(model=m, confirmation_5mm=c, error_mm=e, peak_N=f, normal_impulse_Ns=i)
                for m, c, e, f, i in (
                    ("pd", 25, 1, 0, 0), ("p9", 30, 1, 0, 0), ("A", None, 12, 4, 5),
                    ("pd", None, 15, 10, 5), ("p9", 25, 2, 1, 1), ("A", 23, 3, 2, 5))]
        data = contrasts(rows)
        self.assertEqual((data["n_missed"], data["n_completed"]), (1, 1))
        self.assertEqual(data["p9"], dict(recovered=1, reduced=1, more_precise=0))
        self.assertEqual(data["A"], dict(recovered=1, reduced=0, more_precise=0))
        self.assertEqual(contrasts(rows[:3])["n_missed"], 0)

    def test_static_results_are_offline_and_separate_demo_from_benchmark(self):
        from residual_assembly.visualization.release import page
        from residual_assembly.evaluation.release import protocol
        trials = [dict(case, model=key, step=step, confirmation_5mm=None,
                       held_5mm=False, confirmation_7mm=None, held_7mm=False, return_sum=-1.,
                       actual_x_mm=case["angle_deg"]+case["delta_x_mm"], start_hash="a"*64,
                       contact_s=0., error_mm=10., depth_mm=10., peak_N=0., normal_impulse_Ns=0.,
                       shift_mm=0., tilt_deg=0.) for case in protocol()
                  for key, step in (("pd", None), ("p9", 0), ("A", 2100))]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            page(path, trials, "重訓 Best")
            html = (path/"index.html").read_text()
            for literal in ("0/70", "0/60", "0/7", "evaluation.csv", "nominal.csv", "2,100"):
                self.assertIn(literal, html)
            for literal in ("0/137", "194k", "475k", "fetch(", "<script src=", "<video"):
                self.assertNotIn(literal, html)
            page(path, trials[:21], "短測 Best")
            self.assertNotIn('href="evaluation.csv"', (path/"index.html").read_text())

    def test_nominal_video_names_cover_all_angles_and_hold_never_precedes_step_100(self):
        from residual_assembly.visualization.release_video import clip_name, status
        self.assertEqual(clip_name(0), "angle_000.mp4")
        self.assertEqual(clip_name(-55), "angle_neg55.mp4")
        self.assertEqual(clip_name(55), "angle_pos55.mp4")
        self.assertEqual(status(32, 33, True), "Seeking")
        self.assertEqual(status(33, 33, False), "First 1.65 s")
        self.assertEqual(status(100, 33, False), "First 1.65 s  /  NOT HELD")
        self.assertEqual(status(100, None, False), "Not confirmed  /  NOT HELD")

    def test_release_reference_is_required_and_checks_the_whole_plan(self):
        import json
        from residual_assembly.evaluation.release import bundled, reference_trials
        folder = Path("results")
        _, files = bundled()
        self.assertEqual(len(reference_trials(folder, files)), 411)
        with TemporaryDirectory() as tmp:
            copy = Path(tmp)
            for name in ("nominal.csv", "evaluation.csv", "summary.csv"):
                shutil.copyfile(folder/name, copy/name)
            with self.assertRaisesRegex(ValueError, "receipt"):
                reference_trials(copy, files)
            for field in ("files", "models", "plan_sha256"):
                evidence = json.loads((folder/"verification.json").read_text())
                if field == "files":
                    del evidence[field]["evaluation.csv"]
                elif field == "models":
                    evidence[field]["p9"]["step"] += 1000
                else:
                    evidence[field] = "0"*64
                (copy/"verification.json").write_text(json.dumps(evidence))
                with self.assertRaisesRegex(ValueError, "receipt"):
                    reference_trials(copy, files)

    def test_public_launcher_rejects_unknown_or_ambiguous_jobs_before_docker(self):
        for argv in (["train"], ["train", "phase14b"], ["reproduce", "phase9"],
                     ["demo", "--check"], ["evaluate", "--train"], ["train", "phase9", "--chec"]):
            result = subprocess.run(["bash", "run.sh", *argv], capture_output=True)
            self.assertEqual(result.returncode, 2, argv)
        help_text = subprocess.check_output(["bash", "run.sh", "--help"])
        self.assertIn(b"reproduce", help_text)

    def test_clean_training_profiles_reproduce_the_two_archived_configs(self):
        from residual_assembly.training.portable import profile
        from residual_assembly.evidence import load
        import yaml
        a, spec = profile("phase14a", short=True)
        self.assertEqual(spec["effective_steps"], 2100)
        self.assertTrue(spec["termination"]["on_success"])
        self.assertEqual(spec["reward"]["first_success_bonus"], 0.)
        self.assertEqual(a, profile("phase9", short=True)[0])
        with self.assertRaises(ValueError):
            profile("phase14b", short=False)
        if Path("pretrained/manifest.json").exists():
            models = load(Path("pretrained/manifest.json"))["models"]
            for key, name in (("p9", "phase9"), ("A", "phase14a")):
                cfg, full = profile(name, short=False)
                self.assertEqual(yaml.safe_load(yaml.safe_dump(full)), models[key]["resolved"])
                self.assertEqual(full["effective_steps"], 500000)

    def test_summary_keeps_failures_and_zero_loads_and_excludes_missing_times(self):
        from residual_assembly.evaluation.release import stats
        row = dict(confirmation_5mm=None, held_5mm=False, confirmation_7mm=None, held_7mm=False,
                   error_mm=12, depth_mm=5, peak_N=0., normal_impulse_Ns=0., contact_s=0.,
                   shift_mm=0., tilt_deg=0., return_sum=-2.)
        hit = dict(row, confirmation_5mm=40, confirmation_7mm=36,
                   error_mm=4., peak_N=2., contact_s=.02)
        report = stats([row, hit])
        self.assertEqual((report["n"], report["completed"], report["held"]), (2, 1, 0))
        self.assertEqual((report["peak_N"], report["error_mm"], report["confirmation_s"]), (1., 8., 2.))
        self.assertIsNone(stats([row])["confirmation_s"])

    def test_triplet_needs_same_start_complete_clock_and_no_duplicate(self):
        from residual_assembly.evaluation.release import verify_triplets
        case = dict(split="seen", angle_deg=-55, eval_seed=1002, delta_x_mm=.3)
        base = dict(case, actual_x_mm=-42., start_hash="a"*64)
        group = [dict(base, model=m) for m in ("pd", "p9", "A")]
        verify_triplets(group, [case])
        for invalid in (group[:-1], group+[group[-1]], group[:2]+[group[1]],
                        group[:2]+[dict(group[-1], start_hash="b"*64)],
                        group[:2]+[dict(group[-1], eval_seed=1003)]):
            with self.assertRaises(ValueError):
                verify_triplets(invalid, [case])

    def test_portable_checkpoints_are_pinned_before_loading(self):
        from residual_assembly.evaluation.release import bundled
        folder = Path("pretrained")
        cfg, files = bundled(folder)
        self.assertEqual(cfg.run.seed, 3)
        self.assertEqual([model[1] for model in files.values()], [194000, 475000])
        with TemporaryDirectory() as tmp:
            copied = Path(tmp)/"copies"
            shutil.copytree(folder, copied)
            (copied/"phase9_194k.pt").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                bundled(copied)

    def test_keep_first_completion_separate_from_legacy_hold_selection(self):
        panels = [dict(step=0, completed=7, held=5, mean_return=-1.),
                  dict(step=1000, completed=6, held=6, mean_return=-1.),
                  dict(step=2000, completed=7, held=5, mean_return=-1.)]
        self.assertEqual(choose(panels, [0, 1000, 2000]),
                         {"best": 0, "historical": 1000, "final": 2000})
        with self.assertRaises(ValueError):
            choose([panels[0], panels[0]], [0, 1000])


class ReleaseIntegrityTests(unittest.TestCase):
    def test_training_rejects_settings_drift_without_loading_weights(self):
        from contextlib import chdir
        from residual_assembly.training.config import profile
        import yaml

        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "configs"
            shutil.copytree("configs", folder)
            with chdir(tmp):
                for arm in ("phase9", "phase14a"):
                    cfg, full = profile(arm, short=False)
                    short_cfg, short = profile(arm, short=True)
                    self.assertEqual((cfg.run.seed, cfg.run.collect_before_updates), (3, 2000))
                    self.assertEqual((cfg.td3.policy_learning_rate, short_cfg.run.check_steps), (.0005, 2100))
                    short["run"]["check_steps"] = full["run"]["check_steps"]
                    self.assertEqual(short, dict(full, check=True, effective_steps=2100))
                settings = folder / "pd.yaml"
                gains = yaml.safe_load(settings.read_text())
                settings.write_text(yaml.safe_dump(dict(gains, kp=.51)))
                for arm in ("phase9", "phase14a"):
                    for short in (True, False):
                        with self.assertRaisesRegex(ValueError, "configuration differs"):
                            profile(arm, short=short)

    def test_three_reference_tables_and_all_video_fingerprints(self):
        from residual_assembly.evaluation.release import bundled, reference_trials, summaries, table
        from residual_assembly.evidence import digest, load
        from residual_assembly.visualization.release_video import clip_name

        results = Path("results")
        _, files = bundled()
        trials = reference_trials(results, files)
        with TemporaryDirectory() as tmp:
            rebuilt = Path(tmp) / "summary.csv"
            table(rebuilt, summaries(trials))
            self.assertEqual(rebuilt.read_bytes(), (results / "summary.csv").read_bytes())
        media = results / "videos"
        index = load(media / "clips.json")
        self.assertEqual(index["source"], digest(results / "nominal.csv"))
        self.assertEqual((index["fps"], index["pause_frames"]), (20, 30))
        clips = index["clips"]
        self.assertEqual([c["file"] for c in clips], [clip_name(t["angle_deg"]) for t in trials[:21:3]])
        for clip in clips + [index["overview"]]:
            self.assertEqual(clip["frames"], 910 if clip["file"] == "overview.mp4" else 100)
            self.assertEqual(clip["sha256"], digest(media / clip["file"]))
