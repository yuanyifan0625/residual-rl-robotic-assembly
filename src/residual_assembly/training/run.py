"""Run insertion training with fixed-length or success-terminated episodes."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
import json
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from residual_assembly.environments.block_insertion import BlockInsertion
from residual_assembly.evaluation.insertion_td3 import baselines, evaluate, evaluating, rank, save_trace
from residual_assembly.evaluation.pd import write_csv
from .checkpoints import save
from .first_success import FirstSuccess
from .insertion import Correction, diagnostic, episode, reset_at
from .learner import Learner


def report(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def mean_loss(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(values)) if values else None


def write_table(path, rows):
    """Readers either see the previous full table or the new one."""
    temp = path.with_suffix(".csv.tmp")
    write_csv(temp, rows)
    temp.replace(path)


def snapshot(env, cfg, trainer, out, step, total, scores, best, *, show_completion=False):
    folder = out / "checkpoints"
    path = folder / f"step_{step:05d}.pt"
    save(trainer, step, path)
    label = "step0" if not step else "final" if step == total else None
    with diagnostic(env, out, f"evaluation step {step}"):
        panel = evaluate(env, cfg, trainer.policy, out, step, label=label)
    return publish(out, step, total, scores, best, panel, show_completion)


def publish(out, step, total, scores, best, panel, show_completion):
    folder = out / "checkpoints"
    path = folder / f"step_{step:05d}.pt"
    scores.extend(panel)
    write_table(out / "eval.csv", scores)
    score = rank(panel)
    if best is None or score > best[0]:
        best = (score, step)
        shutil.copyfile(path, folder / "best.tmp")
        (folder / "best.tmp").replace(folder / "best.pt")
    if step == total:
        shutil.copyfile(path, folder / "final.tmp")
        (folder / "final.tmp").replace(folder / "final.pt")
    extra = ""
    if show_completion:
        completed = sum(r["first_stable_s"] is not None for r in panel)
        extra = f"  completions={completed}/{len(panel)}"
    print(f"Eval {step}  successes={score[0]}/{len(panel)}  mean return={score[1]:.5f}  best={best[1]}{extra}")
    return best


def run(cfg, trainer, out, check, *, after_warmup=None, first_success_bonus=None,
        terminate=False, background=False):
    bonus = first_success_bonus is not None
    if not check and after_warmup is None:
        raise ValueError("Formal training requires a verified short run")
    total = cfg.run.check_steps if check else cfg.run.train_env_steps
    if total <= cfg.run.collect_before_updates:
        raise ValueError("The check must include at least one optimizer update")
    if terminate and not bonus or background and not terminate:
        raise ValueError("Invalid episode mode")
    schedule = cfg.schedule(total, early=True) if terminate else cfg.schedule(total)
    if not terminate:
        report(out / "schedule.json", dict(seed=cfg.run.seed, angles=schedule, counts=Counter(schedule)))
    (out / "checkpoints").mkdir()
    start = time.monotonic()
    train, scores = [], []
    torch.cuda.reset_peak_memory_stats()
    with ExitStack() as stack:
        env = BlockInsertion(cfg.scene, seed=cfg.run.seed)
        stack.callback(env.close)
        score = None
        if bonus:
            score = FirstSuccess(first_success_bonus, cfg.criteria.hold_steps, terminate=terminate)
        learner = Learner(cfg, trainer, out, training_score=score)
        with evaluating(trainer.policy):
            test_env = BlockInsertion(cfg.scene, seed=cfg.run.seed)
        stack.callback(test_env.close)
        (out / "scene.xml").write_text(env.model.get_xml())
        with diagnostic(test_env, out, "baseline"):
            baseline = baselines(test_env, cfg, trainer.policy, out, check)
        panels = best = None
        if terminate:
            from .panels import Panels

            def accept(step, panel):
                nonlocal best
                report(out / "evaluation_clock.json", panels.clock)
                best = publish(out, step, total, scores, best, panel, True)

            panels = Panels(stack, cfg, trainer, test_env, out, total, background, accept)
            panels.started = start
            learner.on_step = panels
            panels(0)
        else:
            best = snapshot(test_env, cfg, trainer, out, 0, total, scores, None, show_completion=bonus)
        training_seconds = 0.
        for i, angle in enumerate(schedule, 1):
            with diagnostic(env, out, f"training episode {i} angle {angle}", learner):
                pd, _ = reset_at(env, cfg, angle, out)
                before = time.monotonic()
                length = min(env.horizon, total - learner.steps)
                rows, samples, metrics = episode(env, cfg, pd, Correction(cfg, trainer.policy, learner),
                                                 steps=length)
                training_seconds += time.monotonic() - before
                if pd.gains != cfg.gains or pd.goal_m.tolist() != (cfg.scene.goal - env.offset).tolist():
                    raise AssertionError("Fixed PD changed")
            step = learner.steps
            extra = ""
            if bonus:
                score.summarize(rows, metrics)
                extra = f"  completed={score.confirmed is not None}  bonus={metrics['first_success_bonus']:.2f}"
            if terminate:
                end = "success" if rows[-1]["terminated"] else "timeout" if rows[-1]["truncated"] else "partial"
                metrics.update(episode_length=len(rows), episode_end_reason=end,
                               elapsed_s=time.monotonic()-start)
                extra += f"  end={end}  length={len(rows)}"
            train.append(dict(episode=i, env_steps=step, seed=cfg.run.seed, mode=cfg.mode,
                              angle_deg=angle, **metrics,
                              **{k: mean_loss(rows, k) for k in ("actor_loss", "q1_loss", "q2_loss")},
                              **{k+"_updates": v for k, v in learner.counts.items()}))
            save_trace(out / "training" / f"episode_{i:04d}", rows, samples)
            write_table(out / "train.csv", train)
            compare_at = cfg.run.collect_before_updates + (100 if terminate else 1)
            if after_warmup is not None and step-len(rows) < compare_at <= step:
                report(out / "start_check.json", after_warmup())
            print(f"Train {step}/{total}  angle={angle:+d}  return={metrics['return_sum']:.5f} "
                  f" success={metrics['success']}  updates={learner.counts}{extra}")
            if panels:
                panels.collect(drain=step == total)
            elif step == total or step % cfg.run.eval_every_steps == 0:
                best = snapshot(test_env, cfg, trainer, out, step, total, scores, best,
                                show_completion=bonus)
            report(out / "progress.json", dict(steps=step, target=total, episode=i,
                                                best_step=best[1] if best else None, elapsed_s=time.monotonic()-start,
                                                **(dict(evaluated=panels.latest, pending=len(panels.pending),
                                                        partial=end == "partial")
                                                   if panels else {})))
            if step == total:
                break
        if panels:
            if panels.latest != total:
                raise RuntimeError("Evaluation queue did not drain")
            draws = schedule[:len(train)]
            report(out / "schedule.json", dict(seed=cfg.run.seed, angles=draws, counts=Counter(draws)))
            report(out / "evaluation.json", dict(background=background, wait_s=panels.wait_s,
                                                  final_step=panels.latest, pending=len(panels.pending)))
        checks = learner.verify(total)
        final = rank(scores[-len(cfg.start_angles_deg):])
        summary = dict(**checks, check=check, seed=cfg.run.seed, pd_successes=sum(
            row["success"] for row in baseline if row["mode"] == "pd_only"),
            final_successes=final[0], final_mean_return=final[1], angles=cfg.start_angles_deg,
            best_step=best[1], best_successes=best[0][0], best_mean_return=best[0][1],
            training_seconds=training_seconds, training_steps_s=total / training_seconds,
            peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
            device=cfg.run.device, gpu=torch.cuda.get_device_name(0), gains=asdict(cfg.gains),
            learned_eval_steps=len(scores) * env.horizon, baseline_steps=len(baseline) * env.horizon,
            completed_draws=Counter(row["angle_deg"] for row in train if not terminate or row["complete"]),
            zero_verified_angles=cfg.start_angles_deg if check else [],
            only_td3_checked=check, checkpoints="inference only")
    subprocess.run([sys.executable, "-m", "residual_assembly.training.checkpoints", str(out)], check=True)
    summary.update(elapsed_s=time.monotonic()-start, reload_equal=True)
    report(out / "summary.json", summary)
    return summary
