"""Train the two registered policies on a clean checkout, without predecessor studies."""

from functools import partial
import shutil
import traceback

import yaml

from residual_assembly.evidence import check, digest
from residual_assembly.evaluation.release import selection, table
from . import phase14
from .learner import initialize
from .config import profile
from .verification import compare_prefix, verify_run, verify_warmup, write_sources
from .run import report, run


def verify_start(prior, out, cfg, early):
    if early:
        return phase14.verify_prefix(prior, out)
    compare_prefix(prior, out, cfg)
    return dict(matched_steps=2100, **verify_warmup(out, cfg))


def train(job, name, *, short, reference=None):
    """Reuse the research learner and validators. Never initialize from demonstration weights."""
    cfg, resolved = profile(name, short=short)
    early = name == "phase14a"
    bonus = resolved.get("reward", {}).get("first_success_bonus")
    root = job/name
    out = root/("checks" if short else "training")
    out.mkdir(parents=True)
    status = out/"status.txt"
    status.write_text("RUNNING\n")
    try:
        for file in ("source.sha256", "image.txt", "code_revision.txt", "versions.txt", "commands.sh"):
            shutil.copyfile(job/file, out/file)
        (out/"resolved_config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
        write_sources(out/"sources.csv", cfg)
        if early:
            phase14.add_sources(out/"sources.csv", bonus, True)
        prior = root/"checks"
        if not short:
            check((prior/"status.txt").read_text().strip() == "CHECK_PASSED"
                  and all(digest(prior/file) == digest(out/file)
                          for file in ("source.sha256", "image.txt", "versions.txt"))
                  and phase14.load(prior, "verification.json")["steps"] == cfg.run.collect_before_updates+100
                  and yaml.safe_load((prior/"resolved_config.yaml").read_text()) ==
                      yaml.safe_load(yaml.safe_dump(profile(name, short=True)[1])),
                  "A matching short run is required")
        trainer, info = initialize(cfg)
        print(out, info, sep="\n", flush=True)
        (out/"implementation.txt").write_text(info)
        summary = run(cfg, trainer, out, short, first_success_bonus=bonus, terminate=early,
                      background=early, after_warmup=None if short else partial(verify_start, prior, out, cfg, early))
        if early:
            receipt = phase14.verify(out, cfg, bonus, summary, history=reference)
            receipt["paired_prefix_steps"] = summary["terminals"][0] if reference else None
        else:
            receipt = verify_run(out, cfg, summary)
        selected, points = selection(out, cfg, resolved["effective_steps"])
        weights = out/"checkpoints"
        check(summary["best_step"] == selected["historical"] and digest(weights/"best.pt") ==
              digest(weights/f"step_{selected['historical']:05d}.pt"), "Training Best disagrees with log")
        table(out/"panels.csv", points)
        report(out/"verification.json", dict(receipt, selection=selected))
        status.write_text("CHECK_PASSED\n" if short else "TRAINING_COMPLETE\n")
        print(f"PASS {name} {resolved['effective_steps']} steps. Selection {selected}", flush=True)
        return out
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc())
        status.write_text("FAILED\n")
        raise


def checkpoints(folder, choice):
    """Resolve this run's seven-angle selection, even when the winning step is zero."""
    check(choice in ("best", "final"), "Unknown release checkpoint")
    step = phase14.load(folder, "verification.json")["selection"][choice]
    return folder/f"checkpoints/step_{step:05d}.pt", step
