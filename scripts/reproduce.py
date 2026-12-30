"""Docker entry point for a clean, self-contained release job launched by run.sh."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from residual_assembly.evidence import check, digest
from residual_assembly.evaluation.release import (
    bundled, collect, match_reference, reference_trials, summaries, table,
)
from residual_assembly.training.portable import checkpoints, profile, train
from residual_assembly.training.run import report


def evaluate(folder, cfg, files, *, label, nominal=False, published=False):
    reference = reference_trials(Path("results"), files) if published else None
    folder.mkdir(parents=True, exist_ok=True)
    trials = collect(folder, cfg, files, nominal_only=nominal)
    rows = summaries(trials)
    table(folder/"summary.csv", rows)
    match = None
    if published:
        match = match_reference(trials, reference[:21] if nominal else reference)
        print("Historical comparison:", match)
    receipt = dict(label=label, episodes=len(trials), commands=100*len(trials),
                   physics_samples=2500*len(trials), reference=match,
                   files={p.name: digest(p) for p in folder.glob("*.csv")})
    report(folder/"verification.json", receipt)
    for row in rows:
        if row["angle_deg"] is None:
            print(row["split"], row["model"], f'{row["completed"]}/{row["n"]} completed,',
                  f'{row["held"]}/{row["n"]} held, {row["error_mm"]:.2f} mm')
    from residual_assembly.visualization.release import page
    if nominal and published:
        from residual_assembly.visualization.release_video import render
        render(folder, folder)
    page(folder, trials, label, match=match, videos=nominal and published)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("job", type=Path)
    parser.add_argument("mode", choices=("train", "reproduce", "evaluate", "demo"))
    parser.add_argument("arm", nargs="?", choices=("phase9", "phase14a"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    job = args.job
    check((job/"job_status.txt").read_text().strip() == "RUNNING"
          and (args.mode == "train") == bool(args.arm), "Use ./run.sh")
    check(Path("/opt/rlkit.sha").read_text().strip() == os.environ["RLKIT_COMMIT"],
          "Wrong rlkit revision. Rebuild the image with docker compose build train")
    with (job/"versions.txt").open("w") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    check((job/"versions.txt").read_text() == Path("requirements/lock.txt").read_text(),
          "Environment changed. Run ./run.sh setup")
    if args.mode in ("evaluate", "demo"):
        cfg, files = bundled()
        demo = args.mode == "demo"
        evaluate(job, cfg, files, label="凍結模型", nominal=demo, published=True)
        return

    # Each arm is initialized afresh, even after a successful check.
    arms = [args.arm] if args.arm else ["phase9", "phase14a"]
    for short in ([True] if args.check else [True, False]):
        trained = {}
        for name in arms:
            trained[name] = train(job, name, short=short, reference=trained.get("phase9"))
    if args.mode == "reproduce":
        cfg, _ = profile("phase9", short=args.check)
        for choice in ("best", "final"):
            files = {k: checkpoints(trained[arm], choice) for k, arm in zip(("p9", "A"), arms, strict=True)}
            label = ("短測 " if args.check else "重訓 ") + choice.title()
            evaluate(job/choice, cfg, files, label=label, nominal=args.check)


if __name__ == "__main__":
    main()
