"""Self-contained study page for a collected benchmark or a fresh training run."""

from itertools import batched

from residual_assembly.evaluation.release import (
    MODELS, protocol, summaries, verify_triplets,
)
from .templates import page_templates

SPLITS = dict(seen="已見角度", interpolation="內插角度", nominal="零擾動展示")
NAMES = dict(pd="PD only", p9="Phase 9", A="Phase 14A")


def contrasts(rows):
    """Post-hoc comparison within the same verified start, stratified by PD outcome."""
    groups = list(batched(rows, 3))
    missed = [g for g in groups if g[0]["confirmation_5mm"] is None]
    completed = [g for g in groups if g[0]["confirmation_5mm"] is not None]
    result = dict(n_missed=len(missed), n_completed=len(completed))
    for i, name in enumerate(MODELS[1:], 1):
        result[name] = dict(
            recovered=sum(g[i]["confirmation_5mm"] is not None for g in missed),
            reduced=sum(all(g[i][m] < g[0][m] for m in ("error_mm", "peak_N", "normal_impulse_Ns"))
                        for g in missed),
            more_precise=sum(g[i]["error_mm"] < g[0]["error_mm"] for g in completed))
    return result


def page(folder, trials, label, *, match=None, videos=False, training=None):
    """Snapshot a single run. Never borrow archived performance for a newly trained policy."""
    verify_triplets(trials, protocol(len(trials) == 21))
    summary = summaries(trials)
    panels = {s: [r for r in summary if r["split"] == s and r["angle_deg"] is None]
              for s in SPLITS if any(t["split"] == s for t in trials)}
    steps = {}
    for name in MODELS:
        step, = {t["step"] for t in trials if t["model"] == name}
        steps[name] = "純回授" if step is None else f"{step:,} 步"
    template = page_templates("release").get_template("index.html")
    html = template.render(label=label, panels=panels, splits=SPLITS, summary=summary, names=NAMES,
                           paired={s: contrasts([t for t in trials if t["split"] == s]) for s in panels},
                           examples=[t for t in trials if training and t["model"] == "pd"
                                     and t["angle_deg"] == 40 and t["eval_seed"] in (1006, 1010)],
                           steps=steps, training=training, videos=videos, match=match,
                           nominal=[t for t in trials if t["split"] == "nominal"])
    (folder/"index.html").write_text(html, encoding="utf-8")
