"""Draw training graphs from a run's ``run.jsonl`` (written by tools/train_d3_1v1.py).

Usage::

    python tools/plot_run.py /content/d5_test            # -> /content/d5_test/plots/*.png
    python tools/plot_run.py RUN_DIR --x minutes          # x axis in wall-clock minutes

Writes three PNGs: ``training.png`` (speed, entropy, KL, value loss, reward, return
std), ``rewards.png`` (per-term reward contribution) and ``eval.png`` (skill
metrics). Reward-stage changes are drawn as dashed lines on every panel, nyaa~
Needs matplotlib (preinstalled on Colab; ``pip install matplotlib`` elsewhere).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
# Categorical slots in fixed order (validated default palette, light surface).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

TRAIN_PANELS = [
    ("e2e_sps", "Speed (M agent-steps/s)", 1e-6),
    ("ent", "Policy entropy (max 4.50)", 1.0),
    ("kl", "Approx. KL per update", 1.0),
    ("vf", "Value loss", 1.0),
    ("reward_raw", "Mean raw reward per step", 1.0),
    ("ret_std", "Return std (normalizer)", 1.0),
    ("steer_change", "Steering change per step (wobble, 0-2)", 1.0),
    ("handbrake_pct", "Handbrake held (% of steps)", 1.0),
    ("boost_pct", "Boost held (% of steps)", 1.0),
]
EVAL_PANELS = [
    ("goals_per_min", "Goals per minute (self-play)", 1.0),
    ("touches_per_min", "Touches per minute", 1.0),
    ("ground_dribble_pct", "Ground dribble (% of time)", 1.0),
    ("air_touches_per_min", "Air touches per minute", 1.0),
    ("saves_per_min", "Saves per minute", 1.0),
    ("goal_side_pct", "Goal-side when defending (%)", 1.0),
    ("win_rate_vs_nexto", "Goal share vs Nexto (%)", 100.0),
    ("kickoff_win_vs_nexto", "Kickoff first touch vs Nexto (%)", 100.0),
    ("kickoff_forward_vs_nexto", "Kickoff ball to Nexto's half (%)", 100.0),
    ("win_rate_vs_pool", "Goal share vs past selves (%)", 100.0),
    ("elo", "Elo (Nexto = 1500)", 1.0),
]
# "?" (QuestionMark) panels: (title, scale, [(key, legend label), ...]), "?" first, Nexto as reference.
QM_PANELS = [
    ("Goal share (%)", 100.0, [("win_rate_vs_qm", "vs ?"), ("win_rate_vs_nexto", "vs Nexto")]),
    ("Goals per eval vs ?", 1.0, [("goals_for_vs_qm", "scored"), ("goals_against_vs_qm", "conceded")]),
    ("Kickoff first touch (%)", 100.0, [("kickoff_win_vs_qm", "vs ?"), ("kickoff_win_vs_nexto", "vs Nexto")]),
]
# Every update, from the training games against each opponent (no extra eval cost).
LIVE_PANELS = [
    ("Goal share in training games (%)", 100.0, [("live_share_vs_qm", "vs ?"), ("live_share_vs_nexto", "vs Nexto")]),
    ("Goals per update vs ?", 1.0, [("live_for_vs_qm", "scored"), ("live_against_vs_qm", "conceded")]),
    ("Goals per update vs Nexto", 1.0, [("live_for_vs_nexto", "scored"), ("live_against_vs_nexto", "conceded")]),
]


def load(run_dir: Path) -> list[dict]:
    """Read run.jsonl; a resume replaces the rows it re-trains.

    A launch that resumes from an older checkpoint re-runs updates the previous
    launch already logged (everything after its last save). Its ``meta`` row
    carries the resume update, so earlier rows past that point are dropped:
    otherwise every line doubles back on itself at the restart.
    """
    rows: list[dict] = []
    with open(run_dir / "run.jsonl", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r["kind"] == "meta":
                rows = [x for x in rows if x["kind"] == "meta" or x["update"] <= r["update"]]
            rows.append(r)
    return rows


def _x(rows: list[dict], mode: str) -> list[float]:
    if mode == "minutes":
        # wall_min restarts on every launch: chain launches end to end.
        out, offset, last = [], 0.0, 0.0
        for r in rows:
            if r["wall_min"] < last:
                offset += last
            last = r["wall_min"]
            out.append(offset + r["wall_min"])
        return out
    return [r["total_agent_steps"] / 1e9 for r in rows]


def _style(ax, title: str, xlabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=10, color=TEXT, pad=6)
    ax.set_xlabel(xlabel, fontsize=8, color=TEXT_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)


def _stage_lines(ax, stages: list[tuple[float, str]]) -> None:
    for x, name in stages:
        ax.axvline(x, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(name, (x, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -10),
                    textcoords="offset points", fontsize=7, color=TEXT_2)


def _panels(rows, panels, xs, stages, xlabel, title, path, markers):
    shown = [(k, t, s) for k, t, s in panels if any(r.get(k) is not None for r in rows)]
    if not shown:
        return False
    cols = 3
    nrows = (len(shown) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(13, 3.1 * nrows), facecolor=SURFACE, squeeze=False)
    for ax, (key, label, scale) in zip(axes.flat, shown):
        pts = [(x, r[key] * scale) for x, r in zip(xs, rows) if r.get(key) is not None]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SERIES[0], linewidth=1.5,
                marker="o" if markers else None, markersize=4,
                markeredgecolor=SURFACE, markeredgewidth=1)
        _style(ax, label, xlabel)
        _stage_lines(ax, stages)
    for ax in list(axes.flat)[len(shown):]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return True


def plot_multi(rows, panels, xs, stages, xlabel, title, path, require) -> bool:
    """One row of panels with several series each; skipped until ``require`` has data."""
    if not any(r.get(require) is not None for r in rows):
        return False
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 3.6), facecolor=SURFACE, squeeze=False)
    for ax, (label, scale, series) in zip(axes.flat, panels):
        for color, (key, name) in zip(SERIES, series):
            pts = [(x, r[key] * scale) for x, r in zip(xs, rows) if r.get(key) is not None]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=1.5, label=name,
                        marker="o" if len(pts) <= 60 else None, markersize=4,
                        markeredgecolor=SURFACE, markeredgewidth=1)
        _style(ax, label, xlabel)
        _stage_lines(ax, stages)
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="best")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return True


def plot_rewards(train, xs, stages, xlabel, title, path, top_n=8) -> bool:
    terms: dict[str, list[tuple[float, float]]] = {}
    for x, r in zip(xs, train):
        for k, v in (r.get("reward_terms") or {}).items():
            if v is not None:
                terms.setdefault(k, []).append((x, v))
    if not terms:
        return False
    # Rank by mean |contribution|; colors follow that fixed order (never cycled).
    ranked = sorted(terms, key=lambda k: -sum(abs(v) for _, v in terms[k]) / len(terms[k]))[:top_n]
    fig, ax = plt.subplots(figsize=(13, 5), facecolor=SURFACE)
    for color, name in zip(SERIES, ranked):
        pts = terms[name]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=1.5, label=name)
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    _style(ax, f"Reward per step by term (top {len(ranked)} by size)", xlabel)
    _stage_lines(ax, stages)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, ncol=4, loc="upper left",
              bbox_to_anchor=(0, -0.12))
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--out", default=None, help="Output folder (default RUN_DIR/plots)")
    p.add_argument("--x", choices=("steps", "minutes"), default="steps")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    rows = load(run_dir)
    out = Path(args.out) if args.out else run_dir / "plots"
    out.mkdir(parents=True, exist_ok=True)
    xlabel = "agent steps (billions)" if args.x == "steps" else "wall-clock minutes"
    xs_all = _x(rows, args.x)
    by_kind: dict[str, tuple[list[dict], list[float]]] = {}
    for r, x in zip(rows, xs_all):
        rs, xs = by_kind.setdefault(r["kind"], ([], []))
        rs.append(r)
        xs.append(x)
    stages = list(zip(by_kind.get("stage", ([], []))[1], [r["stage"] for r in by_kind.get("stage", ([], []))[0]]))
    title = run_dir.name

    wrote = []
    train, txs = by_kind.get("train", ([], []))
    if _panels(train, TRAIN_PANELS, txs, stages, xlabel, f"{title}: training", out / "training.png", False):
        wrote.append("training.png")
    if plot_multi(train, LIVE_PANELS, txs, stages, xlabel, f"{title}: live (every update)", out / "live.png",
                  require="live_for_vs_nexto"):
        wrote.append("live.png")
    if plot_rewards(train, txs, stages, xlabel, f"{title}: reward terms", out / "rewards.png"):
        wrote.append("rewards.png")
    ev, exs = by_kind.get("eval", ([], []))
    if _panels(ev, EVAL_PANELS, exs, stages, xlabel, f"{title}: evaluation", out / "eval.png", True):
        wrote.append("eval.png")
    if plot_multi(ev, QM_PANELS, exs, stages, xlabel, f"{title}: vs ? (QuestionMark)", out / "qm.png",
                  require="win_rate_vs_qm"):
        wrote.append("qm.png")
    print(f"{len(rows)} rows ({len(train)} train, {len(ev)} eval, {len(stages)} stage changes) "
          f"-> {out}: {', '.join(wrote) or 'nothing to plot'}")


if __name__ == "__main__":
    main()
