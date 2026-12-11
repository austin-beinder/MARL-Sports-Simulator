# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-10-11
# Author:  JC Stinson III (LifeHackerIII)
# Usage:
#   - 2026-10-11: Generated this entire file: the report figures (keep-away
#     learning curves per start type, final-results bars, the calibration
#     curve, the goto_target sanity check, training diagnostics) and a
#     markdown table view, styled with a validated light-mode palette and the
#     "emphasis" form (design #23; Phase 3 step 11).
#   - 2026-10-14: Added the PBRS ablation figures (survival-only vs + PBRS
#     learning curves; the coefficient-pilot sweep of closing speed, races won
#     and possession survival), their table views, race columns in the
#     keep-away table, and a validated second series color (slot 2); direct
#     labels for line ends (_end_labels: two close ends split above/below, a
#     lone end avoids the reference lines).
#   - 2026-11-01: Plotting refactor (backlog task 2): moved the CSV/curve/table
#     helpers (read_csv, eval_curves, train_curves, read_table, table_path_for,
#     mean_std, smooth) unchanged to marl/results.py and re-imported them here
#     (step 1). Reworked the figures into manifest-driven kinds (curves, final,
#     diagnostics, goto, sweep, calibration) that take 1-9 arms, with tab10
#     colors that follow the arm label; figure builders now return the figure
#     and a render layer loads, saves (PNG only) and writes the table view;
#     replaced the hard-coded command line with --manifest (step 3). Command
#     line for ad-hoc --arm plots (default kinds per scenario), the --overwrite
#     guard (record renders to their default folder exempt), and warnings for
#     mismatched eval episodes and unfrozen record inputs (step 4). Demo fixes
#     (step 7): close line-end labels stack in rows (3+ no longer overlap); ends
#     in the left half of the axes are labeled to their right, stacking upward
#     clear of the reference-line labels there (arms with different budgets end
#     early, and their labels ran over the y axis and each other); single-seed
#     arms show no "± 0" and legends say "1 seed"; the
#     guard exemption for record renders now needs a .rendered_from marker
#     naming the same manifest, so a record render never clears ad-hoc output
#     that shares its folder name.
#   - 2026-11-13: Curriculum run figures (--curriculum RUN_DIR): every stage of
#     a curriculum run on one step axis, and a close-up of its
#     pass_practice_moving stages. Pylint cleanup: wrapped lines over 100
#     characters; no behaviour change. (Austin Beinder)
#   - 2026-11-23: Fixed a merge (d3040a1) that had left render_manifest's
#     body in a stray second main(), so render_manifest returned None and
#     --curriculum was gone: restored the body, moved --curriculum into the
#     record/ad-hoc main(), and curriculum figures save a PDF too again, as
#     scripts/README.md says. (Austin Beinder)
#   - 2026-11-23: --curriculum also writes <run>_soccer for runs with soccer
#     stages: win / loss / draw rates (training and eval), episode length
#     and reward per step; later a fifth panel, the training win rate per
#     start type, once a stage logs it (kickoff layouts). (Austin Beinder)
#   - 2026-11-25: Citation cleanup (backlog task 9): one Usage entry per PR,
#     oldest first; folded the function-level citations into this header;
#     _end_labels' details went into the #25 and #38 entries; no behaviour
#     change.
#   - 2026-11-27: A plain plot.py renders every golden record
#     (results/golden*/, golden_manifests), each to its own folder, instead of
#     only results/golden/; the per-record render moved into _render (backlog
#     task 16: the golden record split into experiment sets). With 3+ line
#     ends, _declutter separates end labels that still overlap (in line
#     order, inside the axes); curve and goto figures label their ends last,
#     once the layout is final. 1-2 end figures render as before.
#   - 2026-11-28: Removed a repeated 11-23 entry (the merge-fix one, kept
#     above) left by the soccer merges; merged #53's entries into one. Moved
#     from marl/ into the marl/reporting/ package with the other reporting
#     modules (Austin's #38 review); imports and comments updated. Pylint
#     (backlog task 13): removed the unused csv and glob imports, marked the
#     results re-export and a false cell-var-from-loop, two dict literals;
#     no behaviour change.
#     Usage entries put in date order.
#   - 2026-11-28: --curriculum (and curriculum_stages) also take a plain
#     train.py run, as a one-stage run named "run", so a soccer run gets
#     <run>_soccer (backlog task 19); is_plain_run. Every figure is PNG only
#     now (the curriculum figures' PDFs dropped: _save's pdf flag). The
#     soccer figure's start-type panel appears only when a kickoff start
#     occurred, and draws only the start types that did.
#   - 2026-12-05: The soccer figure's self-play panel (docs/self_play_plan.md
#     §4.5), once a stage logs head-to-head games: eval win rates against the
#     stage's starting actor and the lagged snapshot, and the training win
#     rate against pool snapshots; and a fouls panel (docs/foul_plan.md) once a
#     stage calls fouls: fouls per game by kind and the share of steps with a
#     blue-red contact. The halfway-line formation's start types in the
#     start-type panel. (Austin Beinder)
# ==============================================================================
"""Report figures. Reads only CSVs that training, ``scripts/evaluate.py`` and
``scripts/calibrate.py`` already wrote, so making figures never re-runs anything.

What to draw comes from a manifest (``marl/reporting/manifest.py``): each ``[[figure]]`` has a
``kind`` and its arms (or sweep points). The builders (``fig_*``) take loaded data and
return a matplotlib figure; ``render_figure`` loads a figure's inputs and builds it;
``render_manifest`` saves every figure as PNG plus the ``results_tables.md`` table view.

Visual rules (data-viz method, light mode):

* Each learned arm is one colored series: matplotlib's ``tab10`` minus its gray, in
  fixed order, assigned by arm label so an arm keeps its color in every figure of a
  manifest (up to 9 arms; the student waived the colorblind checks, 2026-11-01).
* Scripted baselines are gray context lines, each direct-labeled with its value.
* The shaded band is +/- 1 standard deviation across training seeds (ddof=1, as
  in the evaluation table); the line is the mean.
* Thin solid lines, hairline solid gridlines, text in ink tokens (never series color).
* Every figure has a table view twin: ``results_tables.md`` (plus the source CSVs).
* The PBRS comparison has TWO learned arms: survival-only keeps the accent (slot 1,
  as in every other figure); + PBRS takes categorical slot 2, validated against it.
"""

from __future__ import annotations

import argparse
import json  # AI GENERATED (2026-11-23): lost in a merge
import math
import sys  # AI GENERATED (2026-11-23): lost in a merge
import tomllib  # AI GENERATED (2026-11-23): curriculum.toml (the merge dropped it)
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any  # AI GENERATED (2026-11-23): the merge dropped it

import matplotlib

matplotlib.use("Agg")  # write files only; never open a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402

from marl.common.config import config_from_dict, load_config  # noqa: E402
from marl.reporting.manifest import ARM_KINDS, FigureSpec, Manifest, PointSpec, ad_hoc_manifest, load_manifest  # noqa: E402
from marl.reporting.results import (  # noqa: E402,F401 (re-exported: callers import these from marl.reporting.plots)  pylint: disable=unused-import
    EVAL_METRICS,
    TRAIN_METRICS,
    Arm,
    eval_curves,
    eval_mismatch,
    mean_std,
    read_csv,
    read_table,
    run_config,
    smooth,
    table_path_for,
    train_curves,
)

# Light-mode tokens from the data-viz reference palette.
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# Arm colors: tab10 without its gray (#7f7f7f), which would read as a baseline.
PALETTE = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#bcbd22", "#17becf")
CONTEXT = MUTED  # de-emphasis gray for reference/context marks (always direct-labeled)
BAND_ALPHA = 0.12

TRIVIAL = ("random", "still", "untrained")  # baselines that never learn to evade
CURVE_PANELS = (("len_mean_possession", "Possession starts"), ("len_mean_free_ball", "Free-ball starts"))


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "text.color": INK_2,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "legend.frameon": False,
        }
    )


# --- Data shapes ----------------------------------------------------------------------
@dataclass(frozen=True)
class Series:
    """One arm's loaded curves (arrays [n_runs, n_points] plus ``env_steps``) and its color."""

    label: str
    color: str
    curves: dict[str, np.ndarray]

    @property
    def n(self) -> int:
        return len(next(v for k, v in self.curves.items() if k != "env_steps"))


@dataclass(frozen=True)
class SweepPoint:
    """One x position of a sweep: the PPO (stochastic) rows of its per-run evaluation CSV."""

    x: float
    label: str | None
    rows: list[dict[str, float]]

    @property
    def name(self) -> str:
        return self.label or f"{self.x:g}"


def assign_colors(figures: Sequence[FigureSpec]) -> dict[str, str]:
    """Arm label -> color for a whole manifest. Explicit ``color`` overrides win; the other
    labels take the unused palette slots in order of first appearance."""
    colors: dict[str, str] = {}
    for f in figures:
        for a in f.arms:
            if a.color is not None:
                if colors.get(a.label, a.color) != a.color:
                    raise ValueError(f"arm {a.label!r} is given two colors ({colors[a.label]} and {a.color})")
                colors[a.label] = a.color
    free = [c for c in PALETTE if c not in colors.values()]
    for f in figures:
        for a in f.arms:
            if a.label not in colors:
                if not free:
                    raise ValueError(f"more than {len(PALETTE)} distinct arm labels; give some arms an explicit color")
                colors[a.label] = free.pop(0)
    return colors


# --- Marks ----------------------------------------------------------------------------
def _mean_band(ax, x: np.ndarray, Y: np.ndarray, color: str) -> tuple[np.ndarray, np.ndarray]:
    m, sd = mean_std(Y)
    ax.fill_between(x, m - sd, m + sd, color=color, alpha=BAND_ALPHA, linewidth=0, zorder=2)
    ax.plot(x, m, color=color, zorder=3)
    return m, sd


def _end_dot(ax, x: float, y: float, color: str) -> None:
    ax.plot([x], [y], "o", ms=8, color=color, mec=SURFACE, mew=2, zorder=5)


def _reference(ax, y: float, text: str, above: bool, right: bool = False) -> None:
    ax.axhline(y, color=CONTEXT, linewidth=1.5, zorder=1)
    ax.annotate(
        text,
        xy=(0.99 if right else 0.01, y),
        xycoords=("axes fraction", "data"),
        xytext=(0, 4 if above else -4),
        textcoords="offset points",
        ha="right" if right else "left",
        va="bottom" if above else "top",
        fontsize=9,
        color=INK_2,
    )


def _end_label(ax, x: float, y: float, text: str, refs: Sequence[float], series: np.ndarray) -> None:
    """Label the line end where it can't collide: away from a reference line that is
    close (< 8% of the y-range), otherwise on the side the line is NOT arriving from.
    Call after the y-limits are final."""
    lo, hi = ax.get_ylim()
    close = [r for r in refs if abs(r - y) < 0.08 * (hi - lo)]
    if close:
        above = min(close, key=lambda r: abs(r - y)) < y
    else:
        above = len(series) < 2 or series[-1] >= series[-2]  # rising into the end -> label above
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(-8, 9 if above else -9),
        textcoords="offset points",
        ha="right",
        va="bottom" if above else "top",
        fontsize=9.5,
        fontweight="semibold",
        color=INK,
    )


def _end_labels(ax, ends: Sequence[tuple[float, float, str]], refs: Sequence[float]) -> None:
    """Direct-label several line ends at once. Each half of the axes is handled apart
    (labels on opposite halves can't collide). Ends closer than 8% of the y-range form a
    group. Right half (labels to the left of the end): the group's highest label goes
    above its line, the others stack in rows below. Left half (labels to the right of the
    end): the group stacks upward from its lowest end, clear of the reference-line labels
    drawn below their lines at the left. A lone end avoids a nearby reference line (else
    goes above). With 3+ ends (task 16), a right-half group's labels start centered on their
    own ends instead of in rows, and _declutter then spreads whatever still overlaps. Call
    after the x- and y-limits are final (and with 3+ ends, after the figure's title and
    legend, so the layout is final too)."""
    lo, hi = ax.get_ylim()
    x0, x1 = ax.get_xlim()
    near = 0.08 * (hi - lo)
    many = len(ends) >= 3  # 1-2 ends: the rules below never collide, and their figures stay as they were
    placed = []  # (right half?, line-end y, annotation)
    for right in (True, False):
        side = [k for k, e in enumerate(ends) if (e[0] > x0 + 0.5 * (x1 - x0)) == right]
        # high to low on the right (row 0 = the highest); low to high on the left (row 0 = the lowest)
        order = sorted(side, key=lambda k: (ends[k][1], k), reverse=right)
        for i, k in enumerate(order):
            x, y, text = ends[k]
            row = 0  # position within its group of close ends
            while i - row - 1 >= 0 and abs(ends[order[i - row - 1]][1] - ends[order[i - row]][1]) < near:
                row += 1
            grouped = row > 0 or (i + 1 < len(order) and abs(y - ends[order[i + 1]][1]) < near)
            va = None
            if not grouped:
                close = [r for r in refs if abs(r - y) < near]
                # min() runs the lambda at once, so it can't see a later y
                above = not close or min(close, key=lambda r: abs(r - y)) < y  # pylint: disable=cell-var-from-loop
                dy = 9 if above else -9
            elif right and many:
                va, dy = "center", 0
            elif right:
                above, dy = row == 0, 9 if row == 0 else -9 - 12 * (row - 1)
            else:
                above, dy = True, 9 + 12 * row
            ann = ax.annotate(text, xy=(x, y), xytext=(-8 if right else 8, dy), textcoords="offset points",
                              ha="right" if right else "left", va=va or ("bottom" if above else "top"),
                              fontsize=9.5, fontweight="semibold", color=INK)
            if many:  # a surface-colored halo: centered or spread labels can sit on a curve
                ann.set_path_effects([withStroke(linewidth=3, foreground=SURFACE)])
            placed.append((right, y, ann))

    if many:
        _declutter(ax, placed)


def _cluster_span(members: Sequence[int], heights: Sequence[float], wanted: Sequence[float],
                  pad: float) -> tuple[float, float]:
    """(bottom, top) of a cluster of labels stacked ``pad`` apart, centered on the mean of
    their wanted centers."""
    total = sum(heights[i] for i in members) + pad * (len(members) - 1)
    mid = float(np.mean([wanted[i] for i in members]))
    return mid - total / 2, mid + total / 2


def _declutter(ax, placed: Sequence[tuple[bool, float, Any]], pad: float = 2.0) -> None:
    """Shift end labels vertically so none overlap, each as little as possible (task 16: five
    curves ending spread over the axis, where neighbouring groups' labels met). Per half of the
    axes, in the order of their line ends: overlapping labels merge into a cluster, stacked
    ``pad`` pixels apart and centered on where its labels wanted to be, until no clusters
    overlap; then the labels are pushed back inside the axes. Measures the drawn labels, so it
    draws the figure once."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = ax.get_window_extent(renderer)
    for right in (True, False):
        side = sorted((p for p in placed if p[0] == right), key=lambda p: p[1])
        ext = [ann.get_window_extent(renderer) for _, _, ann in side]
        heights = [e.height for e in ext]
        wanted = [e.y0 + e.height / 2 for e in ext]  # centers
        clusters = [[i] for i in range(len(ext))]  # consecutive runs, low to high
        while True:
            spans = [_cluster_span(c, heights, wanted, pad) for c in clusters]
            clash = next((j for j in range(1, len(clusters)) if spans[j][0] < spans[j - 1][1] + pad), None)
            if clash is None:
                break
            clusters[clash - 1:clash + 1] = [clusters[clash - 1] + clusters[clash]]

        bottoms = []
        for c in clusters:
            b = _cluster_span(c, heights, wanted, pad)[0]
            for i in c:
                bottoms.append(b)
                b += heights[i] + pad

        floor = box.y0 + pad  # bottom-up: inside the axes' bottom, keeping the gaps
        for i, h in enumerate(heights):
            bottoms[i] = max(bottoms[i], floor)
            floor = bottoms[i] + h + pad

        ceiling = box.y1 - pad  # top-down: inside the axes' top, keeping the gaps
        for i in reversed(range(len(heights))):
            bottoms[i] = min(bottoms[i], ceiling - heights[i])
            ceiling = bottoms[i] - pad

        for (_, _, ann), e, bottom in zip(side, ext, bottoms):
            if abs(bottom - e.y0) > 1e-6:  # pixels -> the annotation's offset unit (points)
                ann.xyann = (ann.xyann[0], ann.xyann[1] + (bottom - e.y0) * 72.0 / fig.dpi)


def _label_ends(ax, ends: Sequence[tuple[float, float, str, np.ndarray]], refs: Sequence[float]) -> None:
    """One arm: label by the line's direction; several: split close ends apart."""
    if len(ends) == 1:
        x, y, text, m = ends[0]
        _end_label(ax, x, y, text, refs, m)
    else:
        _end_labels(ax, [e[:3] for e in ends], refs)


def _suptitle(fig, text: str, fontsize: float = 12) -> None:
    fig.suptitle(text, x=0.01, ha="left", color=INK, fontsize=fontsize, fontweight="semibold")


def _series_legend(fig, series: Sequence[Series], context: str | None = None) -> None:
    handles: list = [(Patch(facecolor=s.color, alpha=BAND_ALPHA, linewidth=0), Line2D([], [], color=s.color, linewidth=2))
                     for s in series]
    labels = [f"{s.label}: mean, shaded ± 1 std over {s.n} seeds" if s.n > 1 else f"{s.label}: mean over 1 seed"
              for s in series]
    if context:
        handles.append(Line2D([], [], color=CONTEXT, linewidth=1.5))
        labels.append(context)
    fig.legend(handles, labels, loc="outside lower center", ncols=min(len(labels), 3), fontsize=9)


def _keepaway_refs(ax, baselines: dict[str, dict[str, float]] | None, key: str) -> list[float]:
    """The scripted reference lines of a keep-away panel (whichever the table has)."""
    if baselines is None:
        return []
    refs = []
    if "flee" in baselines:
        flee = baselines["flee"][key]
        _reference(ax, flee, f"flee (scripted): {flee:.0f}", above=True)
        refs.append(flee)
    trivial = [p for p in TRIVIAL if p in baselines]
    if trivial:
        value = float(np.mean([baselines[p][key] for p in trivial]))
        _reference(ax, value, f"{' / '.join(trivial)}: {value:.0f}", above=False)
        refs.append(value)
    return refs


def _save(fig, out_dir: Path, name: str) -> Path:
    path = out_dir / f"{name}.png"  # PNG only (2026-11-28: the curriculum figures' PDFs dropped too)
    fig.savefig(path, dpi=200, metadata={"Software": None})  # no version stamp: fewer byte changes
    plt.close(fig)
    return path


# --- Figure builders (loaded data in, figure out) ---------------------------------------------
def fig_curves(series: Sequence[Series], baselines: dict[str, dict[str, float]] | None = None,
               title: str | None = None, ylim: tuple[float, float] | None = None) -> Figure:
    """Keep-away evaluation curves per start type, one mean +/- std band per arm."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, layout="constrained")
    if ylim:
        axes[0].set_ylim(*ylim)
    pending = []
    for ax, (key, panel) in zip(axes, CURVE_PANELS):
        refs = _keepaway_refs(ax, baselines, key)
        ends = []
        for s in series:
            x = s.curves["env_steps"] / 1e6
            m, sd = _mean_band(ax, x, s.curves[key], s.color)
            _end_dot(ax, x[-1], m[-1], s.color)
            ends.append((x[-1], m[-1], f"{s.label} {m[-1]:.0f}" + (f" ± {sd[-1]:.0f}" if s.n > 1 else ""), m))
        pending.append((ax, ends, refs))
        ax.set_title(panel)
        ax.set_xlabel("Environment steps (millions)")
        ax.set_xlim(0, max(e[0] for e in ends) * 1.02)
    axes[0].set_ylabel("Mean episode length (control steps)")
    _suptitle(fig, title or "Keep-away: survival on the fixed evaluation episodes during training")
    _series_legend(fig, series, "scripted baselines (values labeled)" if baselines else None)
    for ax, ends, refs in pending:  # last: the shared y-limits and the layout are final
        _label_ends(ax, ends, refs)
    return fig


BASELINE_ROWS = (("flee", "flee (scripted)"), ("random", "random"), ("still", "stand still"),
                 ("untrained", "untrained PPO"))


def fig_final(arms: Sequence[tuple[str, str, dict[str, dict[str, float]]]],
              baselines: dict[str, dict[str, float]] | None = None, title: str | None = None) -> Figure:
    """Final evaluation bars: each arm's PPO (stochastic, deterministic), then the baselines."""
    rows = []  # (name, row, color)
    for label, color, table in arms:
        for policy, mode in (("ppo", "stochastic"), ("ppo_deterministic", "deterministic")):
            if policy in table:
                rows.append((f"{label} ({mode})", table[policy], color))
    if baselines is not None:
        rows += [(name, baselines[p], CONTEXT) for p, name in BASELINE_ROWS if p in baselines]
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, max(3.8, 1.1 + 0.45 * len(rows))), sharey=True, layout="constrained")
    for ax, (key, panel) in zip(axes, CURVE_PANELS):
        vals = np.array([r[key] for _, r, _ in rows])
        stds = np.array([r[f"{key}_seed_std"] for _, r, _ in rows])
        ax.barh(y, vals, height=0.5, color=[c for _, _, c in rows], zorder=2)
        for yi, v, s in zip(y, vals, stds):
            has_spread = math.isfinite(s)
            if has_spread:
                ax.errorbar(v, yi, xerr=s, fmt="none", ecolor=INK_2, elinewidth=1, capsize=3, zorder=3)
            ax.annotate(
                f"{v:.1f} ± {s:.1f}" if has_spread else f"{v:.1f}",
                xy=(v + (s if has_spread else 0.0), yi),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=INK_2,
            )
        ax.set_yticks(y, [name for name, _, _ in rows])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", visible=True)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, float(np.nanmax(vals + np.nan_to_num(stds))) * 1.32)
        ax.set_xlabel("Mean episode length (control steps)")
        ax.set_title(panel)
    _suptitle(fig, title or "Keep-away: final evaluation (same fixed episodes for every policy)")
    handles = [Patch(color=color) for _, color, _ in arms]
    labels = [f"{label} (learned); error bars ± 1 std over {n} seeds" if (n := int(table["ppo"]["n_seeds"])) > 1
              else f"{label} (learned); 1 seed" for label, _, table in arms]
    if baselines is not None:
        handles.append(Patch(color=CONTEXT))
        labels.append("baselines")
    fig.legend(handles, labels, loc="outside lower center", ncols=min(len(labels), 3), fontsize=9)
    return fig


def fig_calibration(rows: Sequence[dict[str, str]], chosen: float, carrier: float, title: str | None = None) -> Figure:
    speeds = sorted({float(r["red_max_speed"]) for r in rows})

    def survival(policies: Sequence[str]) -> np.ndarray:
        return np.array(
            [100 * np.mean([float(r["survival"]) for r in rows if float(r["red_max_speed"]) == v and r["policy"] in policies])
             for v in speeds]
        )

    flee, trivial = survival(["flee"]), survival(["random", "still"])
    fig, ax = plt.subplots(figsize=(6.6, 4.3), layout="constrained")
    ax.axhspan(30, 70, color=GRID, alpha=0.6, linewidth=0, zorder=0)
    ax.annotate("target band 30–70%", xy=(0.01, 70), xycoords=("axes fraction", "data"), xytext=(0, -4),
                textcoords="offset points", va="top", fontsize=9, color=INK_2)
    for v, text in ((carrier, f"carrier speed {carrier:g} m/s"), (chosen, f"chosen: {chosen:g} m/s")):
        ax.axvline(v, color=AXIS if v == carrier else INK_2, linewidth=1, zorder=1)
        ax.annotate(text, xy=(v, 98), xytext=(4, 0), textcoords="offset points", va="top", fontsize=9, color=INK_2)
    ax.plot(speeds, trivial, color=CONTEXT, linewidth=1.5, zorder=2)
    ax.plot(speeds, flee, color=PALETTE[0], marker="o", ms=8, mec=SURFACE, mew=2, zorder=3)
    ax.annotate("flee (scripted)", xy=(speeds[-1], flee[-1]), xytext=(0, 10), textcoords="offset points",
                ha="right", va="bottom", fontsize=9.5, fontweight="semibold", color=INK)
    ax.annotate("random / still", xy=(speeds[-1], trivial[-1]), xytext=(0, -8), textcoords="offset points",
                ha="right", va="top", fontsize=9, color=INK_2)
    if chosen in speeds:
        y = flee[speeds.index(chosen)]
        ax.annotate(f"{y:.0f}%", xy=(chosen, y), xytext=(8, 4), textcoords="offset points", fontsize=9.5,
                    fontweight="semibold", color=INK)
    ax.set_ylim(0, 100)
    ax.set_xlim(speeds[0] - 0.02, speeds[-1] + 0.02)
    ax.set_xlabel("Red max speed (m/s)")
    ax.set_ylabel("Survival (% of max episode length)")
    ax.set_title(title or "Calibrating red's speed against the scripted flee policy")
    ax.legend(
        [Line2D([], [], color=PALETTE[0], marker="o", ms=7, mec=SURFACE, mew=1.5),
         Line2D([], [], color=CONTEXT, linewidth=1.5), Patch(color=GRID, alpha=0.6)],
        ["flee (scripted)", "random / still (overlap)", "target band"],
        loc="lower left",
        fontsize=9,
    )
    return fig


def fig_goto(series: Sequence[Series], baselines: dict[str, dict[str, float]] | None = None,
             title: str | None = None, ylim: tuple[float, float] | None = None) -> Figure:
    """goto_target: mean distance to the target (= minus the reward) during training."""
    fig, ax = plt.subplots(figsize=(6.6, 4.5), layout="constrained")
    refs: list[float] = []
    if baselines is not None:
        oracle = -baselines["oracle"]["mean_reward"]
        trivial = -float(np.mean([baselines[p]["mean_reward"] for p in ("random", "still")]))
        ylim = ylim or (0, trivial * 1.18)
        _reference(ax, oracle, f"oracle (straight to target): {oracle:.2f} m", above=True)
        _reference(ax, trivial, f"random / still: {trivial:.1f} m", above=True)
        refs = [oracle, trivial]
    if ylim:
        ax.set_ylim(*ylim)
    ends = []
    for s in series:
        x = s.curves["env_steps"] / 1e3
        m, sd = _mean_band(ax, x, -s.curves["mean_reward"], s.color)  # reward = -distance (m)
        _end_dot(ax, x[-1], m[-1], s.color)
        ends.append((x[-1], m[-1], f"{s.label} {m[-1]:.2f}" + (f" ± {sd[-1]:.2f}" if s.n > 1 else "") + " m", m))
    ax.set_xlim(0, max(e[0] for e in ends) * 1.02)
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("Mean distance to target (m), lower is better")
    ax.set_title(title or "goto_target sanity check")
    _series_legend(fig, series, "references (values labeled)" if baselines else None)
    _label_ends(ax, ends, refs)  # last: the layout is final
    return fig


def fig_diagnostics(series: Sequence[Series], title: str | None = None, window: int = 9) -> Figure:
    x_panels = (
        ("entropy", "Policy entropy (nats; max 0 = uniform)"),
        ("explained_variance", "Critic explained variance"),
        ("approx_kl", "Approx. KL(old || new) per update"),
        ("clip_frac", "Fraction of ratios clipped"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, layout="constrained")
    for ax, (key, panel) in zip(axes.flat, x_panels):
        for s in series:
            _mean_band(ax, s.curves["env_steps"] / 1e6, smooth(s.curves[key], window), s.color)
        ax.set_title(panel, fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("Environment steps (millions)")
    counts = {s.n for s in series}
    seeds = f"{(n := counts.pop())} seed{'s' if n != 1 else ''}" if len(counts) == 1 else "each arm's seeds"
    _suptitle(fig, f"{title or 'PPO training diagnostics'} (mean ± 1 std over {seeds}; {window}-iteration moving average)",
              fontsize=11)
    if len(series) > 1:
        _series_legend(fig, series)
    return fig


SWEEP_METRICS = ("approach_m_per_step", "approach_alignment", "pickup_rate", "len_mean_possession",
                 "len_mean_free_ball", "env_steps")
SWEEP_PANELS = (  # key, title, y label, scale, value format, y-limits
    ("approach_m_per_step", "Closing speed on the loose ball", "Meters closed per control step", 1.0, "{:.3f}", (0, 0.11)),
    ("pickup_rate", "Races won", "% of free-ball evaluation starts", 100.0, "{:.0f}%", (0, 105)),
    ("len_mean_possession", "Survival in possession starts", "Mean episode length (control steps)", 1.0, "{:.0f}", (50, 175)),
)


def sweep_points(specs: Sequence[PointSpec]) -> tuple[list[SweepPoint], dict[str, float]]:
    """Load each point's per-run evaluation CSV: its PPO (stochastic) rows, plus the flee
    baseline (the same in every file: same fixed episodes). Sorted by x."""
    points, flee = [], None
    for spec in specs:
        rows = read_csv(_need(spec.table.path))
        ppo = [{k: float(v) for k, v in r.items() if k not in ("policy", "run")} for r in rows if r["policy"] == "ppo"]
        if not ppo:
            raise ValueError(f"{spec.table.path}: no PPO rows (was it written by scripts/evaluate.py?)")
        points.append(SweepPoint(spec.x, spec.label, ppo))
        if flee is None:
            flee = next(({k: float(v) for k, v in r.items() if k not in ("policy", "run")}
                         for r in rows if r["policy"] == "flee"), None)
    if flee is None:
        raise ValueError("the sweep files hold no flee rows (were they written by scripts/evaluate.py?)")
    return sorted(points, key=lambda p: p.x), flee


def sweep_table(points: Sequence[SweepPoint]) -> dict[str, dict[str, float]]:
    """Mean and seed std per point, in the shape ``table_markdown`` takes."""
    table = {}
    for p in sorted(points, key=lambda q: q.x):
        out: dict[str, float] = {"n_seeds": len(p.rows)}
        for k in SWEEP_METRICS:
            vals = np.array([r[k] for r in p.rows])
            out[k] = float(vals.mean())
            out[f"{k}_seed_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        table[p.name] = out
    return table


def fig_sweep(points: Sequence[SweepPoint], flee: dict[str, float], highlight: float | None = None,
              title: str | None = None, x_label: str | None = None) -> Figure:
    """One position per x value (ordinal: the values needn't be evenly spaced), seeds as
    faint dots behind the mean; flee as the gray "runs straight at it" reference."""
    color = PALETTE[0]
    xs = [p.x for p in points]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
    for ax, (key, panel, ylabel, scale, fmt, ylim) in zip(axes, SWEEP_PANELS):
        ax.set_ylim(*ylim)
        near = 0.08 * (ylim[1] - ylim[0])
        ref = flee[key] * scale
        _reference(ax, ref, f"flee (scripted): {fmt.format(ref)}", above=False, right=True)
        means = []
        for i, p in enumerate(points):
            vals = np.array([r[key] for r in p.rows]) * scale
            # clip_on=False: a 0% point sits ON the baseline and must show whole
            ax.plot(np.full(len(vals), i), vals, "o", ms=5, color=color, alpha=0.35, mew=0, zorder=2, clip_on=False)
            means.append(float(vals.mean()))
            if i == 0 or p.x == highlight:  # label selectively: the first point vs the highlighted one
                # Clear the seed dots: above the cluster, or below it if a reference line is close above.
                above = not 0 <= ref - vals.max() < near
                ax.annotate(fmt.format(means[-1]), xy=(i, vals.max() if above else vals.min()),
                            xytext=(0, 7 if above else -7), textcoords="offset points", ha="center",
                            va="bottom" if above else "top", fontsize=9.5, fontweight="semibold", color=INK)
        ax.plot(range(len(points)), means, color=color, marker="o", ms=8, mec=SURFACE, mew=2, zorder=3, clip_on=False)
        # Tick labels wrap at the first space ("0 (survival only)" -> two lines) to stay narrow.
        ax.set_xticks(range(len(points)), [p.name.replace(" ", "\n", 1) + ("\n(chosen)" if p.x == highlight else "")
                                           for p in points])
        if highlight in xs:  # mark the highlighted value on its tick label, in ink (no extra line through the data)
            tick = ax.get_xticklabels()[xs.index(highlight)]
            tick.set_color(INK)
            tick.set_fontweight("semibold")
        ax.set_xlim(-0.5, len(points) - 0.5)
        ax.set_xlabel(x_label or "Swept value")
        ax.set_ylabel(ylabel)
        ax.set_title(panel, fontsize=10)
    _suptitle(fig, title or "Sweep")
    counts = [len(p.rows) for p in points]
    common = max(set(counts), key=counts.count)
    others = [f"{len(p.rows)} at {p.name}" for p in points if len(p.rows) != common]
    n_text = f"{common} per point" + (f"; {', '.join(others)}" if others else "")
    handles = [
        Line2D([], [], color=color, marker="o", ms=7, mec=SURFACE, mew=1.5),
        Line2D([], [], linestyle="", marker="o", ms=5, color=color, alpha=0.35, mew=0),
        Line2D([], [], color=CONTEXT, linewidth=1.5),
    ]
    labels = [f"PPO, stochastic eval: mean over training seeds ({n_text})", "individual training seeds",
              "flee (scripted): runs straight at a loose ball"]
    fig.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=9)
    return fig


# --- Table view -----------------------------------------------------------------------
def table_markdown(title: str, table: dict[str, dict[str, float]], columns: Sequence[tuple[str, ...]],
                   first: str = "policy") -> str:
    """Columns are (key, name) or (key, name, format spec); the default format is ".2f"."""

    def cell(row: dict[str, float], key: str, fmt: str) -> str:
        v, s = row.get(key, float("nan")), row.get(f"{key}_seed_std", float("nan"))
        if not math.isfinite(v):
            return "-"
        return f"{v:{fmt}} ± {s:{fmt}}" if math.isfinite(s) else f"{v:{fmt}}"

    head = f"| {first} | seeds | " + " | ".join(c[1] for c in columns) + " |"
    sep = "|---|---|" + "---|" * len(columns)
    body = [f"| {p} | {int(r['n_seeds'])} | " + " | ".join(cell(r, c[0], c[2] if len(c) > 2 else ".2f") for c in columns) + " |"
            for p, r in table.items()]
    return "\n".join([f"### {title}", "", head, sep, *body, ""])


KEEPAWAY_COLUMNS = (
    ("len_mean", "overall length"), ("len_mean_possession", "possession starts"),
    ("len_mean_free_ball", "free-ball starts"), ("frac_truncated", "fraction truncated"),
    ("pickup_rate", "free-ball races won (0-1)"), ("approach_m_per_step", "closing speed (m/step)", ".4f"),
)
SWEEP_COLUMNS = (
    ("approach_m_per_step", "closing speed (m/step)", ".4f"), ("approach_alignment", "alignment (cos)"),
    ("pickup_rate", "races won (0-1)"), ("len_mean_possession", "possession starts"),
    ("len_mean_free_ball", "free-ball starts"), ("env_steps", "env steps", ".0f"),
)
COLUMNS = {"keepaway": KEEPAWAY_COLUMNS, "sweep": SWEEP_COLUMNS, "goto": (("mean_reward", "mean reward (-m)"),)}


# --- Rendering (manifest in, files out) ---------------------------------------------------
class MissingInput(FileNotFoundError):
    """An input a figure or table needs hasn't been written yet (e.g. no evaluate.py table)."""


def _need(path: str | Path) -> Path:
    path = Path(path)
    if not path.exists():
        raise MissingInput(f"{path} not found")
    return path


def _arm_table(arm: Arm) -> dict[str, dict[str, float]]:
    path = arm.table_path()
    if not path.exists():
        raise MissingInput(f"arm {arm.label!r} has no evaluation table {path}; "
                           f"run `python scripts/evaluate.py \"{arm.runs}\"` first")
    return read_table(path)


def _shared_config(path: str | Path):
    """The ``shared`` config of a run's config.json (or of a TOML config file)."""
    path = _need(path)
    if path.suffix == ".toml":
        return load_config(path).shared
    return config_from_dict(json.loads(path.read_text(encoding="utf-8"))).shared


def render_figure(spec: FigureSpec, colors: dict[str, str]) -> Figure:
    """Load one figure's inputs and build it. Raises MissingInput before drawing anything."""
    arms = [a.to_arm() for a in spec.arms]
    base = _arm_table(next(a for a in arms if a.label == spec.baselines)) if spec.baselines else None

    def series(load) -> list[Series]:
        return [Series(a.label, colors[a.label], load(a)) for a in arms]

    if spec.kind == "curves":
        return fig_curves(series(lambda a: a.eval_curves()), base, spec.title, spec.ylim)
    if spec.kind == "final":
        return fig_final([(a.label, colors[a.label], _arm_table(a)) for a in arms], base, spec.title)
    if spec.kind == "diagnostics":
        return fig_diagnostics(series(lambda a: a.train_curves()), spec.title, spec.window or 9)
    if spec.kind == "goto":
        return fig_goto(series(lambda a: a.eval_curves()), base, spec.title, spec.ylim)
    if spec.kind == "sweep":
        points, flee = sweep_points(spec.points)
        return fig_sweep(points, flee, spec.highlight, spec.title, spec.x_label)
    if spec.kind == "calibration":
        rows = read_csv(_need(spec.csv.path))
        cfg = _shared_config(spec.config.path)
        return fig_calibration(rows, cfg.red_max_speed, cfg.max_speed * cfg.carry_speed_factor, spec.title)
    raise ValueError(f"unknown figure kind {spec.kind!r}")  # the manifest loader already rejects these


def render_tables(manifest: Manifest) -> tuple[list[str], list[str]]:
    """The ``results_tables.md`` sections in manifest order, plus notes for skipped ones."""
    sweeps = {f.name: f for f in manifest.figures if f.kind == "sweep"}
    sections, notes = [], []
    for t in manifest.tables:
        try:
            if t.source is not None:
                table = read_table(_need(t.source.path))
            else:
                table = sweep_table(sweep_points(sweeps[t.sweep].points)[0])
        except MissingInput as e:
            notes.append(f"skipped table {t.title!r}: {e}")
            continue
        title = t.title
        if "{n_runs}" in title and "ppo" in table:
            title = title.replace("{n_runs}", str(int(table["ppo"]["n_seeds"])))
        sections.append(table_markdown(title, table, COLUMNS[t.columns], first=t.first or "policy"))
    return sections, notes


def render_manifest(manifest: Manifest, out_dir: Path) -> tuple[list[Path], list[str]]:
    """Write every figure (PNG) and the table view into ``out_dir``. A figure or table whose
    inputs are missing is skipped with a note; anything else wrong is an error."""
    ### AI GENERATED (2026-11-23): restored the body a merge (d3040a1) had moved into a stray main()
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = assign_colors(manifest.figures)
    made: list[Path] = []
    notes: list[str] = []
    for spec in manifest.figures:
        for warning in eval_mismatch([a.to_arm() for a in spec.arms]):
            if f"warning: {warning}" not in notes:  # ad-hoc figures share their arms: say it once
                notes.append(f"warning: {warning}")
        try:
            fig = render_figure(spec, colors)
        except MissingInput as e:
            notes.append(f"skipped {spec.name}: {e}")
            continue
        made.append(_save(fig, out_dir, spec.name))
    sections, table_notes = render_tables(manifest)
    notes += table_notes
    if sections:
        path = out_dir / "results_tables.md"
        path.write_text("\n".join(sections), encoding="utf-8")
        made.append(path)
    return made, notes
    ### END AI GENERATED


### AI GENERATED (2026-11-13)
# --- Curriculum runs ------------------------------------------------------------------
# A curriculum run (curriculum/runner.py) is a folder of stage folders <NN>_<name>, each an
# ordinary training run, plus the curriculum.toml it ran. These figures put its stages end to end
# on one step axis. Training lines are trailing means over iterations; eval points are the
# stochastic policy on the stage's real task.
STAGE_BAND = "#f1f0ec"  # every other stage's background: a shade off SURFACE
# AI GENERATED (2026-11-23): the old ACCENT / SERIES_2 colors the refactor removed, as the
# palette's first two slots (the training and eval lines)
ACCENT, SERIES_2 = PALETTE[0], PALETTE[1]  # AI GENERATED


def curriculum_stages(run_dir: str | Path) -> list[tuple[Path, dict[str, Any], dict[str, Any]]]:
    """The stages of the run's latest attempt, in order: (folder, its table in the run's
    curriculum.toml, its config.json). Stops at the first stage with no training rows yet, or whose
    train.csv is older than the previous stage's: a ``--start-at`` restart can leave the old later
    stages on disk until it gets to them. A plain train.py run (no curriculum.toml) is one stage,
    named "run"."""
    run_dir = Path(run_dir)
    if is_plain_run(run_dir):  # AI GENERATED (2026-11-28: plain train.py runs)
        return _plain_run_stage(run_dir)  # AI GENERATED
    spec = tomllib.loads((run_dir / "curriculum.toml").read_text(encoding="utf-8"))["stage"]
    stages, newest = [], 0.0
    for k, stage in enumerate(spec, 1):
        d = run_dir / f"{k:02d}_{stage['name']}"
        train = d / "train.csv"
        if not train.exists() or train.stat().st_mtime < newest or not read_csv(train):
            break
        newest = train.stat().st_mtime
        stages.append((d, stage, json.loads((d / "config.json").read_text(encoding="utf-8"))))
    return stages


### AI GENERATED (2026-11-28: plain train.py runs in the stage figures)
def is_plain_run(run_dir: str | Path) -> bool:
    """A plain train.py run folder: train.csv at the top, no curriculum.toml."""
    run_dir = Path(run_dir)
    return not (run_dir / "curriculum.toml").exists() and (run_dir / "train.csv").exists()


def _plain_run_stage(run_dir: Path) -> list[tuple[Path, dict[str, Any], dict[str, Any]]]:
    """A plain run as a curriculum's one stage: the folder, a stage table with its step cap (from
    config.json), and its config. Empty while it has no training rows."""
    if not read_csv(run_dir / "train.csv"):
        return []
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    return [(run_dir, {"name": "run", "total_steps": cfg["run"]["total_steps"]}, cfg)]
### END AI GENERATED


def _stage_data(d: Path) -> tuple[list[dict[str, str]], list[dict[str, str]], bool]:
    """A stage's train.csv rows, its stochastic eval.csv rows, and whether it finished
    (final.pt)."""
    evals = ([r for r in read_csv(d / "eval.csv") if r["mode"] == "stochastic"]
             if (d / "eval.csv").exists() else [])
    return read_csv(d / "train.csv"), evals, (d / "checkpoints" / "final.pt").exists()


def _nan_col(rows: Sequence[dict[str, str]], key: str) -> np.ndarray:
    """A column as floats, NaN where it's missing or empty (e.g. the gate columns of an ungated
    stage)."""
    return np.array([float(r[key]) if r.get(key) not in (None, "") else np.nan for r in rows])


def _trailing_mean(y: np.ndarray, n: int) -> np.ndarray:
    """The mean of each point and the n - 1 before it, ignoring NaN."""
    out = np.full(len(y), np.nan)
    for i in range(len(y)):
        w = y[max(0, i - n + 1):i + 1]
        w = w[np.isfinite(w)]
        if w.size:
            out[i] = w.mean()
    return out


def _stage_span(off: float, x: np.ndarray, stage: dict[str, Any], finished: bool) -> float:
    """Where a stage ends on the shared axis (thousands of steps): its last row if it finished,
    else its step cap, so an unfinished stage shows how far along it is."""
    return float(x[-1]) if finished else off + stage["total_steps"] / 1e3


def fig_curriculum(run_dir: str | Path, out_dir: Path) -> Path:
    """Every stage of a curriculum run end to end: episode length (training and eval), each stage's
    gate against its threshold (with its level changes), and the reward per step."""
    run_dir = Path(run_dir)
    stages = curriculum_stages(run_dir)
    if not stages:
        raise ValueError(f"{run_dir}: no stage has training rows yet")
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, layout="constrained")
    off, labels, last_threshold, first_gate = 0.0, [], None, True
    for k, (d, stage, cfg) in enumerate(stages):
        train, evals, finished = _stage_data(d)
        sh = cfg["shared"]
        dt = sh["physics_dt"] * sh["control_k"]  # s per control step
        limit = sh["max_episode_steps"] * dt
        x = off + _nan_col(train, "env_steps") / 1e3
        end = _stage_span(off, x, stage, finished)
        first = k == 0
        for ax in axes:
            if k % 2 == 0:
                ax.axvspan(off, end, color=STAGE_BAND, zorder=0, linewidth=0)
            if not finished:
                ax.axvline(x[-1], color=MUTED, linewidth=0.8, linestyle=":")
        team = f"{sh['n_blue']}v{sh['n_red']}" + (
            f", red {sh['red_max_speed']:g} m/s" if sh["n_red"] else "")
        done = (f"{x[-1] - off:.0f}k steps" if finished
                else f"unfinished: {x[-1] - off:.0f}k / {stage['total_steps'] / 1e3:.0f}k")
        labels.append(((off + end) / 2, end - off, limit,
                       f"{stage['name']}\n{sh['scenario']}, {team}\n{done}",
                       stage["name"]))

        ax = axes[0]
        ax.plot(x, _trailing_mean(_nan_col(train, "ep_len_mean"), 10) * dt, color=ACCENT,
                label="training, 10-iteration mean" if first else None)
        if evals:
            ax.plot(off + _nan_col(evals, "env_steps") / 1e3, _nan_col(evals, "len_mean") * dt,
                    color=SERIES_2, linewidth=1.5, marker="o", markersize=3,
                    label="eval, the stage's real task" if first else None)
        ax.hlines(limit, off, end, color=INK_2, linestyle="--", linewidth=1)

        ax = axes[1]
        if "threshold" in stage:
            ax.plot(x, _nan_col(train, "gate_mean"), color=ACCENT, linewidth=1.5,
                    label="gate mean" if first_gate else None)
            ax.plot(x, _nan_col(train, "gate_lower"), color=CONTEXT, linewidth=1.5,
                    label="gate lower bound (must reach the threshold)" if first_gate else None)
            ax.hlines(stage["threshold"], off, end, color=INK_2, linestyle="--", linewidth=1)
            if stage["threshold"] != last_threshold:  # label each new threshold once
                ax.text(off, stage["threshold"] + 0.03, f"{stage['threshold']:g}", fontsize=8,
                        color=INK_2)
            last_threshold, first_gate = stage["threshold"], False
            if "levels" in stage:
                level = _nan_col(train, "cur_level")
                ax.text(x[0], 0.02, f" {stage['option']} = {stage['levels'][0]:g}", fontsize=8,
                        color=INK_2)
                for i in np.flatnonzero(np.diff(level) > 0):
                    ax.axvline(x[i + 1], color=MUTED, linewidth=0.8, linestyle=":")
                    ax.text(x[i + 1], 0.02, f" → {stage['levels'][int(level[i + 1])]:g}",
                            fontsize=8, color=INK_2)
        else:
            ax.text((off + end) / 2, 0.5, "no gate", ha="center", fontsize=8, color=INK_2)

        axes[2].plot(x, _trailing_mean(_nan_col(train, "reward_mean_unscaled"), 10), color=ACCENT)
        off = end

    narrow = 0
    # narrow stages get only their name, staggered, with a leader line
    for mid, width, top, full, short in labels:
        if width / off > 0.15:
            axes[0].text(mid, top * 1.08, full, ha="center", va="bottom", fontsize=8, color=INK_2)
        else:
            axes[0].annotate(short, (mid, top),
                             (mid + 0.01 * off * (narrow % 3 - 1),
                              top * (1.1 + 0.3 * (narrow % 3))),
                             ha="center", va="bottom", fontsize=7.5, color=INK_2,
                             arrowprops={"arrowstyle": "-", "color": AXIS, "linewidth": 0.6})
            narrow += 1
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.6)
    axes[0].set_ylabel("episode length (s)\n(dashed: time limit)")
    axes[0].legend(loc="best", fontsize=8)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("gate score\n(dashed: threshold)")
    if not first_gate:
        axes[1].legend(loc="upper left", fontsize=8)
    axes[2].set_ylabel("reward per step, unscaled\n(10-iteration mean)")
    axes[2].set_xlabel("env steps across the run (thousands)")
    fig.suptitle(run_dir.name, fontsize=11)
    return _save(fig, out_dir, f"{run_dir.name}_progress")


def fig_catch_stages(run_dir: str | Path, out_dir: Path) -> Path | None:
    """The run's pass_practice_moving stages up close: passes per episode, the share of kicks caught
    (what their gate measures), and the shaping reward and kicks per step. None if it has none."""
    run_dir = Path(run_dir)
    stages = [s for s in curriculum_stages(run_dir)
              if s[2]["shared"]["scenario"] == "pass_practice_moving"]
    if not stages:
        return None
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    off = 0.0
    for k, (d, stage, _) in enumerate(stages):
        train, evals, finished = _stage_data(d)
        x = off + _nan_col(train, "env_steps") / 1e3
        ex = off + _nan_col(evals, "env_steps") / 1e3
        first = k == 0
        eval_style = {"color": SERIES_2, "linewidth": 1.5, "marker": "o", "markersize": 4}
        axes[0].plot(x, _trailing_mean(_nan_col(train, "ep_passes_mean"), 5), color=ACCENT,
                     label="training, 5-iteration mean" if first else None)
        axes[0].plot(ex, _nan_col(evals, "passes_mean"), **eval_style,
                     label="eval" if first else None)
        axes[1].plot(x, _nan_col(train, "gate_mean"), color=ACCENT,
                     label="gate mean (passes / kicks over the gate window)" if first else None)
        axes[1].plot(x, _nan_col(train, "gate_lower"), color=CONTEXT,
                     label="gate lower bound" if first else None)
        axes[1].plot(ex, _nan_col(evals, "pass_rate"), **eval_style,
                     label="eval: share of kicks caught" if first else None)
        end = _stage_span(off, x, stage, finished)
        if "threshold" in stage:
            axes[1].hlines(stage["threshold"], off, end, color=INK_2, linestyle="--", linewidth=1)
            axes[1].text(off, stage["threshold"] + 0.02, f" threshold {stage['threshold']:g}",
                         fontsize=8, color=INK_2)
        axes[2].plot(x, _nan_col(train, "reward_shaping_mean_unscaled"), color=ACCENT,
                     label="shaping reward (all terms)" if first else None)
        axes[2].plot(x, _nan_col(train, "kicks_per_step"), color=SERIES_2,
                     label="kicks per step (all blues)" if first else None)
        for ax in axes:
            ax.axvline(off, color=MUTED, linewidth=0.8, linestyle=":")
        # alternate heights so short stages' names don't collide
        axes[0].text(off, 0.98 - 0.1 * (k % 2), f" {stage['name']}",
                     transform=axes[0].get_xaxis_transform(),
                     fontsize=9, va="top", color=INK_2)
        off = end
    axes[0].set_ylabel("passes per episode")
    axes[0].legend(loc="best", fontsize=8)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("share of kicks caught")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[2].axhline(0, color=AXIS, linewidth=0.6)
    axes[2].set_ylabel("per step, unscaled")
    axes[2].set_xlabel("env steps in the pass practice stages (thousands)")
    axes[2].legend(loc="best", fontsize=8)
    fig.suptitle(f"{run_dir.name}: pass practice stages", fontsize=11)
    return _save(fig, out_dir, f"{run_dir.name}_catch")
### END AI GENERATED


### AI GENERATED (2026-11-23: soccer stages)
OUTCOMES = (("win", PALETTE[2]), ("loss", PALETTE[3]), ("draw", MUTED))  # blue's view
### AI GENERATED (2026-11-24: soccer kickoff layouts' start types)
START_SERIES = (("normal", MUTED), ("kickoff_blue", PALETTE[0]), ("kickoff_red", PALETTE[1]),
                ("kickoff_red_upfield", PALETTE[4]),
                # AI GENERATED (2026-12-08): the halfway-line formation
                ("formation_blue", PALETTE[5]), ("formation_red", PALETTE[6]))
START_LABELS = {"normal": "usual starts", "kickoff_blue": "kickoff, blue on the ball",
                "kickoff_red": "kickoff, red on the ball",
                "kickoff_red_upfield": "kickoff, red on the ball, blues upfield",
                "formation_blue": "halfway line, ball toward blue",  # AI GENERATED (2026-12-08)
                "formation_red": "halfway line, ball toward red"}  # AI GENERATED (2026-12-08)
### END AI GENERATED


def _episode_weighted_mean(rate: np.ndarray, episodes: np.ndarray, n: int) -> np.ndarray:
    """The trailing mean of a per-iteration rate over the last n iterations, weighted by how many
    episodes ended in each (an iteration with no ended episode, rate NaN, counts for nothing)."""
    out = np.full(len(rate), np.nan)
    for i in range(len(rate)):
        r, w = rate[max(0, i - n + 1):i + 1], episodes[max(0, i - n + 1):i + 1]
        ok = np.isfinite(r) & np.isfinite(w) & (w > 0)
        if ok.any():
            out[i] = float(np.sum(r[ok] * w[ok]) / np.sum(w[ok]))
    return out


def fig_soccer_stages(run_dir: str | Path, out_dir: Path) -> Path | None:
    """The run's soccer stages: blue's win / loss / draw rates in training and in eval, episode
    length, and the reward per step (total and shaping). None if it has no soccer stage."""
    run_dir = Path(run_dir)
    stages = [s for s in curriculum_stages(run_dir) if s[2]["shared"]["scenario"] == "soccer"]
    if not stages:
        return None
    # AI GENERATED (2026-11-24): a fifth panel, win rate by start type, once a stage logs it
    ### AI GENERATED (2026-11-28): only the start types that occurred, and only if a kickoff did
    starts = [(st, color) for st, color in START_SERIES
              if any(np.nansum(_nan_col(_stage_data(d)[0], f"ep_n_{st}")) > 0 for d, _, _ in stages)]
    by_start, labelled = any(st != "normal" for st, _ in starts), set()
    ### END AI GENERATED
    ### AI GENERATED (2026-12-05: a self-play panel, once a stage plays head to head)
    self_play = any("win_rate_vs_start" in (_stage_data(d)[1] or [{}])[0] for d, _, _ in stages)
    fouls = any("ep_contact_share" in (_stage_data(d)[0] or [{}])[0] for d, _, _ in stages)
    n_panels = 4 + by_start + fouls + self_play
    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 11 + 2.5 * (n_panels - 4)),
                             sharex=True, layout="constrained")
    sp_ax = axes[-1] if self_play else None
    foul_ax = axes[4 + by_start] if fouls else None  # fouls: before the self-play panel
    contact_ax = foul_ax.twinx() if fouls else None
    ### END AI GENERATED
    off, smooth_n = 0.0, 10
    for k, (d, stage, cfg) in enumerate(stages):
        train, evals, finished = _stage_data(d)
        sh = cfg["shared"]
        dt = sh["physics_dt"] * sh["control_k"]
        x = off + _nan_col(train, "env_steps") / 1e3
        ex = off + _nan_col(evals, "env_steps") / 1e3
        end = _stage_span(off, x, stage, finished)
        first = k == 0
        episodes = _nan_col(train, "ep_episodes")
        for outcome, color in OUTCOMES:
            axes[0].plot(x, _episode_weighted_mean(_nan_col(train, f"ep_{outcome}_rate"), episodes,
                                                   smooth_n),
                         color=color, label=outcome if first else None)
            axes[1].plot(ex, _nan_col(evals, f"{outcome}_rate"), color=color, linewidth=1.5,
                         marker="o", markersize=3, label=outcome if first else None)
        axes[2].plot(x, _trailing_mean(_nan_col(train, "ep_len_mean"), smooth_n) * dt,
                     color=ACCENT, label=f"training, {smooth_n}-iteration mean" if first else None)
        axes[2].plot(ex, _nan_col(evals, "len_mean") * dt, color=SERIES_2, linewidth=1.5,
                     marker="o", markersize=3, label="eval" if first else None)
        axes[2].hlines(sh["max_episode_steps"] * dt, off, end, color=INK_2, linestyle="--",
                       linewidth=1)
        axes[3].plot(x, _trailing_mean(_nan_col(train, "reward_mean_unscaled"), smooth_n),
                     color=ACCENT, label="total" if first else None)
        axes[3].plot(x, _trailing_mean(_nan_col(train, "reward_shaping_mean_unscaled"), smooth_n),
                     color=SERIES_2, label="shaping" if first else None)
        ### AI GENERATED (2026-11-24): win rate per start type (fewer episodes each: 20 iterations)
        if by_start:
            for st, color in starts:  # AI GENERATED (2026-11-28: was every START_SERIES)
                axes[4].plot(x, _episode_weighted_mean(_nan_col(train, f"ep_win_rate_{st}"),
                                                       _nan_col(train, f"ep_n_{st}"), 2 * smooth_n),
                             color=color,
                             # AI GENERATED (2026-11-28): label each type once, in its first stage
                             label=None if st in labelled else START_LABELS[st])
                labelled.add(st)  # AI GENERATED
        ### END AI GENERATED
        ### AI GENERATED (2026-12-05: self-play: head to head in eval, pool games in training)
        if sp_ax is not None and evals and "win_rate_vs_start" in evals[0]:
            stochastic = [r for r in evals if r["mode"] == "stochastic"]
            sx = off + _nan_col(stochastic, "env_steps") / 1e3
            for key, color, label in (("win_rate_vs_start", PALETTE[2], "eval: vs the stage's start"),
                                      ("win_rate_vs_lag", PALETTE[0], "eval: vs 50 iterations back")):
                sp_ax.plot(sx, _nan_col(stochastic, key), color=color, linewidth=1.5, marker="o",
                           markersize=3, label=label if key not in labelled else None)
                labelled.add(key)
            sp_ax.plot(x, _episode_weighted_mean(_nan_col(train, "ep_win_rate_vs_pool"),
                                                 _nan_col(train, "ep_n_vs_pool"), 2 * smooth_n),
                       color=MUTED, label=None if "pool" in labelled else
                       f"training: vs pool snapshots ({2 * smooth_n}-iteration mean)")
            labelled.add("pool")
        ### END AI GENERATED
        ### AI GENERATED (2026-12-05: fouls per game, both teams, and the contact share)
        if foul_ax is not None and train and "ep_contact_share" in train[0]:
            for label, keys, color in (
                    ("fouls between opponents", ("ep_fouls_blue", "ep_fouls_red"), PALETTE[3]),
                    ("fouls between teammates", ("ep_teammate_fouls_blue", "ep_teammate_fouls_red"),
                     PALETTE[1]),
                    ("offsetting fouls", ("ep_offsetting_fouls",), PALETTE[4])):
                per_game = sum(_nan_col(train, key) for key in keys)
                foul_ax.plot(x, _episode_weighted_mean(per_game, episodes, smooth_n), color=color,
                             label=None if label in labelled else label)
                labelled.add(label)
            contact_ax.plot(x, _episode_weighted_mean(_nan_col(train, "ep_contact_share"), episodes,
                                                      smooth_n),
                            color=MUTED, linestyle="--",
                            label=None if "contact" in labelled else "share of steps with a blue-red "
                                                                       "contact (right axis)")
            labelled.add("contact")
        ### END AI GENERATED
        team =f"{sh['n_blue']}v{sh['n_red']}"
        red = (sh.get("soccer") or {}).get("red_policy", "chase") if sh["n_red"] else ""
        red = "itself" if red == "learned" else red  # AI GENERATED (2026-12-05: self-play)
        done = (f"{x[-1] - off:.0f}k steps" if finished
                else f"{x[-1] - off:.0f}k / {stage['total_steps'] / 1e3:.0f}k steps")
        for ax in axes:
            ax.axvline(off, color=MUTED, linewidth=0.8, linestyle=":")
            if not finished:
                ax.axvline(x[-1], color=MUTED, linewidth=0.8, linestyle=":")
        axes[0].text(off, 0.98 - 0.1 * (k % 2),
                     f" {stage['name']} ({team}{', red ' + red if red else ''}): {done}",
                     transform=axes[0].get_xaxis_transform(), fontsize=9, va="top", color=INK_2)
        off = end
    axes[0].set_xlim(0, off)
    for ax, what in ((axes[0], f"training\n(episode-weighted {smooth_n}-iteration mean)"),
                     (axes[1], "eval (stochastic policy)")):
        ax.set_ylim(0, 1.15)  # headroom for the stage names
        ax.set_ylabel(f"share of episodes\n{what}")
        ax.legend(loc="center left", fontsize=8)
    axes[2].set_ylim(0, None)
    axes[2].set_ylabel("episode length (s)\n(dashed: time limit)")
    axes[2].legend(loc="best", fontsize=8)
    axes[3].axhline(0, color=AXIS, linewidth=0.6)
    axes[3].set_ylabel(f"reward per step, unscaled\n({smooth_n}-iteration mean)")
    axes[3].legend(loc="best", fontsize=8)
    ### AI GENERATED (2026-11-24)
    if by_start:
        axes[4].set_ylim(0, 1.05)
        axes[4].set_ylabel(f"training win rate by start\n(episode-weighted {2 * smooth_n}-iteration "
                           "mean)")
        axes[4].legend(loc="lower left", fontsize=8, ncol=2)
    ### AI GENERATED (2026-12-05)
    if foul_ax is not None:
        foul_ax.set_ylim(0, None)
        foul_ax.set_ylabel(f"fouls per game, both teams\n({smooth_n}-iteration mean, self-play games)")
        contact_ax.set_ylim(0, 1.0)
        contact_ax.set_ylabel("contact share")
        handles = foul_ax.get_legend_handles_labels()
        twin = contact_ax.get_legend_handles_labels()
        foul_ax.legend(handles[0] + twin[0], handles[1] + twin[1], loc="upper right", fontsize=8)
    ### END AI GENERATED
    if sp_ax is not None:  # AI GENERATED (2026-12-05)
        sp_ax.axhline(0.5, color=INK_2, linestyle="--", linewidth=1)
        sp_ax.set_ylim(0, 1.05)
        sp_ax.set_ylabel("self-play win rate\n(dashed: an even match)")
        sp_ax.legend(loc="lower left", fontsize=8)
    axes[-1].set_xlabel("env steps in the soccer stages (thousands)")
    ### END AI GENERATED
    fig.suptitle(f"{run_dir.name}: soccer (blue's wins, losses and draws)", fontsize=11)
    return _save(fig, out_dir, f"{run_dir.name}_soccer")
### END AI GENERATED


# --- Command line ---------------------------------------------------------------------
RESULTS = Path("results")
GOLDEN = "golden*/manifest.toml"  # under RESULTS: a plain plot.py renders every golden record
PLOTS = Path("runs/plots")
CURRICULUM_OUT = Path("runs/figures")  # AI GENERATED (2026-11-23): --curriculum's default output folder
RENDER_MARKER = ".rendered_from"  # in a record's render folder: the manifest it was rendered from
DEFAULT_KINDS = {"goto_target": ("goto", "diagnostics")}  # any other scenario: keep-away's kinds
KEEPAWAY_KINDS = ("curves", "final", "diagnostics")


def _arm_arg(text: str) -> tuple[str, str]:
    label, sep, pattern = text.partition("=")
    if not sep or not label or not pattern:
        raise argparse.ArgumentTypeError(f"expected LABEL=GLOB, got {text!r}")
    return label, pattern


def _default_kinds(pattern: str) -> tuple[str, ...]:
    """By the scenario in the first matching run's config.json (keep-away if unknown)."""
    first = Arm("", pattern).dirs()[0]
    scenario = ((run_config(first) or {}).get("shared") or {}).get("scenario")
    return DEFAULT_KINDS.get(scenario, KEEPAWAY_KINDS)


def clear_outputs(out: Path) -> None:
    """Remove what a render writes (PNGs + the table view), so dropped figures don't linger."""
    for path in [*out.glob("*.png"), out / "results_tables.md"]:
        path.unlink(missing_ok=True)


def golden_manifests(results: Path = RESULTS) -> list[Path]:
    """Every golden record's manifest (``results/golden*/``, sorted); ``results/archive/`` is left out."""
    return sorted(results.glob(GOLDEN))


def _render(manifest: Manifest, args: argparse.Namespace) -> int:
    """Render one manifest (a record, or the ad-hoc one) to its folder, behind the --overwrite guard."""
    out = args.out or PLOTS / manifest.name
    marker = out / RENDER_MARKER
    # Exempt from the guard: a record re-rendering its own default folder (pure re-derivation
    # from its data). The marker proves the folder holds only that record's render; ad-hoc
    # output under the same name is guarded (found in the task 2 demo).
    exempt = (not args.arm and args.out is None and marker.is_file()
              and marker.read_text(encoding="utf-8") == str(manifest.path))

    if out.exists() and any(out.iterdir()) and not (exempt or args.overwrite):
        print(f"[plot] {out} already holds files; pass --overwrite to replace them", file=sys.stderr)
        return 1
    if out.exists():
        clear_outputs(out)
    made, notes = render_manifest(manifest, out)
    if args.arm:
        marker.unlink(missing_ok=True)  # the folder no longer holds (only) a record's render
    else:
        marker.write_text(str(manifest.path), encoding="utf-8")
    if not args.arm and (unfrozen := manifest.unfrozen()):
        n = len(unfrozen)
        notes.append(f"warning: {n} input{'s' if n != 1 else ''} not frozen yet; "
                     f"run `python scripts/freeze.py {manifest.root.name}` to copy them into the record")
    for path in made:
        print(f"[plot] {path}")
    for note in notes:
        print(f"[plot] {note}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Render results records (default: every golden record) or ad-hoc plots of any runs.",
        epilog='ad hoc: plot.py --arm "new reward=runs/new_reward_pybullet_seed*" [--arm ...] [--kind curves ...]',
    )
    ap.add_argument("--manifest", type=Path,
                    help=f"record manifest to render (default: every {RESULTS / GOLDEN}, each to its own folder)")
    ap.add_argument("--arm", action="append", type=_arm_arg, metavar="LABEL=GLOB",
                    help="an ad-hoc arm: a label and a glob of its run directories (repeatable, up to 9)")
    ap.add_argument("--kind", nargs="+", choices=ARM_KINDS,
                    help="ad-hoc figure kinds (default: curves final diagnostics; goto diagnostics for goto_target)")
    ap.add_argument("--baselines", metavar="LABEL", help="ad hoc: the arm whose table supplies the gray scripted lines")
    ap.add_argument("--name", default="adhoc", help="ad hoc: output folder and figure-name prefix (default: adhoc)")
    ap.add_argument("--title", help="ad hoc: figure title")
    ap.add_argument("--out", type=Path, help="output folder (default: runs/plots/<name>/)")
    ap.add_argument("--overwrite", action="store_true", help="replace the figures in a non-empty output folder")
    ### AI GENERATED (2026-11-13)
    ap.add_argument("--curriculum", type=Path, nargs="+", metavar="RUN_DIR",
                    help="curriculum run folder(s), e.g. "
                         "runs/curriculum_passing_3v1_pybullet_seed0: plot their "
                         "progress (<run>_progress, plus <run>_catch if they have pass practice "
                         "stages and <run>_soccer if they have soccer stages) into --out "
                         f"(default: {CURRICULUM_OUT}/) instead of a record. A plain train.py "  # AI GENERATED
                         "run folder counts as one stage (its <run>_soccer or <run>_catch only)")  # AI GENERATED
    ### END AI GENERATED
    args = ap.parse_args(argv)
    ### AI GENERATED (2026-11-23): --curriculum moved here from a stray main() a merge left behind
    if args.curriculum:
        if args.arm or args.manifest:
            ap.error("--curriculum doesn't go with --manifest or --arm")
        apply_style()
        out = args.out or CURRICULUM_OUT
        out.mkdir(parents=True, exist_ok=True)
        for run in args.curriculum:
            ### AI GENERATED (2026-11-28): a plain train.py run gets the scenario figures only
            plain = is_plain_run(run)
            if not plain and not (run / "curriculum.toml").exists():
                ap.error(f"{run}: neither a curriculum run (curriculum.toml) nor a train.py run (train.csv)")
            made = [path for path in ([] if plain else [fig_curriculum(run, out)])
                    + [fig_catch_stages(run, out), fig_soccer_stages(run, out)]  # AI GENERATED (2026-11-23: soccer)
                    if path is not None]
            for path in made:
                print(f"[plot] {path}")
            if plain and not made:
                print(f"[plot] {run}: no soccer or pass practice rows to plot "
                      "(keep-away runs: --arm)", file=sys.stderr)
            ### END AI GENERATED
        return 0
    ### END AI GENERATED
    if args.arm and args.manifest:
        ap.error("give either --manifest or --arm, not both")
    if not args.arm and (args.kind or args.baselines or args.title):
        ap.error("--kind, --baselines and --title go with --arm (a manifest sets them per figure)")

    if args.arm:
        kinds = args.kind or _default_kinds(args.arm[0][1])
        manifests = [ad_hoc_manifest(args.name, args.arm, list(kinds), args.baselines, args.title)]
    else:
        paths = [args.manifest] if args.manifest else golden_manifests()
        if not paths or not paths[0].is_file():
            where = args.manifest or RESULTS / GOLDEN
            print(f"[plot] no manifest at {where}; pass --manifest PATH, or --arm for ad-hoc plots", file=sys.stderr)
            return 1
        if len(paths) > 1 and args.out is not None:
            ap.error(f"--out takes one record, and {len(paths)} match {RESULTS / GOLDEN}: add --manifest PATH")
        manifests = [load_manifest(path) for path in paths]

    # Each record renders on its own, so one guarded folder doesn't stop the others.
    return max(_render(manifest, args) for manifest in manifests)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
