"""Generate X/Twitter-ready charts and animations from benchmark results."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "results.json"
OUT = ROOT / "benchmarks" / "visuals"
OUT.mkdir(parents=True, exist_ok=True)

BG = "#080b16"
PANEL = "#111a2e"
WHITE = "#f8fafc"
MUTED = "#94a3b8"
CYAN = "#22d3ee"
PINK = "#f472b6"
AMBER = "#fbbf24"
GREEN = "#34d399"
RED = "#fb7185"

plt.rcParams.update(
    {
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "text.color": WHITE,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#243049",
    }
)

KV_KIB_PER_TOKEN = 33.0
SGF_KV_GIB = 264 / 1024  # 8K window, q5_1
SGF_KV_GIB_4K = 132 / 1024


def _fmt_tokens(value: float) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.0f}M"
    if value >= 1024:
        return f"{value / 1024:.0f}K"
    return f"{value:.0f}"


def _save(fig: plt.Figure, name: str, anim: animation.FuncAnimation | None = None, fps: int = 15) -> None:
    if anim is not None:
        gif = OUT / f"{name}.gif"
        mp4 = OUT / f"{name}.mp4"
        anim.save(gif, writer=animation.PillowWriter(fps=fps), dpi=100)
        try:
            anim.save(
                mp4,
                writer=animation.FFMpegWriter(
                    fps=fps, codec="libx264", bitrate=2400, extra_args=["-pix_fmt", "yuv420p"]
                ),
                dpi=100,
            )
        except Exception as exc:  # pragma: no cover - ffmpeg optional
            print(f"mp4 export failed for {name}: {exc}")
        print(f"wrote {gif.name} and {mp4.name}")
    else:
        png = OUT / f"{name}.png"
        fig.savefig(png, dpi=160, bbox_inches="tight")
        print(f"wrote {png.name}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. KV growth: full context vs SGF fixed window
# ---------------------------------------------------------------------------
def kv_animation() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.subplots_adjust(left=0.10, right=0.95, top=0.84, bottom=0.14)
    tokens = np.logspace(np.log10(4096), np.log10(4_194_304), 240)
    tokens[-1] = 4_194_304.0  # guard against logspace floating-point overshoot
    full = tokens * KV_KIB_PER_TOKEN / 1024 / 1024  # GiB
    fixed = np.full_like(tokens, SGF_KV_GIB)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(4096, 4_194_304)
    ax.set_ylim(0.08, 300)
    ax.set_xticks([4096, 16384, 65536, 262144, 1_048_576, 4_194_304])
    ax.set_xticklabels(["4K", "16K", "64K", "256K", "1M", "4M"])
    ax.set_yticks([0.1, 1, 10, 100])
    ax.set_yticklabels(["0.1", "1", "10", "100"])
    ax.set_xlabel("conversation length (tokens)", fontsize=13, labelpad=10)
    ax.set_ylabel("KV cache (GiB, log scale)", fontsize=13, labelpad=10)
    ax.grid(True, which="major", color="#1e293b", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.text(0.10, 0.93, "SGF keeps KV memory flat as history grows", fontsize=26, weight="bold")
    fig.text(
        0.10,
        0.885,
        "Nanbeige4.3-3B · 22 layers · 8 KV heads · q5_1 KV · 33 KiB/token",
        fontsize=12,
        color=MUTED,
    )

    (full_line,) = ax.plot([], [], color=PINK, linewidth=3.4, zorder=4, label="Full KV (grows)")
    (fixed_line,) = ax.plot([], [], color=CYAN, linewidth=3.4, zorder=4, label="SGF (fixed 264 MiB)")
    fill = ax.fill_between([], [], [], color=PINK, alpha=0.08, zorder=1)
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor=BG,
        edgecolor="#243049",
        labelcolor=WHITE,
        fontsize=11,
    )
    step_text = fig.text(0.10, 0.80, "", fontsize=13, color=AMBER)

    total_frames = 110

    def update(frame: int):
        frac = frame / (total_frames - 1)
        cutoff = (
            4_194_304
            if frame >= total_frames - 3
            else 4096 * (4_194_304 / 4096) ** frac
        )
        mask = tokens <= cutoff
        x = tokens[mask]
        y_full = full[mask]
        full_line.set_data(x, y_full)
        fixed_line.set_data(x, np.full_like(x, SGF_KV_GIB))
        nonlocal fill
        fill.remove()
        fill = ax.fill_between(x, y_full, np.full_like(x, SGF_KV_GIB), color=PINK, alpha=0.09, zorder=1)

        last_x = float(x[-1]) if len(x) else 4096.0
        last_full = float(y_full[-1]) if len(y_full) else 0.126
        step_text.set_text(
            f"history {_fmt_tokens(last_x)} · full KV {last_full:.1f} GiB · "
            f"SGF {SGF_KV_GIB:.2f} GiB · {last_full / SGF_KV_GIB:,.0f}× less"
        )
        return full_line, fixed_line, step_text, fill

    anim = animation.FuncAnimation(fig, update, frames=total_frames, interval=55, blit=False)
    _save(fig, "sgf_kv_growth", anim, fps=15)


# ---------------------------------------------------------------------------
# 2. retention + latency dashboard
# ---------------------------------------------------------------------------
def _scale_label(tokens: float) -> str:
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.0f}M"
    if tokens >= 1024:
        return f"{tokens / 1024:.0f}K"
    return f"{tokens:.0f}"


def retention_animation(results: dict) -> None:
    scales = results["retrieval"]
    if not scales:
        return
    labels = [_scale_label(row["target_tokens"]) for row in scales]
    recall = np.array([row["recall_at_4"] for row in scales]) * 100
    latency = np.array([row["latency_p50_ms"] for row in scales])

    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.subplots_adjust(left=0.09, right=0.90, top=0.82, bottom=0.16)
    x = np.arange(len(scales))
    ax.set_ylim(0, 112)
    ax.set_xlim(-0.6, len(scales) - 0.4)
    ax.set_ylabel("needle recall@4 (%)", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_xlabel("conversation length", fontsize=13, labelpad=10)
    ax.grid(axis="y", color="#1e293b", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax2 = ax.twinx()
    ax2.set_ylim(0, max(latency) * 1.35 + 0.1)
    ax2.set_ylabel("p50 recall latency (ms)", fontsize=13, color=AMBER)
    ax2.tick_params(axis="y", colors=AMBER)
    for spine in ax2.spines.values():
        spine.set_visible(False)

    fig.text(0.09, 0.93, "Exact facts survive 4M tokens of history", fontsize=26, weight="bold")
    fig.text(
        0.09,
        0.885,
        "24 unique needles buried in synthetic conversation · BAAI/bge-small-en-v1.5 · top-4 cosine recall",
        fontsize=11.5,
        color=MUTED,
    )

    bars = ax.bar(x, np.zeros_like(recall), color=CYAN, width=0.58, alpha=0.9, zorder=3)
    value_labels = [
        ax.text(i, 0, "", ha="center", va="bottom", color=WHITE, fontsize=12, weight="bold")
        for i in range(len(scales))
    ]
    (lat_line,) = ax2.plot([], [], color=AMBER, linewidth=2.6, marker="o", markersize=7, zorder=5)
    lat_labels: list[plt.Text] = []

    total_frames = 90

    def update(frame: int):
        progress = min(
            float(len(scales)),
            frame / (total_frames - 1) * len(scales),
        )
        for index, bar in enumerate(bars):
            grow = max(0.0, min(1.0, progress - index))
            bar.set_height(recall[index] * grow)
            value_labels[index].set_position((index, recall[index] * grow + 2))
            value_labels[index].set_text(f"{recall[index] * grow:.1f}%")
        shown = min(len(scales), int(progress) + 1)
        lat_line.set_data(x[:shown], latency[:shown])
        while len(lat_labels) < shown:
            i = len(lat_labels)
            lat_labels.append(
                ax2.text(
                    i,
                    latency[i],
                    f"{latency[i]:.1f} ms",
                    color=AMBER,
                    fontsize=10,
                    ha="center",
                    va="bottom",
                    bbox=dict(facecolor=BG, edgecolor="none", alpha=0.7, pad=1),
                )
            )
        return (*bars, *value_labels, lat_line, *lat_labels)

    anim = animation.FuncAnimation(fig, update, frames=total_frames, interval=55, blit=False)
    _save(fig, "sgf_recall_latency", anim, fps=15)


# ---------------------------------------------------------------------------
# 3. architecture flow
# ---------------------------------------------------------------------------
def _box(
    ax,
    x,
    y,
    w,
    h,
    color,
    title,
    subtitle,
    alpha=1.0,
    edge=None,
    title_frac=0.62,
    subtitle_frac=0.30,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.4,
        edgecolor=edge or color,
        facecolor=color,
        alpha=alpha,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h * title_frac,
        title,
        ha="center",
        va="center",
        fontsize=12.5,
        weight="bold",
        zorder=3,
    )
    ax.text(
        x + w / 2,
        y + h * subtitle_frac,
        subtitle,
        ha="center",
        va="center",
        fontsize=9.5,
        color=MUTED,
        zorder=3,
    )


def architecture_animation() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.text(0.04, 0.92, "How SGF gives a 4K model a million-token memory", fontsize=24, weight="bold")
    fig.text(
        0.04,
        0.875,
        "Four zones, ordered most-static to most-dynamic, rebuilt every turn",
        fontsize=12,
        color=MUTED,
    )

    static = dict(alpha=0.16)
    _box(ax, 0.03, 0.44, 0.16, 0.22, "#1d4ed8", "New turn", "user message", **static)
    _box(ax, 0.245, 0.64, 0.30, 0.19, "#0e7490", "Recent window", "last 4 exchanges · verbatim", **static)
    _box(ax, 0.245, 0.38, 0.30, 0.19, "#7c3aed", "Gravity field", "≤24 wells · mass-weighted merge", **static)
    _box(ax, 0.245, 0.12, 0.30, 0.19, "#be185d", "Orbital archive", "SQLite · float32[384] embeddings", **static)
    _box(ax, 0.62, 0.30, 0.20, 0.40, "#0f766e", "Prompt", "≤ 4K tokens", alpha=0.22, title_frac=0.90, subtitle_frac=0.80)
    _box(ax, 0.86, 0.42, 0.11, 0.16, "#b45309", "LLM", "llama.cpp", alpha=0.22)

    zone_labels = ["anchor", "field", "recent", "recall + query"]
    zone_colors = [MUTED, PINK, CYAN, AMBER]
    for index, (label, color) in enumerate(zip(zone_labels, zone_colors)):
        y = 0.545 - index * 0.068
        ax.add_patch(FancyBboxPatch((0.635, y), 0.17, 0.055, boxstyle="round,pad=0.004", facecolor=color, alpha=0.18, edgecolor=color, linewidth=1))
        ax.text(0.645, y + 0.0275, label, fontsize=9.5, color=color, va="center", weight="bold")

    ax.add_patch(FancyArrowPatch((0.59, 0.73), (0.615, 0.582), arrowstyle="-|>", mutation_scale=16, color=CYAN, linewidth=1.4, alpha=0.3))
    ax.add_patch(FancyArrowPatch((0.59, 0.47), (0.615, 0.514), arrowstyle="-|>", mutation_scale=16, color=PINK, linewidth=1.4, alpha=0.3))
    ax.add_patch(FancyArrowPatch((0.59, 0.21), (0.615, 0.378), arrowstyle="-|>", mutation_scale=16, color=AMBER, linewidth=1.4, alpha=0.3))
    ax.add_patch(FancyArrowPatch((0.83, 0.50), (0.855, 0.50), arrowstyle="-|>", mutation_scale=18, color=GREEN, linewidth=1.6, alpha=0.4))

    dot1 = Circle((0.11, 0.55), 0.011, color=CYAN, zorder=5)
    dot2 = Circle((0.11, 0.55), 0.008, color=PINK, zorder=5)
    dot3 = Circle((0.11, 0.55), 0.008, color=AMBER, zorder=5)
    for dot in (dot1, dot2, dot3):
        ax.add_patch(dot)
        dot.set_alpha(0)

    status = fig.text(0.04, 0.035, "", fontsize=12, color=GREEN)
    footer = fig.text(0.96, 0.035, "KV cache: flat 264 MiB  ·  history: unbounded", fontsize=11, color=MUTED, ha="right")

    total_frames = 110

    def update(frame: int):
        for artist in list(ax.patches) + list(ax.texts) + list(ax.lines):
            artist.remove()
        # Redraw boxes each frame with progressive highlighting.
        _box(ax, 0.03, 0.44, 0.16, 0.22, "#1d4ed8", "New turn", "user message", alpha=0.16 + 0.10 * min(frame / 20, 1))
        _box(ax, 0.245, 0.64, 0.30, 0.19, "#0e7490", "Recent window", "last 4 exchanges · verbatim", alpha=0.16 + 0.10 * min(frame / 35, 1))
        _box(ax, 0.245, 0.38, 0.30, 0.19, "#7c3aed", "Gravity field", "≤24 wells · mass-weighted merge", alpha=0.16 + 0.10 * min(max(frame - 25, 0) / 30, 1))
        _box(ax, 0.245, 0.12, 0.30, 0.19, "#be185d", "Orbital archive", "SQLite · float32[384] embeddings", alpha=0.16 + 0.10 * min(max(frame - 35, 0) / 30, 1))
        _box(ax, 0.62, 0.30, 0.20, 0.40, "#0f766e", "Prompt", "≤ 4K tokens", alpha=0.22 + 0.08 * min(max(frame - 55, 0) / 25, 1), title_frac=0.90, subtitle_frac=0.80)
        _box(ax, 0.86, 0.42, 0.11, 0.16, "#b45309", "LLM", "llama.cpp", alpha=0.22 + 0.12 * min(max(frame - 75, 0) / 20, 1))
        for index, (label, color) in enumerate(zip(zone_labels, zone_colors)):
            y = 0.545 - index * 0.068
            ax.add_patch(FancyBboxPatch((0.635, y), 0.17, 0.055, boxstyle="round,pad=0.004", facecolor=color, alpha=0.18 + 0.12 * min(max(frame - 55, 0) / 25, 1), edgecolor=color, linewidth=1))
            ax.text(0.645, y + 0.0275, label, fontsize=9.5, color=color, va="center", weight="bold")

        # Static connections (alpha grows in).
        ax.add_patch(FancyArrowPatch((0.59, 0.73), (0.615, 0.582), arrowstyle="-|>", mutation_scale=16, color=CYAN, linewidth=1.4, alpha=0.30))
        ax.add_patch(FancyArrowPatch((0.59, 0.47), (0.615, 0.514), arrowstyle="-|>", mutation_scale=16, color=PINK, linewidth=1.4, alpha=0.30))
        ax.add_patch(FancyArrowPatch((0.59, 0.21), (0.615, 0.378), arrowstyle="-|>", mutation_scale=16, color=AMBER, linewidth=1.4, alpha=0.30))
        ax.add_patch(FancyArrowPatch((0.83, 0.50), (0.855, 0.50), arrowstyle="-|>", mutation_scale=18, color=GREEN, linewidth=1.6, alpha=0.40))

        # Dots: turn -> recent, evict -> field/archive, query -> recall.
        for dot in (dot1, dot2, dot3):
            ax.add_patch(dot)
        new_turn_alpha = 1.0 if 5 <= frame <= 40 else 0.0
        dot1.set_alpha(new_turn_alpha)
        t = min(max((frame - 5) / 28, 0), 1)
        ax_x = 0.11 + (0.39 - 0.11) * t
        ax_y = 0.55 + (0.735 - 0.55) * t - 0.04 * math.sin(math.pi * t)
        dot1.center = (ax_x, ax_y)

        evict_alpha = 1.0 if 35 <= frame <= 85 else 0.0
        for dot, target, delay in ((dot2, (0.245, 0.475), 35), (dot3, (0.245, 0.215), 45)):
            dot.set_alpha(evict_alpha)
            t2 = min(max((frame - delay) / 35, 0), 1)
            sx, sy = 0.19, 0.55
            tx, ty = target
            dot.center = (sx + (tx - sx) * t2, sy + (ty - sy) * t2)

        if frame < 25:
            status.set_text("1 · new turn enters the verbatim recent window")
        elif frame < 55:
            status.set_text("2 · evicted turns merge into gist wells and exact orbital records")
        elif frame < 85:
            status.set_text("3 · query recalls the few exact snippets it needs")
        else:
            status.set_text("4 · a fixed prompt goes to the model; GPU memory never grows")

        return []

    anim = animation.FuncAnimation(fig, update, frames=total_frames, interval=50, blit=False)
    _save(fig, "sgf_architecture", anim, fps=16)


# ---------------------------------------------------------------------------
# 4. summary card
# ---------------------------------------------------------------------------
def summary_card(results: dict) -> None:
    rows = results["retrieval"]
    if not rows:
        return
    largest = rows[-1]
    e2e = results.get("e2e") or []
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ax.axis("off")
    fig.text(0.06, 0.90, "4M tokens of memory.", fontsize=38, weight="bold", color=WHITE)
    fig.text(0.06, 0.815, "A fixed 4K prompt. A 3B model. An RTX 3050.", fontsize=20, color=CYAN)

    cards = [
        (f"{largest['recall_at_4'] * 100:.0f}%", "needle recall@4", f"at {_scale_label(largest['target_tokens'])} tokens"),
        (f"{largest['latency_p50_ms']:.1f} ms", "median recall", f"{largest['orbital_records']:,} records searched"),
        (f"{SGF_KV_GIB * 1024:.0f} MiB", "KV cache", "flat, q5_1, 8K window"),
    ]
    if e2e:
        best = max(e2e, key=lambda row: row["target_tokens"])
        cards.append(
            (
                f"{best['sgf_accuracy'] * 100:.0f}%",
                "answers correct",
                f"vs {best['baseline_accuracy'] * 100:.0f}% without memory",
            )
        )
    n = len(cards)
    width = 0.88 / n
    for index, (value, label, sub) in enumerate(cards):
        x = 0.06 + index * width
        ax.add_patch(FancyBboxPatch((x, 0.38), width - 0.025, 0.29, boxstyle="round,pad=0.012", facecolor=PANEL, edgecolor="#243049"))
        ax.text(x + 0.02, 0.56, value, fontsize=30, weight="bold", color=[CYAN, PINK, AMBER, GREEN][index % 4])
        ax.text(x + 0.02, 0.475, label, fontsize=12, color=WHITE)
        ax.text(x + 0.02, 0.425, sub, fontsize=10, color=MUTED)

    ax.text(
        0.06,
        0.22,
        "SGF local memory proxy for llama.cpp  ·  arXiv:2612.17084",
        fontsize=12,
        color=MUTED,
    )
    ax.text(
        0.06,
        0.16,
        "Synthetic needle benchmark · BGE-small CPU embeddings · context-level approximation of the paper",
        fontsize=10.5,
        color="#64748b",
    )
    _save(fig, "sgf_summary_card")


def main() -> None:
    if not RESULTS.exists():
        raise SystemExit(f"missing {RESULTS}; run benchmark_sgf.py first")
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    kv_animation()
    retention_animation(results)
    architecture_animation()
    summary_card(results)


if __name__ == "__main__":
    main()
