"""Generate one compact diagnostic per research question using the offline tables."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics.common import ROOT, read, bucket_order

GREEN = "#007463"
BLUE = "#31598E"
GOLD = "#B35219"
INK = "#152E38"
LIGHT = "#D8E2E5"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": LIGHT,
                     "axes.titleweight": "bold", "font.size": 10, "axes.axisbelow": True})


def result(name):
    return read(ROOT / "results" / name)


def matched(rows, title, note, labels, fields, modes, limits):
    fig, ax = plt.subplots(figsize=(10.8, 4.45))
    fig.subplots_adjust(left=.22, bottom=.19, right=.88, top=.73)
    fig.text(.035, .9, title, fontsize=16, weight="bold")
    fig.text(.035, .82, note, fontsize=10.5)
    ax.set_xlim(*limits)
    ax.set_ylim(-.57, len(labels)-.38)
    ax.set_yticks(list(range(len(labels))), labels)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=12)
    ax.grid(axis="x", color="#E9EFF0")
    for i, r in enumerate(rows):
        a, b = [float(r[f]) for f in fields]
        ax.plot([a, b], [i, i], color="#ABC3CB", lw=3, zorder=1)
        for v, color, marker, sign in [(a, BLUE, "o", -1), (b, GREEN, "s", 1)]:
            ax.scatter(v, i, s=64, color=color, marker=marker, zorder=2)
            ax.annotate(f"{v:.2f}", (v, i), xytext=(sign*9, 0), textcoords="offset points",
                        ha="right" if sign < 0 else "left", va="center", color=color, weight="bold")
        ax.text(1.035, i, f"{b-a:+.2f}", transform=ax.get_yaxis_transform(),
                va="center", ha="left", weight="bold")
    ax.text(1.035, 1.06, "Change", transform=ax.transAxes, fontsize=9)
    handles = [Line2D([0], [0], linestyle="", marker=mk, color=col, label=name, markersize=7)
               for mk, col, name in zip(("o", "s"), (BLUE, GREEN), modes)]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.02, .005), ncol=2, frameon=False)
    return fig


def qa():
    rows = result("rq5/table13_question_types.csv")[:-1]
    labels = [f"{r['question_type']}   (n={r['n']})" for r in rows]
    return matched(rows, "Mercury 2 on repository questions",
                   "Mean score out of 50 across 259 matched questions. Change is Agent minus Direct.",
                   labels, ("direct", "agent"), ("Direct", "Agent"), (22, 46))


def family():
    rows = [r for r in result("rq1/family_means.csv") if r["language"] == "both"]
    values, labels = [], []
    for task in ("CS", "CMG"):
        for metric in ("bleu", "rouge_l"):
            labels.append(task + "   " + metric.upper().replace("_", "-"))
            values.append({r["family"]: r[metric] for r in rows if r["task"] == task})
    return matched(values, "Short-task scores by model family",
                   "Mean on a 0–100 scale. Java and Python have equal weight within each model.",
                   labels, ("AR", "dLLM"), ("AR (7 models)", "dLLM (9 models)"), (6, 29))


def remasking():
    rows = result("rq2/table06_remasking.csv")
    names = {r["model"]: r["display_name"] for r in read(ROOT / "datasets/models.csv")}
    models = sorted(set(r["model"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, constrained_layout=True)
    for ax, m in zip(axes, ["bleu", "rouge_l"]):
        for j, (task, lang) in enumerate([("CS", "java"), ("CS", "python"), ("CMG", "java"), ("CMG", "python")]):
            subset = [r for r in rows if (r["task"], r["language"]) == (task, lang)]
            x = [float(r["delta_"+m]) for r in subset]
            ax.scatter(x, [models.index(r["model"])+.16*(j-1.5) for r in subset],
                       color=[BLUE, GREEN, GOLD, "#8054A3"][j], label=task+" "+lang)
        ax.axvline(0, color=INK, lw=.8)
        ax.grid(axis="x", color=LIGHT)
        ax.set_yticks(range(len(models)), [names[v] for v in models])
        ax.set_xlabel(m.upper().replace("_", "-")+" points")
    axes[0].legend(fontsize=8, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.14))
    fig.suptitle("Change in scores from entropy to random remasking", weight="bold")
    return fig


def efficiency():
    rows = [r for r in result("rq3/figure07_points.csv") if r["axis"] != "ar"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, axis in zip(axes, ("steps", "length")):
        for color, model in zip([BLUE, GREEN, GOLD], sorted(set(r["model"] for r in rows))):
            pts = sorted((int(r["value"]), float(r["tokens_per_second"])) for r in rows
                         if r["axis"] == axis and r["model"] == model)
            ax.plot(*zip(*pts), marker="o", label=model, color=color)
        ax.set_xscale("log", base=2)
        ax.set_xlabel(axis.capitalize())
        ax.set_ylabel("Mean tokens per second")
        ax.grid(axis="y", color=LIGHT)
    axes[1].legend(fontsize=8, frameon=False)
    fig.suptitle("Throughput over functions in the Python CS subset", weight="bold")
    return fig


def cusa():
    rows = [r for r in result("rq4/cusa_buckets.csv") if r["version"] == "cleaned"]
    fig, ax = plt.subplots(figsize=(11, 4.4), constrained_layout=True)
    for m in sorted(set(r["model"] for r in rows)):
        g = sorted([r for r in rows if r["model"] == m], key=lambda r: bucket_order(r["bucket"]))
        ax.plot([x["bucket"] for x in g], [float(x["rouge_l"]) if x["rouge_l"] else float("nan")
                for x in g], label=m, marker="o", ms=4)
    ax.grid(axis="y", color=LIGHT)
    ax.set_ylabel("Mean ROUGE-L (0–1)")
    ax.set_xlabel("Input length bucket")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False, fontsize=8)
    ax.set_title("CUSA after cleaning", loc="left")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build/figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for n, plot in enumerate((family, remasking, efficiency, cusa, qa), 1):
        chart = plot()
        chart.savefig(args.out / f"rq{n}.png", dpi=145, facecolor="white")
        plt.close(chart)
