"""Figures, drawn only from results/<session>/analysis.json and the per-run files. PNG (300 dpi) and SVG."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ._paths import EXPERIMENT  # noqa: E402
from .analysis import load_group  # noqa: E402

SCEN = ("task", "domain", "class")
SCEN_LABEL = {"task": "Task-incremental", "domain": "Domain-incremental", "class": "Class-incremental"}
ORDER = ["naive", "ewc", "si", "replay1", "replay5", "replay10", "replay50", "joint"]
LABEL = {"naive": "Naive", "ewc": "EWC", "si": "SI", "replay1": "Replay m=1", "replay5": "Replay m=5",
         "replay10": "Replay m=10", "replay50": "Replay m=50", "joint": "Joint (upper bound)"}
COL = {"naive": "#6c757d", "ewc": "#1c7ed6", "si": "#7048e8", "replay1": "#ffd8a8", "replay5": "#ffa94d",
       "replay10": "#f76707", "replay50": "#c2410c", "joint": "#2b8a3e"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})


def save(fig, out: Path, name: str):
    for d in (out / "figures", EXPERIMENT / "figures"):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.png", dpi=300)
        fig.savefig(d / f"{name}.svg")
    plt.close(fig)


def fig_final_accuracy(a, out):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
    for ax, sc in zip(axes, SCEN):
        t = a["final_avg_acc"][sc]
        present = [m for m in ORDER if m in t]
        for i, m in enumerate(present):
            iv = t[m]
            ax.errorbar(i, iv["mean"] * 100, yerr=[[100 * (iv["mean"] - iv["t_lo"])], [100 * (iv["t_hi"] - iv["mean"])]],
                        fmt="o", color=COL[m], ms=5, capsize=2.5)
            ax.scatter(np.full(iv["n"], i) + np.linspace(-0.18, 0.18, iv["n"]), np.array(iv["values"]) * 100,
                       s=6, color=COL[m], alpha=0.45, lw=0)
        ax.set_xticks(range(len(present)), [LABEL[m].replace(" (upper bound)", "") for m in present], rotation=50, ha="right")
        ax.set_title(SCEN_LABEL[sc])
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Final average accuracy (%)")
    fig.suptitle(f"Final average test accuracy after task 5 (mean, 95% t interval and each of n={iv['n']} seeds)", y=1.02)
    save(fig, out, "final-accuracy")


def fig_curves(a, out):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
    for ax, sc in zip(axes, SCEN):
        for m in ["naive", "ewc", "si", "replay10", "replay50"]:
            ax.plot(range(1, 6), np.array(a["acc_curves"][sc][m]) * 100, marker="o", ms=3, color=COL[m], label=LABEL[m])
        ax.axhline(a["final_avg_acc"][sc]["joint"]["mean"] * 100, color=COL["joint"], ls="--", lw=1, label="Joint (final)")
        ax.set_title(SCEN_LABEL[sc])
        ax.set_xlabel("Tasks learned")
        ax.set_xticks(range(1, 6))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Average accuracy on tasks seen (%)")
    axes[-1].legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("Average test accuracy over the tasks seen so far, after each task (mean over seeds)", y=1.02)
    save(fig, out, "accuracy-curves")


def fig_buffer(a, out):
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    t = a["final_avg_acc"]["class"]
    ms = sorted(int(k[6:]) for k in t if k.startswith("replay"))
    mean = [t[f"replay{m}"]["mean"] * 100 for m in ms]
    lo = [t[f"replay{m}"]["t_lo"] * 100 for m in ms]
    hi = [t[f"replay{m}"]["t_hi"] * 100 for m in ms]
    ax.fill_between(ms, lo, hi, color=COL["replay10"], alpha=0.2)
    ax.plot(ms, mean, marker="o", color=COL["replay10"], label="Replay")
    for m in ("ewc", "si", "naive"):
        ax.axhspan(t[m]["t_lo"] * 100, t[m]["t_hi"] * 100, color=COL[m], alpha=0.18)
        ax.axhline(t[m]["mean"] * 100, color=COL[m], lw=1.2, label=LABEL[m])
    ax.set_xscale("log")
    ax.set_xticks(ms, [str(m) for m in ms])
    ax.set_xlabel("Replay buffer: stored examples per class")
    ax.set_ylabel("Final average accuracy (%)")
    ax.set_title("Class-incremental: buffer size against regularisers")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.25)
    save(fig, out, "buffer-sweep")


def fig_tuning(a, out):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharey="row", constrained_layout=True)
    for col, sc in enumerate(SCEN):
        for row, (meth, keyname, lab) in enumerate((("ewc", "ewc_scores", r"EWC $\lambda$"), ("si", "si_scores", "SI $c$"))):
            ax = axes[row, col]
            for prot, style in (("A", "-o"), ("B", "--s")):
                sc_ = a["tuning"][prot][sc][keyname]
                xs = sorted(float(k) for k in sc_)
                ax.plot(xs, [sc_[str(x) if str(x) in sc_ else repr(x)] * 100 for x in xs], style, ms=3,
                        color=COL[meth], alpha=1 if prot == "A" else 0.6, label=f"protocol {prot}")
                chosen = a["tuning"][prot][sc]["ewc_lambda" if meth == "ewc" else "si_c"]
                ax.axvline(chosen, color=COL[meth], lw=0.8, ls=":" if prot == "B" else "-", alpha=0.6)
            ax.set_xscale("log")
            ax.set_xlabel(lab)
            ax.grid(alpha=0.25)
            if row == 0:
                ax.set_title(SCEN_LABEL[sc])
        axes[0, col].legend(frameon=False, fontsize=7)
    axes[0, 0].set_ylabel("Validation accuracy (%)")
    axes[1, 0].set_ylabel("Validation accuracy (%)")
    fig.suptitle("Tuning curves on validation data (seed 1000). A: all five tasks; B: first two tasks only")
    save(fig, out, "tuning-curves")


def fig_matrices(root, out):
    g = load_group(root, "main")
    ms = ["naive", "ewc", "si", "replay10"]
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.9), constrained_layout=True)
    for k, (ax, m) in enumerate(zip(axes, ms)):
        R = np.mean([np.array(r["R"]) for r in g["class"][m].values()], 0) * 100
        R = np.where(np.tril(np.ones_like(R)) > 0, R, np.nan)
        im = ax.imshow(R, vmin=0, vmax=100, cmap="viridis")
        for i in range(5):
            for j in range(i + 1):
                ax.text(j, i, f"{R[i, j]:.0f}", ha="center", va="center", fontsize=6.5, color="white" if R[i, j] < 60 else "black")
        ax.set_title(LABEL[m])
        ax.set_xticks(range(5), [f"T{j + 1}" for j in range(5)])
        ax.set_yticks(range(5), [f"after T{i + 1}" for i in range(5)] if k == 0 else [""] * 5)
    fig.colorbar(im, ax=axes, fraction=0.025, label="Test accuracy (%)")
    fig.suptitle("Class-incremental accuracy matrix R[i, j] (mean over seeds)")
    save(fig, out, "class-il-matrices")


def fig_ablations(a, out):
    rows = []
    for sc in SCEN:
        for m in ("ewc", "si"):
            rows.append((f"{SCEN_LABEL[sc][:6]} {LABEL[m]}: tuned on 2 tasks", a["ablation_tuningB"][sc][m]["B_minus_A"]))
    for sc in SCEN:
        for m in ("naive", "ewc", "si", "replay10"):
            rows.append((f"{SCEN_LABEL[sc][:6]} {LABEL[m]}: 1 epoch", a["ablation_epochs"][sc][m]["acc_minus_main"]))
    for sc in SCEN:
        for m in ("naive", "ewc", "si", "replay10"):
            rows.append((f"{SCEN_LABEL[sc][:6]} {LABEL[m]}: shuffled order", a["ablation_order"][sc][m]["acc_minus_main"]))
    fig, ax = plt.subplots(figsize=(6.2, 0.21 * len(rows) + 0.8))
    for i, (lab, iv) in enumerate(rows):
        ax.errorbar(iv["mean"] * 100, i, xerr=[[100 * (iv["mean"] - iv["t_lo"])], [100 * (iv["t_hi"] - iv["mean"])]],
                    fmt="o", ms=3.5, color="#1c7ed6", capsize=2)
    ax.axvline(0, color="0.4", lw=0.8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Change in final average accuracy vs main protocol (percentage points)")
    ax.set_title("Ablations: paired differences over seeds, 95% t interval")
    ax.grid(axis="x", alpha=0.25)
    save(fig, out, "ablations")


def make_all(out: Path):
    a = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    fig_final_accuracy(a, out)
    fig_curves(a, out)
    fig_buffer(a, out)
    fig_tuning(a, out)
    fig_matrices(out, out)
    fig_ablations(a, out)
    print("figures written")


# ---------------------------------------------------------------- post hoc figures (exploratory)
def fig_confusion(p, out):
    ms = ["naive", "ewc", "si", "replay10"]
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.9), constrained_layout=True)
    for k, (ax, m) in enumerate(zip(axes, ms)):
        C = np.array(p["mechanism"]["methods"][m]["confusion_mean"]) * 100
        im = ax.imshow(C, vmin=0, vmax=100, cmap="magma")
        ax.set_title(f"{LABEL[m]} (last task {100 * p['mechanism']['methods'][m]['share_predicted_as_last_task']['mean']:.0f}%)", fontsize=8)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10), [str(i) for i in range(10)] if k == 0 else [""] * 10)
        ax.set_xlabel("Predicted digit")
        if k == 0:
            ax.set_ylabel("True digit")
    fig.colorbar(im, ax=axes, fraction=0.025, label="Share of true class (%)")
    fig.suptitle("Class-IL test confusion after task 5 (mean over seeds 0-4); title: share of predictions in digits 8-9")
    save(fig, out, "posthoc-confusion")


def fig_bias(p, out):
    ms = ["naive", "ewc", "si", "replay10"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), constrained_layout=True)
    x = np.arange(10)
    w = 0.2
    for i, m in enumerate(ms):
        r = p["mechanism"]["methods"][m]
        axes[0].bar(x + (i - 1.5) * w, r["output_bias_mean"], w, color=COL[m], label=LABEL[m])
        axes[1].bar(x + (i - 1.5) * w, r["output_weight_norm_mean"], w, color=COL[m], label=LABEL[m])
    for ax, lab in zip(axes, ("Output bias $b_c$", r"Output weight norm $\|w_c\|$")):
        ax.set_xticks(x)
        ax.set_xlabel("Class (digit)")
        ax.set_ylabel(lab)
        ax.axvspan(7.5, 9.5, color="0.9", zorder=0)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Class-IL output layer after task 5 (mean over seeds); shaded: the last task's classes")
    save(fig, out, "posthoc-output-layer")


def fig_all_matrices(p, out):
    ms = ["naive", "ewc", "si", "replay1", "replay5", "replay10", "replay50"]
    fig, axes = plt.subplots(3, 7, figsize=(12, 5.6), constrained_layout=True)
    for r_, sc in enumerate(SCEN):
        for c_, m in enumerate(ms):
            ax = axes[r_, c_]
            R = np.array(p["plasticity"][sc][m]["R_mean"]) * 100
            R = np.where(np.tril(np.ones_like(R)) > 0, R, np.nan)
            im = ax.imshow(R, vmin=0, vmax=100, cmap="viridis")
            for i in range(5):
                for j in range(i + 1):
                    ax.text(j, i, f"{R[i, j]:.0f}", ha="center", va="center", fontsize=5.5, color="white" if R[i, j] < 60 else "black")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_ == 0:
                ax.set_title(LABEL[m], fontsize=8)
            if c_ == 0:
                ax.set_ylabel(SCEN_LABEL[sc], fontsize=8)
    fig.colorbar(im, ax=axes, fraction=0.015, label="Test accuracy (%)")
    fig.suptitle("Accuracy matrices R[i, j] for every scenario and continual method (rows: after task i; columns: task j; mean over seeds 0-4)")
    save(fig, out, "appendix-all-matrices")


def fig_coverage(p, out):
    cv = p["coverage"]["per_config"]
    keys = list(cv)
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.scatter([cv[k]["t"] * 100 for k in keys], [cv[k]["boot"] * 100 for k in keys], s=16, color="#1c7ed6")
    ax.plot([60, 100], [60, 100], color="0.6", lw=0.8)
    ax.axhline(95, color="#f76707", lw=0.8, ls="--")
    ax.axvline(95, color="#f76707", lw=0.8, ls="--")
    ax.set_xlabel("Coverage of 5-seed t interval (%)")
    ax.set_ylabel("Coverage of 5-seed bootstrap (%)")
    ax.set_title("Do 5-seed 95% intervals contain the 20-seed mean?", fontsize=9)
    ax.grid(alpha=0.25)
    save(fig, out, "posthoc-coverage")


def make_posthoc(out: Path):
    p = json.loads((out / "posthoc.json").read_text(encoding="utf-8"))
    fig_confusion(p, out)
    fig_bias(p, out)
    fig_all_matrices(p, out)
    fig_coverage(p, out)
    fig_dynamics(out)
    print("post hoc figures written")


def fig_dynamics(out: Path):
    f = out / "posthoc_dynamics.json"
    if not f.is_file():
        return
    d = json.loads(f.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.2), sharex=True, constrained_layout=True)
    for m, v in d["methods"].items():
        pos, step = np.array(v["pos"]), np.array(v["step"])
        offs = {p: sum(step[pos == q].max() for q in sorted(set(pos)) if q < p) for p in sorted(set(pos))}
        x = np.array([offs[p] + s for p, s in zip(pos, step)])
        for ax, key in zip(axes, ("old_mass", "old_acc", "bias_drift")):
            y = np.array(v[key]) * (100 if key != "bias_drift" else 1)
            for p in sorted(set(pos)):
                sel = pos == p
                ax.plot(x[sel], y[sel], color=COL[m], lw=1.3, label=LABEL[m] if p == min(pos) else None,
                        ls="--" if m == "ewc" else "-")
    for p in sorted(set(pos))[1:]:
        for ax in axes:
            ax.axvline(offs[p], color="0.7", lw=0.6)
    axes[0].set_ylabel("Old-class prob.\non new data (%)")
    axes[1].set_ylabel("Accuracy on\nold tasks (%)")
    axes[2].set_ylabel("Old-class bias\ndrift in task")
    axes[2].set_xlabel("Optimiser steps during tasks 2-5 (vertical lines: task boundaries)")
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=7, ncol=4)
    fig.suptitle(f"Class-IL training dynamics (validation data, every {d['every']} steps, mean over seeds 0-4)")
    save(fig, out, "posthoc-dynamics")
