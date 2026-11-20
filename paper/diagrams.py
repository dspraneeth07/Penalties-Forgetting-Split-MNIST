#!/usr/bin/env python3
"""Draws the two schematic figures of the ADV-001 paper (conceptual diagrams, no data):
figures/study-overview.{pdf,png}  the study design, from data to verdicts
figures/architecture.{pdf,png}     the network, the three scenario heads and one training step of each method
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})

INK = "#1f2933"
MUTED = "#52606d"
C = {"data": ("#e8f1fb", "#1c64b4"), "net": ("#eef0ff", "#4c51bf"), "method": ("#fff4e5", "#c05621"),
     "proto": ("#e9f7ef", "#2f855a"), "stats": ("#f3ebff", "#6b46c1"), "grey": ("#f5f7fa", "#7b8794"),
     "red": ("#fdecec", "#c53030")}


def box(ax, x, y, w, h, text, kind="grey", size=7.2, title=None, center=False):
    """Rounded box. With a title, the title sits at the top-left and the text below it."""
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.012", fc=fc, ec=ec, lw=1.1,
                                transform=ax.transAxes, zorder=2))
    if title:
        ax.text(x + 0.007, y + h - 0.014, title, transform=ax.transAxes, ha="left", va="top", fontsize=size + 0.6,
                weight="bold", color=ec, zorder=3)
        ax.text(x + 0.007, y + h - 0.058, text, transform=ax.transAxes, ha="left", va="top", fontsize=size,
                color=INK, zorder=3, linespacing=1.3)
    else:
        ax.text(x + w / 2 if center else x + 0.007, y + h / 2, text, transform=ax.transAxes,
                ha="center" if center else "left", va="center", fontsize=size, color=INK, zorder=3, linespacing=1.3)


def arrow(ax, p, q, color=MUTED, lw=1.1):
    ax.add_patch(FancyArrowPatch(p, q, transform=ax.transAxes, arrowstyle="-|>", mutation_scale=9, color=color,
                                 lw=lw, zorder=1, shrinkA=0, shrinkB=0))


def header(ax, x, y, text, color):
    ax.text(x, y, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=9, weight="bold", color=color)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def overview():
    fig = plt.figure(figsize=(7.4, 3.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    cols = {"data": (0.01, 0.175), "net": (0.215, 0.32), "proto": (0.575, 0.19), "stats": (0.80, 0.195)}
    for k, t in (("data", "1  Data"), ("net", "2  Learner and methods"), ("proto", "3  Protocol"), ("stats", "4  Inference")):
        header(ax, cols[k][0], 0.935, t, C[k][1])

    # 1 data
    x0, w0 = cols["data"]
    box(ax, x0, 0.74, w0, 0.17, "4 official IDX files,\nMD5-verified;\n60k train / 10k test", "data", title="MNIST")
    for i, t in enumerate(["T1   0 | 1", "T2   2 | 3", "T3   4 | 5", "T4   6 | 7", "T5   8 | 9"]):
        y = 0.6 - i * 0.095
        box(ax, x0 + 0.02, y, w0 - 0.04, 0.07, t, "data", size=8, center=True)
        arrow(ax, (x0 + w0 / 2, (y + 0.095) if i else 0.74), (x0 + w0 / 2, y + 0.07))
    ax.text(x0 + w0 / 2, 0.19, "fixed order; 10% of each\ntask held out for validation", transform=ax.transAxes,
            ha="center", va="top", fontsize=6.6, color=MUTED)

    # 2 learner and methods
    x1, w1 = cols["net"]
    box(ax, x1, 0.74, w1, 0.17, "MLP 784-400-400 (ReLU); Adam, batch 128,\n5 epochs per task; same initial weights and\nminibatch order for every method of a seed",
        "net", title="Shared network")
    gap = 0.01
    bw = (w1 - 2 * gap) / 3
    for i, (h, d) in enumerate((("Task-IL", "task id given;\n2 of 10 outputs"), ("Domain-IL", "no task id;\n2 outputs"),
                                ("Class-IL", "no task id;\n10 outputs"))):
        x = x1 + i * (bw + gap)
        box(ax, x, 0.55, bw, 0.14, d, "net", size=6.0, title=h)
        arrow(ax, (x1 + w1 / 2, 0.74), (x + bw / 2, 0.69))
    ax.text(x1 + w1 / 2, 0.505, "5 methods in each scenario", transform=ax.transAxes, ha="center", fontsize=7,
            color=C["method"][1], weight="bold")
    meth = [("Naive", "plain\nfine-tuning", "method"), ("EWC", "Fisher-weighted\nanchor penalty", "method"),
            ("SI", "path-integral\nanchor penalty", "method"), ("Replay", "m = 1, 5, 10, 50\nper class", "method"),
            ("Joint", "all tasks at\nonce (ceiling)", "grey")]
    for i, (h, d, k) in enumerate(meth):
        x = x1 + (i % 3) * (bw + gap)
        y = 0.345 if i < 3 else 0.18
        box(ax, x, y, bw, 0.13, d, k, size=6.0, title=h)
    ax.text(x1 + 2 * (bw + gap) + bw / 2, 0.245, "8 configurations\nx 3 scenarios", transform=ax.transAxes,
            ha="center", va="center", fontsize=6.8, color=MUTED)
    arrow(ax, (x0 + w0 - 0.012, 0.45), (x1, 0.45))

    # 3 protocol
    x2, w2 = cols["proto"]
    steps = [("Tuning", "validation only, seed 1000\nA: all tasks; B: tasks 1-2", "proto"),
             ("Freeze", "hypotheses and config,\nSHA-256 hash committed", "red"),
             ("Main grid", "seeds 0-4, paired by seed\n120 runs + 150 ablations", "proto"),
             ("Robustness", "seeds 5-19, 360 runs", "proto"),
             ("Exploratory", "mechanism, dynamics,\ncoverage (post hoc)", "grey")]
    ph, pg = 0.13, 0.035
    for i, (h, d, k) in enumerate(steps):
        y = 0.78 - i * (ph + pg)
        box(ax, x2, y, w2, ph, d, k, size=6.9, title=h)
        if i:
            arrow(ax, (x2 + w2 / 2, y + ph + pg), (x2 + w2 / 2, y + ph))
    arrow(ax, (x1 + w1, 0.45), (x2, 0.45))

    # 4 inference
    x3, w3 = cols["stats"]
    inf = [("Accuracy matrix", "R[i, j] = accuracy on\ntask j after task i", 0.13),
           ("Intervals", "paired over seeds:\nbootstrap and Student t;\nboth must agree", 0.165),
           ("Multiplicity", "Holm across scenarios", 0.10),
           ("Verdicts", "H1-H3: supported /\nrefuted / inconclusive", 0.13)]
    y, prev = 0.91, None
    for h, d, hh in inf:
        y -= hh
        box(ax, x3, y, w3, hh, d, "stats", size=6.9, title=h)
        if prev is not None:
            arrow(ax, (x3 + w3 / 2, prev), (x3 + w3 / 2, y + hh))
        prev = y
        y -= 0.04
    main_mid = 0.78 - 2 * (ph + pg) + ph / 2
    arrow(ax, (x2 + w2, main_mid), (x3, 0.91 - 0.13 / 2))
    save(fig, "study-overview")


def architecture():
    fig = plt.figure(figsize=(7.4, 3.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    header(ax, 0.01, 0.935, "(a)  Network and scenario heads", C["net"][1])
    header(ax, 0.545, 0.935, "(b)  One training step on task t", C["method"][1])

    # (a) layers
    layers = [("Input", "x: 784\n(28 x 28)", "data"), ("Hidden 1", "400\nReLU", "net"), ("Hidden 2", "400\nReLU", "net"),
              ("Output", "W, b", "net")]
    lw, lg = 0.098, 0.035
    for i, (h, d, k) in enumerate(layers):
        x = 0.01 + i * (lw + lg)
        box(ax, x, 0.62, lw, 0.24, d, k, size=7.2, title=h)
        if i:
            arrow(ax, (x - lg, 0.74), (x, 0.74))
    ax.text(0.19, 0.585, "h(x): features shared by all tasks", transform=ax.transAxes,
            ha="center", va="top", fontsize=6.8, color=MUTED)
    out_x = 0.01 + 3 * (lw + lg)
    heads = [("Task-IL", "the task's 2 logits;\ntarget y - 2k", 0.39),
             ("Domain-IL", "2 outputs for all\ntasks; target y mod 2", 0.225),
             ("Class-IL", "10 outputs, unseen\nmasked; target y", 0.06)]
    for h, d, y in heads:
        box(ax, out_x - 0.035, y, 0.165, 0.135, d, "net", size=6.6, title=h)
    bus = out_x - 0.06
    ax.plot([out_x + lw / 2, out_x + lw / 2, bus, bus], [0.62, 0.575, 0.575, heads[-1][2] + 0.0675],
            transform=ax.transAxes, color=MUTED, lw=1.1, zorder=1)
    for _, _, y in heads:
        arrow(ax, (bus, y + 0.0675), (out_x - 0.035, y + 0.0675))
    box(ax, 0.01, 0.06, 0.33, 0.17, "softmax cross-entropy on the scenario's head;\nprediction = argmax over the same outputs;\nonly the head differs between scenarios",
        "grey", size=6.8, title="Loss and prediction")
    ax.text(bus - 0.01, 0.30, "one head\nper scenario", transform=ax.transAxes, ha="right", va="center",
            fontsize=6.8, color=MUTED)

    # (b) training step
    bx, bw = 0.545, 0.445
    half = (bw - 0.02) / 2
    box(ax, bx, 0.74, half, 0.14, "minibatch B of task t\nin the seed's fixed order", "data", size=6.9, title="New data")
    box(ax, bx + half + 0.02, 0.74, half, 0.14, "batch B' drawn from the\nbuffer (m per old class)", "method", size=6.9,
        title="Replay only")
    box(ax, bx, 0.495, bw, 0.175, "naive, EWC, SI:  L = CE(B)\nreplay:  L = (1/t) CE(B) + (1 - 1/t) CE(B')", "net",
        size=6.9, title="Task loss")
    arrow(ax, (bx + half / 2, 0.74), (bx + half / 2, 0.67))
    arrow(ax, (bx + half + 0.02 + half / 2, 0.74), (bx + half + 0.02 + half / 2, 0.67))
    box(ax, bx, 0.245, bw, 0.18, "g = dL/dθ (back-propagation), then\nEWC:  g += λ Σk Fk ⊙ (θ - θ*k)\nSI:  g += 2c Ω ⊙ (θ - θ*)",
        "method", size=6.9, title="Gradient with penalty")
    arrow(ax, (bx + bw / 2, 0.495), (bx + bw / 2, 0.425))
    box(ax, bx, 0.03, half, 0.15, "Adam step with g;\nstate reset per task", "proto", size=6.9, title="Update")
    box(ax, bx + half + 0.02, 0.0, half, 0.18, "EWC: Fisher Ft, anchor\nSI: update Ω, anchor\nreplay: store m per class",
        "grey", size=6.6, title="End of task t")
    arrow(ax, (bx + half / 2, 0.245), (bx + half / 2, 0.18))
    arrow(ax, (bx + half, 0.105), (bx + half + 0.02, 0.105))
    save(fig, "architecture")


if __name__ == "__main__":
    overview()
    architecture()
    print("diagrams written")
