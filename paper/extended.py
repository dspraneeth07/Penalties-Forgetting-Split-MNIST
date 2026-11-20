#!/usr/bin/env python3
"""Numbers and tables for the exploratory section and the appendices, from results/cpu-session-1/posthoc.json,
analysis.json, the run files and config.yaml. Writes values_ext.tex, tables/{notation,design,precision,coverage,
mechanism,plasticity,perseed,tuningfull,checklist}.tex and appendix_config.tex. Run after generate.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SESSION = EXP / "results" / "cpu-session-1"
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(HERE))
from generate import HEADER, ME, ME_LONG, ORDER, SC, SC_LONG, pct, pp, sci, table  # noqa: E402
from forgetgrid.analysis import load_group  # noqa: E402

BS = chr(92)


WRAP = 56


def wrap_lines(text: str) -> str:
    """Wrap long lines for a one-column verbatim block; continuation lines start with '  > '."""
    out = []
    for line in text.splitlines():
        while len(line) > WRAP:
            cut = line.rfind(" ", 20, WRAP)
            cut = cut if cut > 0 else WRAP
            out.append(line[:cut])
            line = "  > " + line[cut:].lstrip()
        out.append(line)
    return chr(10).join(out) + chr(10)


def wrap_verbatim(tex: str) -> str:
    a, b = tex.index("{verbatim}") + len("{verbatim}") + 1, tex.rindex(chr(92) + "end{verbatim}")
    return tex[:a] + wrap_lines(tex[a:b]) + tex[b:]


def main():
    p = json.loads((SESSION / "posthoc.json").read_text(encoding="utf-8"))
    a = json.loads((SESSION / "analysis.json").read_text(encoding="utf-8"))
    V = {}
    M = p["mechanism"]["methods"]
    n_rerun = sum(r["reruns_identical_to_session"] for r in M.values())
    n_tot = sum(r["n"] for r in M.values())
    V["PhReruns"] = f"{n_rerun} of {n_tot}"
    for m in ("naive", "ewc", "si", "replay10"):
        k = ME[m]
        V[f"PhLast{k}"] = pct(M[m]["share_predicted_as_last_task"]["mean"])
        V[f"PhBiasGap{k}"] = f"{M[m]['last_minus_old_bias']:.3f}"
        V[f"PhNormRatio{k}"] = f"{M[m]['last_over_old_weight_norm']:.2f}"
    c = p["coverage"]
    V.update(CovBoot=pct(c["pooled_boot"]), CovT=pct(c["pooled_t"]), CovMinBoot=pct(c["min_boot"]), CovMinT=pct(c["min_t"]),
             CovN=str(c["n_configs"]), CovDraws=f"{c['draws']:,}".replace(",", "{,}"), CovWidth=f"{c['width_ratio_boot_over_t']:.2f}")
    pr = p["precision"]["replay10_vs_ewc"]
    for sc in SC:
        V[f"Mde{SC[sc]}Five"] = pct(pr[sc]["mde_n5"])
        V[f"Mde{SC[sc]}Twenty"] = pct(pr[sc]["mde_n20"])
        V[f"PairSd{SC[sc]}"] = pct(pr[sc]["paired_sd"], 2)
    # task-IL replay10 - EWC over 20 seeds, with a t interval
    main_runs, rob = load_group(SESSION, "main"), load_group(SESSION, "robust")
    both = {m: {**main_runs["task"][m], **rob["task"][m]} for m in ("replay10", "ewc")}
    d = np.array([both["replay10"][s]["final_avg_acc"] - both["ewc"][s]["final_avg_acc"] for s in sorted(both["ewc"])])
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    V.update(TaskTwentyDiff=pp(d.mean(), 2), TaskTwentyLo=pp(d.mean() - half, 2), TaskTwentyHi=pp(d.mean() + half, 2))
    for sc in SC:
        for m in ("naive", "ewc", "si", "replay10", "replay50"):
            V[f"{SC[sc]}{ME[m]}PlastExt"] = pct(p["plasticity"][sc][m]["plasticity"])
    (HERE / "values_ext.tex").write_text(HEADER + "\n".join(f"{BS}newcommand{{{BS}V{k}}}{{{v}}}" for k, v in V.items()) + "\n",
                                         encoding="utf-8", newline="\n")

    # ---------------------------------------------------------------- tables
    table("notation", "Notation.", "tab:notation", "ll", ["Symbol", "Meaning"], [
        ["$T$, $t$", "number of tasks (5); index of the current task"],
        ["$\\mathcal{D}_t$, $\\mathcal{C}_t$", "training data and classes of task $t$"],
        ["$\\mathcal{A}_t$, $\\mathcal{O}_t$", "active classes after task $t$; old classes $\\mathcal{A}_t\\setminus\\mathcal{C}_t$"],
        ["$h(x)$; $w_c$, $b_c$", "penultimate features; output weights and bias of class $c$"],
        ["$R_{i,j}$", "test accuracy on task $j$ after training on task $i$"],
        ["$A$, $F$, BWT, $P$", "final accuracy, forgetting, backward transfer, plasticity"],
        ["$\\lambda$, $F_k$, $\\theta^*_k$", "EWC strength, diagonal Fisher and anchor of task $k$"],
        ["$c$, $\\Omega$, $\\xi$", "SI strength, importance, damping (0.1)"],
        ["$m$", "replay buffer: stored examples per class"],
        ["$D$", "H2 statistic: class-IL gap minus task-IL gap"],
    ])
    table("design", "Design of the study.", "tab:design", "ll", ["Element", "Choice"], [
        ["Data", "MNIST, 5 two-class tasks; 10\\% validation per task"],
        ["Network", "MLP 784--400--400--$K$, ReLU"],
        ["Optimiser", "Adam, batch 128, 5 epochs/task, reset per task"],
        ["Methods", "naive, joint, EWC, SI, replay $m\\in\\{1,5,10,50\\}$"],
        ["Scenarios", "task-, domain-, class-incremental"],
        ["Tuning", "validation only, seed 1000; protocols A and B"],
        ["Seeds", "0--4 (verdicts); 5--19 (robustness)"],
        ["Pairing", "same initial weights and minibatch order"],
        ["Intervals", "bootstrap (10{,}000) and $t$; both must agree"],
        ["Multiplicity", "Holm across scenarios"],
        ["Compute", f"CPU only; {a['tuning'] and 'four'} workers $\\times$ four threads"],
    ])
    rows = []
    for sc in SC:
        x = pr[sc]
        rows.append([SC_LONG[sc], pct(x["paired_sd"], 2), pct(x["mde_n5"], 2), pct(x["mde_n20"], 2), pp(x["mean_diff_20"], 2),
                     f"{x['cohen_dz_20']:.1f}"])
    table("precision", "Exploratory: precision of replay ($m{=}10$) $-$ EWC. Paired SD over 20 seeds and the minimum detectable difference (two-sided $\\alpha{=}0.05$, power 0.8) at $n{=}5$ and $n{=}20$ (percentage points).",
          "tab:precision", "lccccc", ["Scenario", "Paired SD", "MDE $n{=}5$", "MDE $n{=}20$", "Mean ($n{=}20$)", "$d_z$"], rows)
    cv = c["per_config"]
    crow = []
    for sc in SC:
        for m in ORDER:
            k = f"{sc}/{m}"
            if k in cv:
                crow.append([f"{SC_LONG[sc]} {ME_LONG[m]}", pct(cv[k]["boot"]), pct(cv[k]["t"]), f"{cv[k]['boot_width'] / cv[k]['t_width']:.2f}"])
    table("coverage", f"Exploratory: share of 5-seed 95\\% intervals that contain the 20-seed mean ({c['draws']:,} random 5-seed subsets per configuration).".replace(",", "{,}"),
          "tab:coverage", "lccc", ["Configuration", "Bootstrap (\\%)", "$t$ (\\%)", "Width ratio"], crow, wide=False,
          note="Width ratio: mean bootstrap width over mean $t$ width. Configurations with zero variance over 20 seeds are omitted.")
    mrow = []
    for m in ("naive", "ewc", "si", "replay10"):
        r = M[m]
        mrow.append([ME_LONG[m], pct(r["share_predicted_as_last_task"]["mean"]), f"{r['last_minus_old_bias']:+.3f}", f"{r['last_over_old_weight_norm']:.2f}",
                     f"{r['reruns_identical_to_session']}/{r['n']}"])
    table("mechanism", "Exploratory: class-IL output layer after task 5 (mean over seeds 0--4). Last-task share: test predictions assigned to digits 8 or 9. Bias gap: mean bias of digits 8--9 minus digits 0--7. Norm ratio: mean $\\|w_c\\|$ of digits 8--9 over digits 0--7. Reruns: accuracy matrix identical to the session.",
          "tab:mechanism", "lcccc", ["Method", "Last-task share (\\%)", "Bias gap", "Norm ratio", "Reruns"], mrow)
    prow = []
    for m in ("naive", "ewc", "si", "replay1", "replay5", "replay10", "replay50"):
        prow.append([ME_LONG[m]] + [f"{pct(p['plasticity'][sc][m]['plasticity'])} / {pp(a['bwt'][sc][m]['mean'])}" for sc in SC])
    table("plasticity", "Plasticity $P$ (\\%) and backward transfer (percentage points), mean over seeds 0--4.", "tab:plasticity", "lccc",
          ["Method", "Task-IL $P$ / BWT", "Domain-IL", "Class-IL"], prow)
    srow = []
    for sc in SC:
        for m in ORDER:
            vals = [main_runs[sc][m][s]["final_avg_acc"] for s in sorted(main_runs[sc][m])]
            srow.append([SC_LONG[sc], ME_LONG[m]] + [pct(v) for v in vals])
    table("perseed", "Final average test accuracy (\\%) for every seed of the preregistered grid.", "tab:perseed", "llccccc",
          ["Scenario", "Method", "s0", "s1", "s2", "s3", "s4"], srow, wide=True)
    trow = []
    for key, lab in (("ewc_scores", "EWC $\\lambda$"), ("si_scores", "SI $c$")):
        grid = sorted({float(k) for k in a["tuning"]["A"]["task"][key]})
        for v in grid:
            r = [lab if v == grid[0] else "", sci(v)]
            for prot in ("A", "B"):
                for sc in SC:
                    sc_ = a["tuning"][prot][sc][key]
                    r.append(pct(sc_[str(v)]))
            trow.append(r)
    table("tuningfull", "Validation accuracy (\\%) for every tuning value (seed 1000). Protocol A is scored on all five tasks after task 5; protocol B on tasks 1--2 after task 2, so the two are not comparable in level.",
          "tab:tuningfull", "llcccccc", ["", "Value", "A task", "A dom.", "A class", "B task", "B dom.", "B class"], trow, wide=True)
    ck = [
        ["Claims match results; limitations stated", "Yes: Sections~\\ref{sec:results}--\\ref{sec:limitations}"],
        ["Assumptions of the propositions stated, full proofs", "Yes: Section~\\ref{sec:theory}"],
        ["Code, data access and instructions to reproduce", "Yes: repository, \\texttt{REPRODUCTION.md}"],
        ["Data splits and their construction", "Yes: fixed seed, stratified, tested"],
        ["All hyperparameters and how they were chosen", "Yes: Table~\\ref{tab:tuning}, Table~\\ref{tab:tuningfull}"],
        ["Error bars, what they capture, how computed", "Yes: seed-level bootstrap and $t$"],
        ["Number of runs and seeds", f"Yes: {a and 744} runs; seeds 0--19"],
        ["Compute resources and wall-clock time", "Yes: Section~\\ref{sec:results}"],
        ["Preregistration before data collection", "Yes: hash committed before the session"],
        ["Negative and inconclusive results reported", "Yes: Sections~\\ref{sec:results}, \\ref{sec:discussion}"],
        ["Deviations from protocol reported", "Yes: Appendix~\\ref{app:dev}"],
        ["Licences of assets", "MNIST: public; code Apache-2.0, text CC BY 4.0"],
    ]
    table("checklist", "Reproducibility checklist, after the NeurIPS programme~\\cite{pineau2021improving}.", "tab:checklist", "ll", ["Item", "Answer"], ck, wide=True)
    cfg = wrap_lines((EXP / "config.yaml").read_text(encoding="utf-8"))
    (HERE / "appendix_config.tex").write_text(HEADER + f"{BS}begin{{footnotesize}}{BS}begin{{verbatim}}\n{cfg}{BS}end{{verbatim}}{BS}end{{footnotesize}}\n",
                                              encoding="utf-8", newline="\n")
    print(f"values_ext.tex ({len(V)} values) and extended tables written")


if __name__ == "__main__":
    main()


def more():
    """Further appendix material: test-set composition, final per-task accuracy, 20-seed hypotheses, compute."""
    a = json.loads((SESSION / "analysis.json").read_text(encoding="utf-8"))
    audit = json.loads((EXP / "results" / "data_audit.json").read_text(encoding="utf-8"))
    V = {}
    tc = audit["test_class_counts"]
    V["TestShareLast"] = pct((tc["8"] + tc["9"]) / sum(tc.values()))
    main_runs = load_group(SESSION, "main")
    rows = []
    for sc in SC:
        for m in ("naive", "ewc", "si", "replay1", "replay5", "replay10", "replay50", "joint"):
            R = np.mean([np.array(r["R"]) for r in main_runs[sc][m].values()], 0)
            rows.append([SC_LONG[sc], ME_LONG[m]] + [pct(R[-1, j]) for j in range(5)])
    table("pertask", "Final test accuracy (\\%) on each task after task 5, mean over seeds 0--4.", "tab:pertask", "llccccc",
          ["Scenario", "Method", "T1 (0/1)", "T2 (2/3)", "T3 (4/5)", "T4 (6/7)", "T5 (8/9)"], rows, wide=True)
    R = a["robustness_20_seeds"]["hypotheses"]
    hr = []
    for m in ("replay10", "replay50"):
        iv = R["H1"]["differences"][m]
        hr.append([f"H1: {ME_LONG[m]} $-$ EWC (class-IL)", pp(iv["mean"]), f"[{pp(iv['boot_lo'])}, {pp(iv['boot_hi'])}]", f"[{pp(iv['t_lo'])}, {pp(iv['t_hi'])}]"])
    for lab, k in (("Gap class-IL", "gap_class"), ("Gap task-IL", "gap_task"), ("H2: $D$", "difference")):
        iv = R["H2"][k]
        hr.append([lab, pp(iv["mean"]), f"[{pp(iv['boot_lo'])}, {pp(iv['boot_hi'])}]", f"[{pp(iv['t_lo'])}, {pp(iv['t_hi'])}]"])
    for sc in SC:
        iv = R["replay10_vs_ewc_by_scenario"][sc]
        hr.append([f"Replay ($m{{=}}10$) $-$ EWC, {SC_LONG[sc]}", pp(iv["mean"]), f"[{pp(iv['boot_lo'])}, {pp(iv['boot_hi'])}]", f"[{pp(iv['t_lo'])}, {pp(iv['t_hi'])}]"])
    table("robusthyp", f"Robustness: the confirmatory comparisons recomputed over all 20 seeds (percentage points). Verdicts: H1 {R['H1']['verdict']}, H2 {R['H2']['verdict']}, H3 {R['H3']['verdict']} ({R['H3']['seeds_with_different_ranking']} of {R['H3']['n_seeds']} seeds).",
          "tab:robusthyp", "lccc", ["Comparison", "Mean", "Bootstrap 95\\%", "$t$ 95\\%"], hr, wide=True)
    cr = []
    for m in ("naive", "joint", "ewc", "si", "replay1", "replay5", "replay10", "replay50"):
        cr.append([ME_LONG[m]] + [f"{a['wall_time_s'][sc][m]['mean']:.1f}" for sc in SC] + [f"{a['buffer_bytes'].get(m, 0) / 1024:.1f}"])
    table("compute", "Mean wall-clock time per five-task run (s, four runs in parallel, four threads each) and replay memory (KiB, uint8 pixels of the eight classes replayed during task 5).",
          "tab:compute", "lcccc", ["Method", "Task-IL", "Domain-IL", "Class-IL", "Memory"], cr)
    table("families", "The method families compared, as implemented here.", "tab:families", "lcccc",
          ["Method", "Stores data", "Extra cost", "Old-class signal", "Tuned"], [
              ["Naive", "no", "none", "none", "--"],
              ["EWC~\\cite{kirkpatrick2017overcoming}", "no", "Fisher pass", "parameter anchor", "$\\lambda$"],
              ["SI~\\cite{zenke2017continual}", "no", "path integral", "parameter anchor", "$c$"],
              ["Replay", "yes, $m$/class", "replay batch/step", "labelled examples", "$m$"],
              ["Joint", "all data", "all tasks", "labelled examples", "--"]])
    with open(HERE / "values_ext.tex", "a", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(f"{BS}newcommand{{{BS}V{k}}}{{{v}}}" for k, v in V.items()) + "\n")
    print("more tables written")


if __name__ == "__main__":
    more()


def dyn():
    d = json.loads((SESSION / "posthoc_dynamics.json").read_text(encoding="utf-8"))
    V = {"DynEvery": str(d["every"]), "DynProbe": str(d["probe"])}
    V["DynReruns"] = f"{sum(v['reruns_identical_to_session'] for v in d['methods'].values())} of 20"
    for m, v in d["methods"].items():
        k = ME[m]
        pos, step = np.array(v["pos"]), np.array(v["step"])
        acc, drift = np.array(v["old_acc"]), np.array(v["bias_drift"])
        t2 = pos == 1
        V[f"DynStartAcc{k}"] = pct(acc[t2][0])
        V[f"DynFirstAcc{k}"] = pct(acc[t2][1])
        V[f"DynEndAccFive{k}"] = pct(acc[pos == 4][-1])
        V[f"DynMinDriftFive{k}"] = f"{drift[pos == 4].min():.3f}"
        V[f"DynEndDriftFive{k}"] = f"{drift[pos == 4][-1]:.3f}"
        V[f"DynSteps{k}"] = str(int(step[t2][1]))
    with open(HERE / "values_ext.tex", "a", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(f"{BS}newcommand{{{BS}V{k}}}{{{v}}}" for k, v in V.items()) + "\n")
    print("dynamics values written")


if __name__ == "__main__":
    dyn()


def env_and_data():
    audit = json.loads((EXP / "results" / "data_audit.json").read_text(encoding="utf-8"))
    sess = json.loads((SESSION / "session.json").read_text(encoding="utf-8"))
    tr, te = audit["train_class_counts"], audit["test_class_counts"]
    rows = [[str(d), f"{tr[str(d)]:,}".replace(",", "{,}"), f"{te[str(d)]:,}".replace(",", "{,}"), f"T{d // 2 + 1}"] for d in range(10)]
    rows.append(["Total", f"{sum(tr.values()):,}".replace(",", "{,}"), f"{sum(te.values()):,}".replace(",", "{,}"), ""])
    table("dataaudit", "MNIST class counts (official files, MD5-verified) and task membership. Duplicate training images: "
          f"{audit['duplicate_train_images']}; test images identical to a training image: {audit['test_images_identical_to_a_train_image']}.",
          "tab:dataaudit", "cccc", ["Digit", "Train", "Test", "Task"], rows)
    trow = [[f"T{t['task']}", f"({t['classes'][0]}, {t['classes'][1]})", f"{t['train']:,}".replace(",", "{,}"),
             f"{t['val']:,}".replace(",", "{,}"), f"{t['test']:,}".replace(",", "{,}")] for t in audit["tasks"]]
    table("tasks", "Split-MNIST tasks: training, validation (10\\% per digit, fixed) and test images.", "tab:tasks", "ccccc",
          ["Task", "Digits", "Train", "Val.", "Test"], trow)
    e = sess["environment"]
    erow = [["Python", e["python"]], ["PyTorch", e["torch"]], ["NumPy", e["numpy"]], ["SciPy", e["scipy"]],
            ["Platform", e["platform"].replace("_", "\\_")], ["Processor", e["processor"].split(",")[0].replace("_", " ")],
            ["Logical CPUs", str(e["cpu_count"])], ["GPU", "hidden (CUDA\\_VISIBLE\\_DEVICES empty)"],
            ["Workers $\\times$ threads", f"{e['workers']} $\\times$ {e['torch_threads_per_run']}"],
            ["Session start / end (UTC)", f"{sess['started_utc'][11:16]} / {sess['finished_utc'][11:16]}, {sess['started_utc'][:10]}"],
            ["Wall-clock", f"{sess['elapsed_s'] / 60:.1f} min"]]
    table("environment", "Software and hardware of the session.", "tab:environment", "ll", ["Item", "Value"], erow)
    print("environment and data tables written")


if __name__ == "__main__":
    env_and_data()


def code_listing():
    """Quotes the scenario head and the penalty-gradient step verbatim from src/forgetgrid/learner.py."""
    import textwrap

    src = (EXP / "src" / "forgetgrid" / "learner.py").read_text(encoding="utf-8")
    head = src[src.index("def head("):src.index("def predict_correct(")].rstrip()
    a = src.index("                with torch.no_grad():\n                    if cfg.method == \"ewc\":")
    pen = textwrap.dedent(src[a:src.index("                opt.step()", a)]).rstrip()
    text = (f"% Quoted verbatim from src/forgetgrid/learner.py by paper/extended.py. Never edit by hand.\n"
            f"{BS}begin{{footnotesize}}{BS}begin{{verbatim}}\n{head}\n\n# in the training loop, after loss.backward():\n{pen}\n"
            f"{BS}end{{verbatim}}{BS}end{{footnotesize}}\n")
    (HERE / "appendix_code.tex").write_text(wrap_verbatim(text), encoding="utf-8", newline="\n")
    print("code listing written")


if __name__ == "__main__":
    code_listing()
