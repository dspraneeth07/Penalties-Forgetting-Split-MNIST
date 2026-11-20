"""Statistics for ADV-001: seed-level intervals, paired comparisons, the preregistered hypotheses and ablations.

Unit of analysis: one seed (one full training stream). The test set is fixed, so between-seed variation is
variation over initialisation and minibatch order, not over data sets. Intervals are reported two ways:
  boot  percentile bootstrap of the seed mean (10,000 resamples), the preregistered interval
  t     Student t interval with n-1 degrees of freedom, a check on the bootstrap, which is too narrow at n = 5
A verdict needs both intervals to agree; otherwise it is inconclusive.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

SCEN = ("task", "domain", "class")
CORE = ["naive", "ewc", "si", "replay10"]


def key(r: dict) -> str:
    c = r["config"]
    return f"replay{c['buffer_per_class']}" if c["method"] == "replay" else c["method"]


def load_group(root: Path, group: str) -> dict:
    """{scenario: {method: {seed: run}}}"""
    out: dict = {}
    for f in sorted((root / "runs" / group).glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        out.setdefault(r["config"]["scenario"], {}).setdefault(key(r), {})[r["config"]["seed"]] = r
    return out


def interval(x, n_boot=10_000, seed=0, alpha=0.05) -> dict:
    x = np.asarray(x, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, n, size=(n_boot, n))].mean(1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    sd = x.std(ddof=1) if n > 1 else float("nan")
    half = stats.t.ppf(1 - alpha / 2, n - 1) * sd / np.sqrt(n) if n > 1 else float("nan")
    p_boot = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    p_t = float(stats.ttest_1samp(x, 0).pvalue) if n > 1 and sd > 0 else (0.0 if x.mean() != 0 else 1.0)
    return {"mean": float(x.mean()), "sd": float(sd), "n": n, "boot_lo": float(lo), "boot_hi": float(hi),
            "t_lo": float(x.mean() - half), "t_hi": float(x.mean() + half), "p_boot": float(p_boot), "p_t": p_t,
            "values": x.tolist()}


def verdict_positive(iv: dict) -> str:
    """Supported if both intervals lie above 0, refuted if both lie below 0, inconclusive otherwise."""
    if iv["boot_lo"] > 0 and iv["t_lo"] > 0:
        return "supported"
    if iv["boot_hi"] < 0 and iv["t_hi"] < 0:
        return "refuted"
    return "inconclusive"


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def paired(g, sc, a, b, metric="final_avg_acc"):
    seeds = sorted(set(g[sc][a]) & set(g[sc][b]))
    return np.array([g[sc][a][s][metric] - g[sc][b][s][metric] for s in seeds]), seeds


def table(g, metric="final_avg_acc"):
    return {sc: {m: interval([r[metric] for r in runs.values()]) for m, runs in g[sc].items()
                 if all(r[metric] is not None for r in runs.values())} for sc in g}


def rankings(g, sc, methods, seed=None):
    vals = {m: (g[sc][m][seed]["final_avg_acc"] if seed is not None else np.mean([r["final_avg_acc"] for r in g[sc][m].values()]))
            for m in methods}
    return sorted(methods, key=lambda m: -vals[m])


def kendall(r1, r2):
    pos = {m: i for i, m in enumerate(r2)}
    return float(stats.kendalltau(list(range(len(r1))), [pos[m] for m in r1]).statistic)


def hypotheses(g, tuning_A, prefix=""):
    out = {}
    # which regulariser is "best" in class-IL is decided on validation (tuning protocol A), not on test
    reg = "ewc" if tuning_A["class"]["ewc_scores"][str(tuning_A["class"]["ewc_lambda"])] >= \
        tuning_A["class"]["si_scores"][str(tuning_A["class"]["si_c"])] else "si"
    h1 = {}
    for m in ("replay10", "replay50"):
        d, _ = paired(g, "class", m, reg)
        h1[m] = interval(d)
    v = [verdict_positive(iv) for iv in h1.values()]
    out["H1"] = {"best_regulariser_by_validation": reg, "differences": h1,
                 "verdict": "supported" if all(x == "supported" for x in v) else
                 ("refuted" if any(x == "refuted" for x in v) else "inconclusive"),
                 "ledger_rule_refuted": any(iv["boot_lo"] <= 0 for iv in h1.values())}
    dc, seeds = paired(g, "class", "replay10", "ewc")
    dt, _ = paired(g, "task", "replay10", "ewc")
    D = interval(dc - dt)
    out["H2"] = {"gap_class": interval(dc), "gap_task": interval(dt), "difference": D, "verdict": verdict_positive(D)}
    seeds = sorted(g["class"]["naive"])
    taus = [kendall(rankings(g, "task", CORE, s), rankings(g, "class", CORE, s)) for s in seeds]
    differ = sum(t < 1 for t in taus)
    out["H3"] = {"methods": CORE, "rank_task_mean": rankings(g, "task", CORE), "rank_domain_mean": rankings(g, "domain", CORE),
                 "rank_class_mean": rankings(g, "class", CORE), "kendall_tau_task_vs_class_per_seed": taus,
                 "seeds_with_different_ranking": differ, "n_seeds": len(seeds),
                 "verdict": "supported" if differ >= 0.8 * len(seeds) else ("refuted" if differ <= 0.2 * len(seeds) else "inconclusive")}
    # Holm across the three scenarios for replay(10) vs EWC
    comps = {sc: interval(paired(g, sc, "replay10", "ewc")[0]) for sc in SCEN}
    for name in ("p_boot", "p_t"):
        for sc, adj in zip(SCEN, holm([comps[sc][name] for sc in SCEN])):
            comps[sc][name + "_holm"] = adj
    out["replay10_vs_ewc_by_scenario"] = comps
    # RQ2: buffer sweep against the best regulariser in class-IL
    out["RQ2_buffer_vs_best_regulariser"] = {m: interval(paired(g, "class", m, reg)[0])
                                             for m in sorted((k for k in g["class"] if k.startswith("replay")), key=lambda k: int(k[6:]))}
    # practical threshold: >= 5 pp in class-IL with the interval excluding 0
    out["practical_class_il_replay10_vs_best_regulariser"] = {
        "difference": h1["replay10"], "meets_5pp": bool(h1["replay10"]["mean"] >= 0.05 and h1["replay10"]["boot_lo"] > 0 and h1["replay10"]["t_lo"] > 0)}
    return out


def sanity(g):
    joint = interval([r["final_avg_acc"] for r in g["class"]["joint"].values()])
    naive_f = interval([r["forgetting"] for r in g["class"]["naive"].values()])
    return {"joint_class_il": joint, "joint_at_least_0.95": joint["mean"] >= 0.95,
            "naive_class_il_forgetting": naive_f, "naive_forgets": naive_f["mean"] > 0.2,
            "pipeline_valid": joint["mean"] >= 0.95 and naive_f["mean"] > 0.2}


def analyse(root: Path, cfg: dict) -> dict:
    tA = json.loads((root / "tuning_A.json").read_text(encoding="utf-8"))
    tB = json.loads((root / "tuning_B.json").read_text(encoding="utf-8"))
    main = load_group(root, "main")
    res = {"tuning": {"A": tA, "B": tB}, "sanity": sanity(main),
           "final_avg_acc": table(main), "forgetting": table(main, "forgetting"), "bwt": table(main, "bwt"),
           "wall_time_s": table(main, "wall_time_s"),
           "buffer_bytes": {m: main["class"][m][0]["buffer_bytes"] for m in main["class"] if m.startswith("replay")},
           "acc_curves": {sc: {m: np.mean([r["acc_curve"] for r in runs.values()], 0).tolist()
                               for m, runs in main[sc].items() if m != "joint"} for sc in main},
           "hypotheses": hypotheses(main, tA)}
    # ablation: leakage-free tuning (protocol B) vs protocol A, for EWC and SI
    abB = load_group(root, "abl_tuningB")
    res["ablation_tuningB"] = {sc: {m: {"B": interval([r["final_avg_acc"] for r in abB[sc][m].values()]),
                                        "B_minus_A": interval(np.array([abB[sc][m][s]["final_avg_acc"] - main[sc][m][s]["final_avg_acc"] for s in sorted(abB[sc][m])]))}
                                    for m in ("ewc", "si")} for sc in SCEN}
    for name, group in (("ablation_order", "abl_order"), ("ablation_epochs", "abl_epochs")):
        ab = load_group(root, group)
        res[name] = {sc: {m: {"acc": interval([r["final_avg_acc"] for r in ab[sc][m].values()]),
                              "forgetting": interval([r["forgetting"] for r in ab[sc][m].values()]),
                              "acc_minus_main": interval(np.array([ab[sc][m][s]["final_avg_acc"] - main[sc][m][s]["final_avg_acc"] for s in sorted(ab[sc][m])]))}
                          for m in cfg["ablation_methods"]} for sc in SCEN}
        res[name]["rank"] = {sc: rankings(ab, sc, CORE) for sc in SCEN}
    if (root / "runs" / "robust").is_dir():
        rob = load_group(root, "robust")
        merged = {sc: {m: {**main[sc][m], **rob[sc][m]} for m in main[sc]} for sc in SCEN}
        res["robustness_20_seeds"] = {"final_avg_acc": table(merged), "hypotheses": hypotheses(merged, tA)}
    return res
