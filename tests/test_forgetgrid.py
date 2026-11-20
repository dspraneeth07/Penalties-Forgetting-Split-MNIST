"""Unit and integration tests for forgetgrid. They run on small synthetic data, so no download is needed."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forgetgrid import analysis, data, learner  # noqa: E402
from forgetgrid.learner import RunConfig  # noqa: E402


def synthetic(n_per_class=60, n_test=20, seed=0):
    """Ten separable 'digits': each class lights a different block of pixels."""
    rng = np.random.default_rng(seed)

    def make(n):
        y = np.repeat(np.arange(10), n)
        x = rng.integers(0, 40, size=(len(y), 784)).astype(np.uint8)
        for c in range(10):
            x[y == c, c * 70:(c + 1) * 70] = 220
        return x, y.astype(np.int64)

    xtr, ytr = make(n_per_class)
    xte, yte = make(n_test)
    m = data.Mnist(xtr, ytr, xte, yte)
    return m, data.split_mnist(m)


M, TASKS = synthetic()


def test_split_is_disjoint_stratified_and_complete():
    for t in TASKS:
        assert not set(t.train) & set(t.val)
        assert set(np.unique(M.y_train[t.train])) == set(t.classes) == set(np.unique(M.y_train[t.val]))
        assert set(np.unique(M.y_test[t.test])) == set(t.classes)
        for d in t.classes:
            assert (M.y_train[t.val] == d).sum() == round(0.1 * (M.y_train == d).sum())
    assert len(np.concatenate([np.r_[t.train, t.val] for t in TASKS])) == len(M.y_train)


def test_validation_split_does_not_depend_on_run_seed():
    a = data.split_mnist(M)
    assert all(np.array_equal(x.val, y.val) for x, y in zip(a, TASKS))


def test_heads_select_the_right_outputs_and_targets():
    logits = torch.arange(20.0).reshape(2, 10)
    y = torch.tensor([3, 8])
    seen = torch.zeros(10, dtype=torch.bool)
    seen[:4] = True
    lg, tg = learner.head(logits, y, "task", seen)
    assert lg.tolist() == [[2.0, 3.0], [18.0, 19.0]] and tg.tolist() == [1, 0]
    lg, tg = learner.head(logits[:, :2], y, "domain", seen)
    assert tg.tolist() == [1, 0]
    lg, tg = learner.head(logits, y, "class", seen)
    assert (lg[:, 4:] < -1e8).all() and tg.tolist() == [3, 8]


def test_summary_metrics_on_a_known_matrix():
    R = np.array([[1.0, np.nan, np.nan], [0.6, 0.9, np.nan], [0.5, 0.7, 0.8]])
    s = learner.summarise(R)
    assert s["final_avg_acc"] == pytest.approx((0.5 + 0.7 + 0.8) / 3)
    assert s["forgetting"] == pytest.approx(((1.0 - 0.5) + (0.9 - 0.7)) / 2)
    assert s["bwt"] == pytest.approx(((0.5 - 1.0) + (0.7 - 0.9)) / 2)
    assert s["acc_curve"] == pytest.approx([1.0, 0.75, 2.0 / 3])


def test_buffer_is_class_balanced():
    buf = learner.Buffer(3, np.random.default_rng(0))
    buf.add(TASKS[0].train, M.y_train)
    labels = M.y_train[np.array(buf.rows)]
    assert sorted(labels.tolist()) == [0, 0, 0, 1, 1, 1] and buf.nbytes() == 6 * 784
    assert set(buf.rows) <= set(TASKS[0].train)


def test_expected_fisher_is_nonnegative_and_shaped_like_parameters():
    model = learner.MLP(10, 16)
    x = torch.rand(50, 784)
    y = torch.randint(0, 2, (50,))
    seen = torch.zeros(10, dtype=torch.bool)
    seen[:2] = True
    F = learner.expected_fisher(model, x, y, "class", seen, 20, torch.Generator().manual_seed(0))
    assert [f.shape for f in F] == [p.shape for p in model.parameters()]
    assert all((f >= 0).all() for f in F) and sum(f.sum() for f in F) > 0


@pytest.mark.parametrize("scenario", ["task", "domain", "class"])
@pytest.mark.parametrize("method,kw", [("naive", {}), ("joint", {}), ("ewc", {"ewc_lambda": 100.0}),
                                       ("si", {"si_c": 1.0}), ("replay", {"buffer_per_class": 5})])
def test_every_method_runs_in_every_scenario(scenario, method, kw):
    r = learner.run(RunConfig(scenario, method, 0, epochs=1, batch=32, hidden=16, fisher_samples=20, threads=1, **kw), M, TASKS)
    R = np.array(r["R"])
    assert 0 <= r["final_avg_acc"] <= 1 and np.isfinite(R[-1]).all()
    if method != "joint":
        assert np.isfinite(R).all() and R.shape == (5, 5)  # every task is evaluated after every task


def test_same_seed_is_bitwise_reproducible_and_seeds_differ():
    cfg = dict(scenario="class", method="replay", epochs=1, batch=32, hidden=16, buffer_per_class=5, threads=1)
    a = learner.run(RunConfig(seed=3, **cfg), M, TASKS)["R"]
    b = learner.run(RunConfig(seed=3, **cfg), M, TASKS)["R"]
    c = learner.run(RunConfig(seed=4, **cfg), M, TASKS)["R"]
    assert a == b and a != c


def test_validation_mode_never_reads_test_rows(monkeypatch):
    """Tuning runs evaluate on validation rows only: poison the test labels and check nothing changes."""
    cfg = RunConfig("class", "ewc", 0, epochs=1, batch=32, hidden=16, ewc_lambda=10.0, fisher_samples=20, threads=1, evaluate="val")
    clean = learner.run(cfg, M, TASKS)["R"]
    poisoned = data.Mnist(M.x_train, M.y_train, np.zeros_like(M.x_test), (M.y_test + 1) % 10)
    assert learner.run(cfg, poisoned, TASKS)["R"] == clean


def test_tuning_protocol_b_uses_only_the_first_two_tasks():
    r = learner.run(RunConfig("class", "naive", 0, epochs=1, batch=32, hidden=16, threads=1, evaluate="val", n_tasks=2), M, TASKS)
    assert np.array(r["R"]).shape == (2, 2)


def test_interval_and_verdicts():
    iv = analysis.interval([0.1, 0.12, 0.09, 0.11, 0.1])
    assert iv["boot_lo"] > 0 and iv["t_lo"] > 0 and analysis.verdict_positive(iv) == "supported"
    assert analysis.verdict_positive(analysis.interval([-0.1, -0.12, -0.09, -0.11, -0.1])) == "refuted"
    assert analysis.verdict_positive(analysis.interval([0.1, -0.1, 0.05, -0.05, 0.0])) == "inconclusive"
    assert analysis.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_kendall_tau_of_identical_and_reversed_rankings():
    assert analysis.kendall(["a", "b", "c"], ["a", "b", "c"]) == pytest.approx(1)
    assert analysis.kendall(["a", "b", "c"], ["c", "b", "a"]) == pytest.approx(-1)


def test_recorded_preregistration_hash_matches_when_frozen():
    import yaml
    from forgetgrid.cli import EXPERIMENT, prereg_hash

    meta = yaml.safe_load((EXPERIMENT / "metadata.yaml").read_text(encoding="utf-8"))
    if meta["preregistration"]["sha256"]:
        assert meta["preregistration"]["sha256"] == prereg_hash()


@pytest.mark.skipif(not (data.CACHE / data.FILES["train_images"][0]).is_file(), reason="MNIST not downloaded")
def test_cached_mnist_matches_published_md5():
    for name, digest in data.FILES.values():
        assert data.md5(data.CACHE / name) == digest


def test_every_planned_run_has_a_unique_file_name():
    """Regression test: run names once omitted the learning rate, so tuning runs overwrote each other."""
    import yaml
    from forgetgrid import grid

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
    jobs = []
    for prot, n in (("A", None), ("B", cfg["tuning_B_tasks"])):
        for sc in ("task", "domain", "class"):
            jobs += [grid.base(cfg, sc, "naive", 1000, lr=lr, evaluate="val", n_tasks=n) for lr in cfg["lr_grid"]]
            jobs += [grid.base(cfg, sc, "ewc", 1000, ewc_lambda=v, evaluate="val", n_tasks=n) for v in cfg["ewc_lambda_grid"]]
            jobs += [grid.base(cfg, sc, "si", 1000, si_c=v, evaluate="val", n_tasks=n) for v in cfg["si_c_grid"]]
    hp = {sc: {"lr": 1e-3, "ewc_lambda": 1.0, "si_c": 1.0} for sc in ("task", "domain", "class")}
    jobs += grid.method_grid(cfg, hp, cfg["seeds"] + cfg["robustness_seeds"])
    jobs += grid.method_grid(cfg, hp, cfg["seeds"], methods=cfg["ablation_methods"], order=cfg["shuffled_order"])
    jobs += grid.method_grid(cfg, hp, cfg["seeds"], methods=cfg["ablation_methods"], epochs=cfg["ablation_epochs"])
    names = [grid.name(j) for j in jobs]
    assert len(names) == len(set(names))
