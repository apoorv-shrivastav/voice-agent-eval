import math

import numpy as np

from vae import stats


def test_wilson_interval():
    lo, hi = stats.wilson_ci(8, 10)
    assert math.isclose(lo, 0.4902, abs_tol=1e-3) and math.isclose(hi, 0.9433, abs_tol=1e-3)
    assert stats.wilson_ci(0, 0) == (0.0, 0.0)


def test_mcnemar_counts_discordant_pairs():
    a = np.array([1, 1, 0, 0, 1, 0], bool)
    b = np.array([1, 1, 1, 1, 1, 0], bool)
    m = stats.mcnemar_exact(a, b)
    assert (m["only_a"], m["only_b"]) == (0, 2)
    assert math.isclose(m["p_value"], 0.5)


def test_kappa():
    assert stats.cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert stats.cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0


def test_pass_k():
    r = stats.pass_k({"a": [True, True], "b": [True, False], "c": [False, False]})
    assert r["k"] == 2 and math.isclose(r["pass_hat_k"], 1 / 3) and math.isclose(r["pass_at_k"], 2 / 3)


def test_sample_size():
    n = stats.n_per_arm(0.80, 0.85)
    assert 880 <= n <= 920          # textbook value ~903 per arm


def test_cluster_bootstrap_contains_mean():
    rng = np.random.default_rng(0)
    vals = rng.random(200) < 0.7
    clusters = np.repeat(np.arange(40), 5)
    lo, hi = stats.cluster_bootstrap_ci(vals.astype(float), clusters)
    assert lo < vals.mean() < hi
