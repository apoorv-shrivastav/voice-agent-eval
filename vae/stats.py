"""Statistics for comparing voice-agent configurations on small samples."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy import stats


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (well-behaved near 0% and 100%)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cluster_bootstrap_ci(values: np.ndarray, clusters: np.ndarray, n_boot: int = 2000,
                         seed: int = 0) -> tuple[float, float]:
    """95% CI for a mean, resampling whole clusters (scenarios), since calls that
    share a scenario are not independent."""
    rng = np.random.default_rng(seed)
    groups: dict = defaultdict(list)
    for v, c in zip(values, clusters):
        groups[c].append(v)
    keys = list(groups)
    sums = np.array([np.sum(groups[k]) for k in keys], dtype=float)
    counts = np.array([len(groups[k]) for k in keys], dtype=float)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired comparison of two configs on the same calls (exact binomial McNemar).

    a, b: boolean arrays (resolved under config A / config B), aligned call by call.
    """
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else float(stats.binomtest(min(only_a, only_b), n, 0.5).pvalue)
    return {"only_a": only_a, "only_b": only_b, "diff": float(b.mean() - a.mean()), "p_value": p}


def paired_diff_ci(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, n_boot: int = 2000,
                   seed: int = 0) -> tuple[float, float]:
    """95% cluster-bootstrap CI for mean(b) - mean(a) on paired calls."""
    d = np.asarray(b, float) - np.asarray(a, float)
    return cluster_bootstrap_ci(d, clusters, n_boot, seed)


def pass_k(passed_by_item: dict[str, list[bool]]) -> dict:
    """pass^k: share of items that pass on every one of k tries (reliability).
    pass@k: share that pass on at least one (capability)."""
    items = [v for v in passed_by_item.values() if v]
    if not items:
        return {"k": 0, "pass_hat_k": 0.0, "pass_at_k": 0.0, "items": 0}
    k = min(len(v) for v in items)
    return {
        "k": k,
        "pass_hat_k": float(np.mean([all(v[:k]) for v in items])),
        "pass_at_k": float(np.mean([any(v[:k]) for v in items])),
        "items": len(items),
    }


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """Agreement between two raters beyond chance (1 = perfect, 0 = chance)."""
    a_, b_ = np.asarray(a, bool), np.asarray(b, bool)
    if len(a_) == 0:
        return float("nan")
    po = float((a_ == b_).mean())
    pe = float(a_.mean() * b_.mean() + (1 - a_.mean()) * (1 - b_.mean()))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def n_per_arm(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Calls needed per arm to detect a change in resolution rate from p1 to p2
    (two-sided two-proportion z-test)."""
    if p1 == p2:
        return 0
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p1 + p2) / 2
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / (p1 - p2) ** 2)
