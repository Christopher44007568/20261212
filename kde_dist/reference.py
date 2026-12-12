"""High-precision batch reference (stdlib ``decimal``, 50 significant digits).

Computes the same quantities as ``kde_dist.core.aggregate`` directly from a
raw, unordered batch of (point, weight) pairs -- duplicates and zero weights
included -- so tests can verify that the distributed/sharded pipeline matches
a single high-precision batch computation.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Iterable

_PRECISION = 50


def _dec(x: float) -> Decimal:
    return Decimal(str(float(x)))


def batch_reference(
    points: Iterable[float],
    weights: Iterable[float],
    queries: Iterable[float],
    bandwidth: float,
    active_threshold: float = 1e-15,
) -> dict:
    """Return reference log density / mass / gradient / active identities."""
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        pts = [_dec(p) for p in points]
        wts = [_dec(w) for w in weights]
        if len(pts) != len(wts):
            raise ValueError("points/weights length mismatch")
        h = _dec(bandwidth)
        log_h = h.ln()
        log_sqrt_2pi = (Decimal(2) * Decimal(str(math.pi))).ln() / 2
        total = sum(wts, Decimal(0))
        combined: dict[Decimal, Decimal] = {}
        for p, w in zip(pts, wts):
            if w == 0:
                continue
            combined[p] = combined.get(p, Decimal(0)) + w
        items = sorted(combined.items())
        out = {
            "total_mass": float(total),
            "normalized_mass": 1.0 if total > 0 else 0.0,
            "log_density": [],
            "bandwidth_gradient": [],
            "active_kernel_ids": [],
        }
        queries = list(queries)
        if not items or total == 0:
            n = len(queries)
            out["log_density"] = [float("-inf")] * n
            out["bandwidth_gradient"] = [0.0] * n
            out["active_kernel_ids"] = [()] * n
            return out
        log_total = total.ln()
        log_cut = _dec(active_threshold).ln()
        log_kernels = [(p, w.ln()) for p, w in items]
        for q in queries:
            qd = _dec(q)
            a = []
            ts = []
            for p, log_w in log_kernels:
                t = (qd - p) / h
                ts.append(t)
                a.append(log_w - t * t / 2 - log_h - log_sqrt_2pi)
            m = max(a)
            rel = [(ai - m).exp() for ai in a]
            norm = sum(rel, Decimal(0))
            out["log_density"].append(float(m + norm.ln() - log_total))
            grad = sum(
                (r / norm) * (t * t - 1) for r, t in zip(rel, ts) if r > 0
            )
            out["bandwidth_gradient"].append(float(grad))
            out["active_kernel_ids"].append(
                tuple(
                    float(p)
                    for (p, _), ai in zip(log_kernels, a)
                    if ai - m >= log_cut
                )
            )
        return out
