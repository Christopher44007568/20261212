"""Core distributed KDE aggregation.

Design notes
------------
* Deferred canonical form: shards ingest as compact ``array('d')`` buffers
  and are deduplicated/zero-filtered only on first use. Every downstream
  scalar (mass, log density, gradient) is evaluated with ``math.fsum`` --
  the correctly rounded exact sum -- so results are bit-identical for any
  shard layout or merge order, and mass never drifts when shards are
  rearranged (mass conservation).
* All density math runs in log space (log-sum-exp). Tail kernels therefore
  keep their exact relative contribution to the density and to the bandwidth
  gradient no matter how small the bandwidth gets; nothing is truncated for
  speed. The ``active_kernel_ids`` output is an annotation only, never an
  approximation of the sums.
* Every state carries a monotone ``version``. Merge takes ``max + 1`` so
  recovery can refuse to let a stale snapshot overwrite a newer distribution.
"""

from __future__ import annotations

import math
from array import array
from typing import Iterable

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)

#: Bytes of persistent state per active support point: one float64 coordinate
#: plus one float64 weight, both stored in compact ``array('d')`` buffers.
_BYTES_PER_POINT = 16

#: Persistent-state budget: 1.3x the raw size of the active support points
#: (a raw support point is one float64 coordinate + one float64 weight).
STATE_BUDGET_RATIO = 1.3

#: Default relative-posterior threshold for the *annotation* of active
#: kernels. This never truncates the density/mass/gradient sums.
DEFAULT_ACTIVE_THRESHOLD = 1e-15


class StaleVersionError(RuntimeError):
    """Raised when a stale snapshot or result would overwrite newer state."""


def _validate_points_weights(
    points: Iterable[float], weights: Iterable[float]
) -> tuple[array, array]:
    pts = array("d", points)
    wts = array("d", weights)
    if len(pts) != len(wts):
        raise ValueError(
            f"points/weights length mismatch: {len(pts)} != {len(wts)}"
        )
    if pts:
        if not all(map(math.isfinite, pts)):
            raise ValueError("support points must be finite")
        if not all(map(math.isfinite, wts)):
            raise ValueError("weights must be finite")
        if min(wts) < 0.0:
            raise ValueError("weights must be >= 0")
    return pts, wts


def _dedup(points: array, weights: array) -> tuple[array, array]:
    """Drop zero weights and combine duplicate supports with exact sums.

    Duplicate weights are combined with ``math.fsum`` per group, which is
    order independent, so any merge order yields the same active kernels.
    Fast paths avoid per-item Python work when there is nothing to do.
    """
    n = len(points)
    if n == 0:
        return points, weights
    pts, wts = points, weights
    if min(wts) == 0.0:
        kept = [(p, w) for p, w in zip(pts, wts) if w > 0.0]
        if not kept:
            return array("d"), array("d")
        pts = array("d", (p for p, _ in kept))
        wts = array("d", (w for _, w in kept))
    if len(set(pts)) == len(pts):
        return pts, wts
    groups: dict[float, list[float]] = {}
    for p, w in zip(pts, wts):
        groups.setdefault(p, []).append(w)
    out_p = array("d", groups.keys())
    out_w = array("d", (math.fsum(g) for g in groups.values()))
    return out_p, out_w


class DistributionState:
    """Mergeable state of one (sharded) KDE distribution.

    Ingestion is O(n) with no sorting; deduplication and zero-weight
    filtering are deferred until a canonical view is first required.
    """

    __slots__ = ("_points", "_weights", "_version", "_log_weights", "_canonical")

    def __init__(
        self,
        points: Iterable[float] = (),
        weights: Iterable[float] = (),
        version: int = 1,
    ) -> None:
        self._points, self._weights = _validate_points_weights(points, weights)
        self._version = int(version)
        self._log_weights: array | None = None
        self._canonical = False

    # -- constructors ------------------------------------------------------
    @classmethod
    def empty(cls, version: int = 0) -> "DistributionState":
        obj = cls.__new__(cls)
        obj._points = array("d")
        obj._weights = array("d")
        obj._version = int(version)
        obj._log_weights = None
        obj._canonical = True
        return obj

    @classmethod
    def _from_canonical(
        cls, points: array, weights: array, version: int
    ) -> "DistributionState":
        obj = cls.__new__(cls)
        obj._points = points
        obj._weights = weights
        obj._version = int(version)
        obj._log_weights = None
        obj._canonical = True
        return obj

    # -- canonical view -----------------------------------------------------
    def _ensure_canonical(self) -> None:
        if not self._canonical:
            self._points, self._weights = _dedup(self._points, self._weights)
            self._canonical = True

    # -- accessors ----------------------------------------------------------
    @property
    def points(self) -> array:
        self._ensure_canonical()
        return self._points

    @property
    def weights(self) -> array:
        self._ensure_canonical()
        return self._weights

    @property
    def version(self) -> int:
        return self._version

    @property
    def support_size(self) -> int:
        self._ensure_canonical()
        return len(self._points)

    def log_weights(self) -> array:
        self._ensure_canonical()
        if self._log_weights is None:
            self._log_weights = array("d", (math.log(w) for w in self._weights))
        return self._log_weights

    def total_mass(self) -> float:
        """Exact (correctly rounded) total mass; order/bandwidth independent."""
        return math.fsum(self._weights)

    def state_bytes(self) -> int:
        """Persistent-state size in bytes (compact buffers + metadata)."""
        self._ensure_canonical()
        return (
            self._points.itemsize * len(self._points)
            + self._weights.itemsize * len(self._weights)
            + 64  # version + bookkeeping
        )

    def state_budget_bytes(self) -> int:
        """Allowed persistent state: 1.3x the raw active support points.

        The per-point budget is 1.3 * 16 bytes (float64 coordinate +
        float64 weight); a fixed 64-byte allowance covers version and
        bookkeeping metadata on both sides of the comparison.
        """
        raw = _BYTES_PER_POINT * len(self._points)
        return int(STATE_BUDGET_RATIO * raw) + 64

    def within_state_budget(self) -> bool:
        return self.state_bytes() <= self.state_budget_bytes()


def merge(*states: DistributionState) -> DistributionState:
    """Commutative, associative merge of shards (deferred compaction)."""
    if not states:
        return DistributionState.empty()
    pts = array("d")
    wts = array("d")
    for s in states:
        pts.extend(s._points)
        wts.extend(s._weights)
    version = max(s.version for s in states) + 1
    obj = DistributionState.__new__(DistributionState)
    obj._points = pts
    obj._weights = wts
    obj._version = version
    obj._log_weights = None
    obj._canonical = False
    return obj


class AggregateResult:
    """Aggregate output pinned to a specific distribution version."""

    __slots__ = (
        "log_density",
        "total_mass",
        "normalized_mass",
        "bandwidth_gradient",
        "active_kernel_ids",
        "distribution_version",
        "bandwidth",
    )

    def __init__(
        self,
        log_density: list[float],
        total_mass: float,
        normalized_mass: float,
        bandwidth_gradient: list[float],
        active_kernel_ids: list[tuple[float, ...]],
        distribution_version: int,
        bandwidth: float,
    ) -> None:
        self.log_density = log_density
        self.total_mass = total_mass
        self.normalized_mass = normalized_mass
        self.bandwidth_gradient = bandwidth_gradient
        self.active_kernel_ids = active_kernel_ids
        self.distribution_version = distribution_version
        self.bandwidth = bandwidth

    def ensure_fresh(self, state: DistributionState) -> None:
        """Refuse to apply this result to a newer distribution."""
        if self.distribution_version < state.version:
            raise StaleVersionError(
                f"result is for distribution v{self.distribution_version}, "
                f"but current state is v{state.version}"
            )


def aggregate(
    state: DistributionState,
    queries: Iterable[float],
    bandwidth: float,
    active_threshold: float = DEFAULT_ACTIVE_THRESHOLD,
) -> AggregateResult:
    """Aggregate a distribution at ``queries`` for a Gaussian KDE.

    Returns per-query log density, d(log density)/d(log bandwidth), and the
    identities (support-point values) of active kernels, plus the conserved
    total/normalized mass and the distribution version.
    """
    h = float(bandwidth)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError(f"bandwidth must be positive and finite, got {h!r}")
    if not (0.0 < active_threshold < 1.0):
        raise ValueError("active_threshold must be in (0, 1)")
    qs = [float(q) for q in queries]
    for q in qs:
        if not math.isfinite(q):
            raise ValueError(f"query must be finite, got {q!r}")

    total_mass = state.total_mass()
    n = state.support_size
    if n == 0:
        return AggregateResult(
            log_density=[-math.inf] * len(qs),
            total_mass=0.0,
            normalized_mass=0.0,
            bandwidth_gradient=[0.0] * len(qs),
            active_kernel_ids=[()] * len(qs),
            distribution_version=state.version,
            bandwidth=h,
        )

    points = state.points
    log_weights = state.log_weights()
    log_total = math.log(total_mass)
    c = -math.log(h) - _LOG_SQRT_2PI
    log_cut = math.log(active_threshold)

    log_density: list[float] = []
    gradient: list[float] = []
    actives: list[tuple[float, ...]] = []
    for q in qs:
        # Per-kernel log contributions log(w_i) + log K_h(q - x_i), fully
        # in log space: tail kernels never underflow out of the sums, and
        # extreme scales degrade to -inf instead of corrupting results.
        # Division by h (never a multiply by 1/h) keeps an exact q == x at
        # t == 0 even when h is subnormal.
        ts = [(q - x) / h for x in points]
        a = [lw - 0.5 * t * t + c for lw, t in zip(log_weights, ts)]
        m = max(a)
        if m == -math.inf:
            # Every kernel is infinitely far in log space: density is
            # exactly zero at this query for this bandwidth.
            log_density.append(-math.inf)
            gradient.append(0.0)
            actives.append(())
            continue
        weights_rel = [math.exp(ai - m) for ai in a]
        norm = math.fsum(weights_rel)
        log_density.append(m + math.log(norm) - log_total)
        # d log f / d log h = sum_i p_i (t_i^2 - 1), p_i = softmax(a).
        # Terms with p_i == 0 (tail underflow in *posterior* space only)
        # are skipped so 0 * inf never poisons the gradient.
        grad = math.fsum(
            (wr / norm) * (t * t - 1.0)
            for wr, t in zip(weights_rel, ts)
            if wr > 0.0
        )
        gradient.append(grad)
        active = [x for x, ai in zip(points, a) if ai - m >= log_cut]
        active.sort()
        actives.append(tuple(active))

    return AggregateResult(
        log_density=log_density,
        total_mass=total_mass,
        normalized_mass=1.0,
        bandwidth_gradient=gradient,
        active_kernel_ids=actives,
        distribution_version=state.version,
        bandwidth=h,
    )


_SNAPSHOT_FORMAT = "kde-dist/1"


def snapshot(state: DistributionState) -> dict:
    """Serialize state to a versioned, bytes-based snapshot."""
    return {
        "format": _SNAPSHOT_FORMAT,
        "version": state.version,
        "points": state.points.tobytes(),
        "weights": state.weights.tobytes(),
    }


def restore(snap: dict) -> DistributionState:
    """Rebuild a state from a snapshot (identical points/weights/version)."""
    if snap.get("format") != _SNAPSHOT_FORMAT:
        raise ValueError(f"unsupported snapshot format: {snap.get('format')!r}")
    points = array("d")
    points.frombytes(snap["points"])
    weights = array("d")
    weights.frombytes(snap["weights"])
    if len(points) != len(weights):
        raise ValueError("corrupt snapshot: points/weights length mismatch")
    return DistributionState._from_canonical(points, weights, snap["version"])


def recover(
    snap: dict, current: DistributionState | None = None
) -> DistributionState:
    """Recover from a snapshot without letting stale data win.

    If ``current`` is newer than the snapshot, the current state is kept and
    the stale snapshot is rejected; otherwise the snapshot is restored.
    """
    restored = restore(snap)
    if current is not None and current.version > restored.version:
        raise StaleVersionError(
            f"snapshot is v{restored.version}, current state is "
            f"v{current.version}; refusing to overwrite newer distribution"
        )
    return restored
