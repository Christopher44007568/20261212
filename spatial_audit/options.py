"""Configuration for a spatial audit run."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AuditOptions:
    """Options that do not change the source adjacency identity.

    The default convention treats a record without an explicit orientation as
    one physical grid pair. A lone pair contributes both matrix directions.
    A batch with explicit directed records, or two different reverse weights,
    preserves those directed entries exactly.
    """

    alpha: float = 0.05
    significance_method: str = "auto"
    boundary_scope: str = "auto"
    include_boundary_edges: bool = False
    include_weight_entries: bool = False
    strict: bool = False
    seed: int = 20261212
    exact_permutation_limit: int = 8

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if self.significance_method not in {"auto", "analytic", "exact_permutation"}:
            raise ValueError(
                "significance_method must be 'auto', 'analytic', or 'exact_permutation'"
            )
        if self.boundary_scope not in {"auto", "declared", "outer_perimeter", "all"}:
            raise ValueError("boundary_scope is not supported")


def coerce_options(options: AuditOptions | None = None, **overrides: object) -> AuditOptions:
    if options is None:
        return AuditOptions(**overrides)  # type: ignore[arg-type]
    if not overrides:
        return options
    values = {
        key: getattr(options, key)
        for key in AuditOptions.__dataclass_fields__
        if key not in overrides
    }
    values.update(overrides)
    return AuditOptions(**values)  # type: ignore[arg-type]
