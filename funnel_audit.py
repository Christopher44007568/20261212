"""Streaming funnel audit for institution reporting rates."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, getcontext, localcontext
from typing import Any


@dataclass(frozen=True)
class InstitutionReport:
    """One exact institution numerator and denominator pair."""

    org_id: Any
    numerator: int
    denominator: int
    org_name: str | None = None


@dataclass(frozen=True)
class InstitutionAudit:
    """Audit result for one institution."""

    org_id: Any
    org_name: str | None
    numerator: int
    denominator: int
    rate: Decimal | None
    lower_bound: Decimal | None
    upper_bound: Decimal | None
    direction: str
    is_anomaly: bool


@dataclass(frozen=True)
class FunnelAuditResult:
    """All institution results plus the pooled reference used for direction."""

    institutions: tuple[InstitutionAudit, ...]
    pooled_rate: Decimal | None
    total_numerator: int
    total_denominator: int
    anomalies: tuple[InstitutionAudit, ...]


# Two-sided 95% is the default precision band. Constants retain high-precision
# normal quantiles so callers do not depend on binary floating-point input.
DEFAULT_Z_SCORE = Decimal("1.9599639845400542355284469075446301480766034193")

_Z_SCORES = {
    Decimal("0.90"): Decimal("1.6448536269514722628988548408699749747086321321397"),
    Decimal("0.95"): DEFAULT_Z_SCORE,
    Decimal("0.99"): Decimal("2.5758293035489007620686475583191982272665698747079"),
    Decimal("0.998"): Decimal("3.0902323061678132335455854226574022508206770902333"),
    Decimal("0.999"): Decimal("3.2905267314919254317151843330045275285951767167436"),
}


def _decimal_z_score(confidence: Decimal | float | str | int) -> Decimal:
    value = Decimal(str(confidence))
    if not Decimal(0) < value < Decimal(1):
        raise ValueError("confidence must be between 0 and 1")
    try:
        return _Z_SCORES[value]
    except KeyError as error:
        raise ValueError("unsupported confidence level") from error


def _funnel_wilson_limits(
    pooled_rate: Decimal,
    denominator: Decimal,
    z_squared: Decimal,
) -> tuple[Decimal, Decimal]:
    """Invert the Wilson score interval around the pooled reference rate."""

    one = Decimal(1)
    common = z_squared / (2 * denominator)
    width = z_squared.sqrt() * (
        pooled_rate * (one - pooled_rate) / denominator
        + z_squared / (4 * denominator * denominator)
    ).sqrt()
    denominator_factor = one + z_squared / denominator
    lower = (pooled_rate + common - width) / denominator_factor
    upper = (pooled_rate + common + width) / denominator_factor
    return max(Decimal(0), lower), min(one, upper)


def _identity_sort_key(org_id: Any) -> tuple[Any, ...]:
    if isinstance(org_id, bool):
        return (0, int(org_id), "")
    if isinstance(org_id, int):
        return (0, org_id, 0)
    if isinstance(org_id, str):
        return (1, 0, org_id)
    return (2, type(org_id).__name__, repr(org_id))


def audit_reports(
    reports: Iterable[InstitutionReport | Mapping[str, Any] | tuple[Any, int, int]],
    confidence: Decimal | float | str | int = Decimal("0.95"),
) -> FunnelAuditResult:
    """Audit a complete batch and ignore repeated exact report rows."""

    aggregator = FunnelAudit()
    seen_reports: set[tuple[Any, int, int]] = set()
    for report in reports:
        if isinstance(report, InstitutionReport):
            org_id = report.org_id
            numerator = report.numerator
            denominator = report.denominator
            org_name = report.org_name
        elif isinstance(report, Mapping):
            org_id = report["org_id"]
            numerator = report["numerator"]
            denominator = report["denominator"]
            org_name = report.get("org_name")
        else:
            org_id, numerator, denominator = report
            org_name = None

        report_key = (org_id, numerator, denominator)
        if report_key in seen_reports:
            continue
        seen_reports.add(report_key)
        aggregator.add_report(org_id, numerator, denominator, org_name)
    return aggregator.audit(confidence)


class FunnelAudit:
    """Exact integer aggregator suitable for streaming and shard merging."""

    __slots__ = ("_counts", "_names")

    def __init__(self) -> None:
        self._counts: dict[Any, list[int]] = {}
        self._names: dict[Any, str | None] = {}

    def add_event(
        self,
        org_id: Any,
        reported: bool,
        org_name: str | None = None,
    ) -> None:
        """Add one eligible event. ``reported`` supplies the numerator."""

        if not isinstance(reported, bool):
            raise TypeError("reported must be a boolean")
        reported_int = 1 if reported else 0
        self._register_identity(org_id, org_name)
        count = self._counts[org_id]
        count[0] += reported_int
        count[1] += 1

    def add_events(
        self,
        events: Iterable[Mapping[str, Any] | tuple[Any, bool]],
        org_name: str | None = None,
    ) -> None:
        """Add many events while keeping per-institution integer state only."""

        for event in events:
            if isinstance(event, Mapping):
                self.add_event(
                    event["org_id"],
                    bool(event["reported"]),
                    event.get("org_name", org_name),
                )
            else:
                event_org_id, reported = event
                self.add_event(event_org_id, reported, org_name)

    def add_report(
        self,
        org_id: Any,
        numerator: int,
        denominator: int,
        org_name: str | None = None,
    ) -> None:
        """Merge an already counted exact report into the institution state."""

        if not isinstance(numerator, int) or isinstance(numerator, bool):
            raise TypeError("numerator must be an integer")
        if not isinstance(denominator, int) or isinstance(denominator, bool):
            raise TypeError("denominator must be an integer")
        if numerator < 0:
            raise ValueError("numerator must be non-negative")
        if denominator < 0:
            raise ValueError("denominator must be non-negative")
        if numerator > denominator:
            raise ValueError("numerator cannot exceed denominator")

        self._register_identity(org_id, org_name)
        count = self._counts[org_id]
        count[0] += numerator
        count[1] += denominator

    def merge(self, other: "FunnelAudit") -> "FunnelAudit":
        """Merge disjoint shard states.

        Shard producers own exactly-once delivery. Retaining shard history here
        would make state grow with the number of shards, while the audit state
        remains bounded by the number of institutions.
        """

        for org_id, (numerator, denominator) in other._counts.items():
            self.add_report(
                org_id,
                numerator,
                denominator,
                other._names.get(org_id),
            )
        return self

    @property
    def institution_count(self) -> int:
        return len(self._counts)

    def audit(
        self,
        confidence: Decimal | float | str | int = Decimal("0.95"),
    ) -> FunnelAuditResult:
        z = _decimal_z_score(confidence)
        total_numerator = sum(numerator for numerator, _ in self._counts.values())
        total_denominator = sum(
            denominator for _, denominator in self._counts.values()
        )
        results: list[InstitutionAudit] = []

        precision = max(
            getcontext().prec,
            200,
            total_denominator.bit_length() + 20,
            70,
        )
        with localcontext() as decimal_context:
            decimal_context.prec = precision
            z_decimal = Decimal(z)
            pooled_rate = (
                Decimal(total_numerator) / Decimal(total_denominator)
                if total_denominator
                else None
            )
            z_squared = z_decimal**2

            ordered_org_ids = sorted(self._counts, key=_identity_sort_key)
            for org_id in ordered_org_ids:
                numerator, denominator = self._counts[org_id]
                if denominator == 0:
                    rate = None
                    lower_bound = None
                    upper_bound = None
                    direction = "indeterminate"
                    is_anomaly = False
                else:
                    rate = Decimal(numerator) / Decimal(denominator)
                    lower_bound, upper_bound = _funnel_wilson_limits(
                        pooled_rate,
                        Decimal(denominator),
                        z_squared,
                    )
                    if rate > upper_bound:
                        direction = "high"
                    elif rate < lower_bound:
                        direction = "low"
                    else:
                        direction = "within"
                    is_anomaly = direction in {"high", "low"}

                results.append(
                    InstitutionAudit(
                        org_id=org_id,
                        org_name=self._names.get(org_id),
                        numerator=numerator,
                        denominator=denominator,
                        rate=rate,
                        lower_bound=lower_bound,
                        upper_bound=upper_bound,
                        direction=direction,
                        is_anomaly=is_anomaly,
                    )
                )

        anomalies = tuple(result for result in results if result.is_anomaly)
        return FunnelAuditResult(
            institutions=tuple(results),
            pooled_rate=pooled_rate,
            total_numerator=total_numerator,
            total_denominator=total_denominator,
            anomalies=anomalies,
        )

    def _register_identity(self, org_id: Any, org_name: str | None) -> None:
        if org_id is None:
            raise ValueError("org_id is required")
        if org_id not in self._counts:
            self._counts[org_id] = [0, 0]
            self._names[org_id] = org_name
        elif org_name is not None and self._names[org_id] is None:
            self._names[org_id] = org_name

