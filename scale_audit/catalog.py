"""Versioned item identities and reverse-score transformation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Iterable, Mapping
from typing import Any

from .errors import ItemDefinitionError, ItemVersionConflictError

REVERSE_TRANSFORM = "min_plus_max_minus_raw"


@dataclass(frozen=True, slots=True)
class ItemIdentity:
    """Stable identity and scoring meaning for one scale item.

    Two items with the same ``item_id`` but a different version, reverse flag,
    scale range, or transform are different audit identities.  Comparing only
    their numeric coefficients would hide that kind of recovery mismatch.
    """

    item_id: str
    version: str
    reverse: bool
    scale_min: float | int | None = None
    scale_max: float | int | None = None
    transform: str = REVERSE_TRANSFORM

    @property
    def identity_key(self) -> tuple[Any, ...]:
        return (
            self.item_id,
            self.version,
            self.reverse,
            self.scale_min,
            self.scale_max,
            self.transform,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "version": self.version,
            "reverse": self.reverse,
            "scale_min": self.scale_min,
            "scale_max": self.scale_max,
            "transform": self.transform,
        }


def _text(value: Any, field: str) -> str:
    if value is None:
        raise ItemDefinitionError(f"item {field} is required")
    if isinstance(value, bool):
        raise ItemDefinitionError(f"item {field} must be a string or number")
    text = str(value).strip()
    if not text:
        raise ItemDefinitionError(f"item {field} must not be empty")
    return text


def _number(value: Any) -> float | int | None:
    if value is None or isinstance(value, bool):
        return None if value is None else None
    if isinstance(value, (int, float)):
        number = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError as exc:
            raise ItemDefinitionError(f"invalid scale bound {value!r}") from exc
    else:
        return None
    if isinstance(number, float) and not math.isfinite(number):
        raise ItemDefinitionError("scale bounds must be finite")
    if isinstance(number, float) and number.is_integer():
        return int(number)
    return number


def _reverse_set(reverse_item_ids: Any) -> set[str]:
    if not reverse_item_ids:
        return set()
    if isinstance(reverse_item_ids, Mapping):
        return {str(key) for key, value in reverse_item_ids.items() if value}
    if isinstance(reverse_item_ids, (str, bytes)):
        return {str(reverse_item_ids)}
    if isinstance(reverse_item_ids, Iterable):
        return {str(item_id) for item_id in reverse_item_ids}
    raise ItemDefinitionError("reverse_item_ids must be an iterable of item ids")


def _first_present(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def normalize_item_specs(
    items: Any,
    *,
    reverse_item_ids: Any = None,
    scale_min: Any = None,
    scale_max: Any = None,
    default_version: str = "default",
) -> tuple[ItemIdentity, ...]:
    """Normalize strings, mappings, and :class:`ItemIdentity` objects.

    The returned tuple preserves catalog order.  A reverse item without an
    explicit range uses the conventional five-point range ``1..5``.  A global
    range supplied by the caller applies to every item.
    """

    forced_reverse = _reverse_set(reverse_item_ids)
    global_min = _number(scale_min)
    global_max = _number(scale_max)
    if global_min is not None and global_max is not None and global_min >= global_max:
        raise ItemDefinitionError("global scale_min must be smaller than scale_max")

    if items is None:
        entries: list[tuple[str | None, Any]] = []
    elif isinstance(items, Mapping):
        entries = [(str(key), value) for key, value in items.items()]
    elif isinstance(items, (str, bytes)):
        entries = [(None, items)]
    else:
        try:
            entries = [(None, value) for value in list(items)]
        except TypeError as exc:
            raise ItemDefinitionError("items must be a list, tuple, or mapping") from exc

    specs: list[ItemIdentity] = []
    by_id: dict[str, ItemIdentity] = {}

    def add_spec(
        item_id: str,
        *,
        version: Any = default_version,
        reverse: Any = False,
        minimum: Any = None,
        maximum: Any = None,
        transform: Any = REVERSE_TRANSFORM,
    ) -> None:
        is_reverse = bool(reverse) or item_id in forced_reverse
        minimum_number = _number(minimum) if minimum is not None else global_min
        maximum_number = _number(maximum) if maximum is not None else global_max

        if is_reverse:
            if minimum_number is None:
                minimum_number = 1
            if maximum_number is None:
                maximum_number = 5
            if minimum_number >= maximum_number:
                raise ItemDefinitionError(
                    f"reverse item {item_id!r} requires a non-empty scale range"
                )
            transform_text = str(transform or REVERSE_TRANSFORM)
        else:
            transform_text = str(transform or REVERSE_TRANSFORM)

        spec = ItemIdentity(
            item_id=item_id,
            version=_text(version, "version"),
            reverse=is_reverse,
            scale_min=minimum_number,
            scale_max=maximum_number,
            transform=transform_text,
        )
        existing = by_id.get(item_id)
        if existing is not None:
            if existing.identity_key != spec.identity_key:
                raise ItemVersionConflictError(
                    f"item {item_id!r} identity changed from "
                    f"{existing.to_dict()} to {spec.to_dict()}"
                )
            return
        by_id[item_id] = spec
        specs.append(spec)

    for fallback_id, raw in entries:
        if isinstance(raw, ItemIdentity):
            add_spec(
                raw.item_id,
                version=raw.version,
                reverse=raw.reverse,
                minimum=raw.scale_min,
                maximum=raw.scale_max,
                transform=raw.transform,
            )
        elif isinstance(raw, str):
            add_spec(raw)
        elif isinstance(raw, bool):
            if fallback_id is None:
                raise ItemDefinitionError("item entries must not be bare booleans")
            add_spec(fallback_id, reverse=raw)
        elif isinstance(raw, Mapping):
            explicit_id = (
                raw.get("item_id")
                or raw.get("itemId")
                or raw.get("id")
                or raw.get("name")
            )
            item_id = _text(explicit_id if explicit_id is not None else fallback_id, "item_id")
            version = raw.get("version")
            if version is None:
                version = (
                    raw.get("item_version")
                    or raw.get("itemVersion")
                    or raw.get("schema_version")
                    or raw.get("revision")
                    or default_version
                )
            reverse_value = raw.get("reverse")
            if reverse_value is None:
                reverse_value = raw.get("is_reverse")
            if reverse_value is None:
                reverse_value = raw.get("reversed", False)
            minimum = _first_present(
                raw,
                ("scale_min", "minimum_score", "min_score", "minimum", "low"),
            )
            maximum = _first_present(
                raw,
                ("scale_max", "maximum_score", "max_score", "maximum", "high"),
            )
            transform = raw.get("transform") or raw.get("reverse_transform")
            add_spec(
                item_id,
                version=version,
                reverse=bool(reverse_value),
                minimum=minimum,
                maximum=maximum,
                transform=transform,
            )
        elif isinstance(raw, (list, tuple)) and len(raw) == 2:
            add_spec(str(raw[0]), version=raw[1])
        else:
            raise ItemDefinitionError(f"unsupported item specification: {raw!r}")

    # reverse_item_ids may introduce an item that was not listed in ``items``.
    for item_id in sorted(forced_reverse - set(by_id)):
        add_spec(item_id, reverse=True)

    return tuple(specs)


def reverse_score(spec: ItemIdentity, score: float | int) -> float | int:
    """Apply the stable reverse coding ``min + max - raw``."""

    if not spec.reverse:
        return score
    if spec.scale_min is None or spec.scale_max is None:
        raise ItemDefinitionError(f"reverse item {spec.item_id!r} has no scale range")
    return spec.scale_min + spec.scale_max - score
