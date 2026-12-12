"""Immutable result models with stable identities and exact heights."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import struct
from typing import Any, Iterable, Mapping


SCHEMA_VERSION = "stable-hac/1.0"


def canonical_json(value: Any) -> str:
    """Return a deterministic JSON representation used in identity hashes."""
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def digest_text(parts: Iterable[str]) -> str:
    hasher = hashlib.sha256()
    for part in parts:
        data = part.encode("utf-8")
        hasher.update(len(data).to_bytes(8, "little"))
        hasher.update(data)
    return hasher.hexdigest()


def height_bits(height: float) -> str:
    """Exact IEEE-754 bit pattern, with ``-0.0`` canonicalized to ``0.0``."""
    if height == 0.0:
        height = 0.0
    return struct.pack("<d", height).hex()


def height_identity(height: float) -> str:
    return height_bits(height)


def cluster_identity(member_keys: Iterable[str]) -> str:
    return "c_" + digest_text(member_keys)[:20]


@dataclass(frozen=True, slots=True)
class Leaf:
    """One active leaf in canonical order."""

    index: int
    leaf_id: Any
    key: str

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "id": self.leaf_id, "key": self.key}


@dataclass(frozen=True, slots=True)
class Merge:
    """One binary merge produced by the canonical edge order."""

    step: int
    height: float
    cluster_id: str
    left_id: str
    right_id: str
    members: tuple[Any, ...]
    member_keys: tuple[str, ...]
    edge_key: str
    edge_left: Any
    edge_right: Any
    tie_id: str = ""
    tie_rank: int = 0
    tie_size: int = 0

    @property
    def height_bits(self) -> str:
        return height_bits(self.height)

    @property
    def height_repr(self) -> str:
        return float(self.height).hex()

    @property
    def size(self) -> int:
        return len(self.members)

    def with_tie(self, tie_id: str, tie_rank: int, tie_size: int) -> "Merge":
        return Merge(
            step=self.step,
            height=self.height,
            cluster_id=self.cluster_id,
            left_id=self.left_id,
            right_id=self.right_id,
            members=self.members,
            member_keys=self.member_keys,
            edge_key=self.edge_key,
            edge_left=self.edge_left,
            edge_right=self.edge_right,
            tie_id=tie_id,
            tie_rank=tie_rank,
            tie_size=tie_size,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "height": self.height,
            "height_repr": self.height_repr,
            "height_bits": self.height_bits,
            "cluster_id": self.cluster_id,
            "left_id": self.left_id,
            "right_id": self.right_id,
            "size": self.size,
            "members": list(self.members),
            "member_keys": list(self.member_keys),
            "edge": {
                "id": self.edge_key,
                "left": self.edge_left,
                "right": self.edge_right,
                "height": self.height,
                "height_bits": self.height_bits,
            },
            "tie_id": self.tie_id,
            "tie_rank": self.tie_rank,
            "tie_size": self.tie_size,
        }


@dataclass(frozen=True, slots=True)
class TieGroup:
    """All merges with exactly the same IEEE-754 height."""

    tie_id: str
    height: float
    merge_steps: tuple[int, ...]
    edge_keys: tuple[str, ...]

    @property
    def height_bits(self) -> str:
        return height_bits(self.height)

    @property
    def size(self) -> int:
        return len(self.merge_steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tie_id": self.tie_id,
            "height": self.height,
            "height_repr": float(self.height).hex(),
            "height_bits": self.height_bits,
            "size": self.size,
            "merge_steps": list(self.merge_steps),
            "edge_keys": list(self.edge_keys),
        }


@dataclass(frozen=True, slots=True)
class Hierarchy:
    """A complete, deterministic single-linkage hierarchy."""

    leaves: tuple[Leaf, ...]
    merges: tuple[Merge, ...]
    ties: tuple[TieGroup, ...]
    roots: tuple[str, ...]
    run_fingerprint: str
    stats: Mapping[str, Any] = field(default_factory=dict)
    linkage: str = "single"
    backend_stats: Mapping[str, Any] | None = field(default=None, compare=False, repr=False)

    @property
    def status(self) -> str:
        if not self.leaves:
            return "empty"
        if len(self.leaves) == 1:
            return "single"
        return "ok" if len(self.roots) == 1 else "disconnected"

    @property
    def root(self) -> str | None:
        return self.roots[0] if len(self.roots) == 1 else None

    def cluster_members(self) -> dict[str, tuple[Any, ...]]:
        result: dict[str, tuple[Any, ...]] = {
            cluster_identity((leaf.key,)): (leaf.leaf_id,)
            for leaf in self.leaves
        }
        for merge in self.merges:
            result[merge.cluster_id] = merge.members
        return result

    def cut(self, height: float) -> list[dict[str, Any]]:
        """Return stable clusters at a height threshold (inclusive)."""
        if not math.isfinite(height):
            raise ValueError("cut height must be finite")
        active: dict[str, list[Any]] = {
            cluster_identity((leaf.key,)): [leaf.leaf_id] for leaf in self.leaves
        }
        for merge in self.merges:
            if merge.height > height:
                break
            left = active.pop(merge.left_id, None)
            right = active.pop(merge.right_id, None)
            if left is None or right is None:
                raise AssertionError("merge references an inactive child")
            active[merge.cluster_id] = left + right
        result = [
            {
                "cluster_id": cluster_id,
                "members": tuple(members),
                "size": len(members),
                "height": height,
            }
            for cluster_id, members in active.items()
        ]
        result.sort(key=lambda item: canonical_json(item["members"][0]))
        return result

    def levels(self) -> list[dict[str, Any]]:
        """Return threshold partitions at every distinct merge height."""
        active: dict[str, list[Any]] = {
            cluster_identity((leaf.key,)): [leaf.leaf_id] for leaf in self.leaves
        }
        output: list[dict[str, Any]] = []
        position = 0
        while position < len(self.merges):
            height = self.merges[position].height
            new_ids: list[str] = []
            while position < len(self.merges) and self.merges[position].height == height:
                merge = self.merges[position]
                active.pop(merge.left_id)
                active.pop(merge.right_id)
                active[merge.cluster_id] = list(merge.members)
                new_ids.append(merge.cluster_id)
                position += 1
            output.append(
                {
                    "height": height,
                    "height_repr": float(height).hex(),
                    "height_bits": height_bits(height),
                    "new_cluster_ids": new_ids,
                    "clusters": sorted(active),
                }
            )
        return output

    def to_dict(self, *, include_levels: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "status": self.status,
            "linkage": self.linkage,
            "leaf_order": [leaf.key for leaf in self.leaves],
            "leaves": [leaf.to_dict() for leaf in self.leaves],
            "merges": [merge.to_dict() for merge in self.merges],
            "tie_groups": [tie.to_dict() for tie in self.ties],
            "roots": list(self.roots),
            "root": self.root,
            "run_fingerprint": self.run_fingerprint,
            "stats": dict(self.stats),
        }
        if include_levels:
            payload["levels"] = self.levels()
        return payload

