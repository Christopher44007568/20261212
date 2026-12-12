"""Result containers shared by dense and sharded Dice paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


DENOMINATOR_NONEMPTY = "per_image_nonempty"
DENOMINATOR_EMPTY_TARGET = "per_image_empty_target"
DENOMINATOR_EMPTY_SUPPORT = "per_image_empty_support"
DENOMINATOR_DEGENERATE = "per_image_degenerate"
DENOMINATOR_NO_VALID = "per_image_no_valid_pixels"


@dataclass(slots=True)
class DiceResult:
    losses: np.ndarray
    gradients: np.ndarray
    valid_pixels: np.ndarray
    denominator_status: tuple[str, ...]
    denominators: np.ndarray
    numerators: np.ndarray
    prediction_sums: np.ndarray
    target_sums: np.ndarray
    intersections: np.ndarray
    image_ids: tuple[str, ...]
    smooth: float
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def image_count(self) -> int:
        return int(self.losses.size)

    @property
    def loss(self) -> float:
        return float(np.mean(self.losses)) if self.losses.size else 0.0

    @property
    def total_loss(self) -> float:
        return float(np.sum(self.losses))

    @property
    def denominator_scope(self) -> tuple[str, ...]:
        return ("per_image",) * self.image_count

    @property
    def nonempty_images(self) -> int:
        return sum(
            status == DENOMINATOR_NONEMPTY for status in self.denominator_status
        )

    @property
    def per_image_losses(self) -> np.ndarray:
        return self.losses

    @property
    def per_image_loss(self) -> np.ndarray:
        return self.losses

    @property
    def loss_by_image(self) -> np.ndarray:
        return self.losses

    @property
    def spatial_gradients(self) -> np.ndarray:
        return self.gradients

    @property
    def gradient(self) -> np.ndarray:
        return self.gradients

    @property
    def valid_pixel_counts(self) -> np.ndarray:
        return self.valid_pixels

    @property
    def valid_count(self) -> np.ndarray:
        return self.valid_pixels

    @property
    def denominator_states(self) -> tuple[str, ...]:
        return self.denominator_status

    @property
    def denominator_state(self) -> tuple[str, ...]:
        return self.denominator_status

    @property
    def denominator_is_shared(self) -> tuple[bool, ...]:
        return (False,) * self.image_count

    @property
    def mean_loss(self) -> float:
        return self.loss

    def __len__(self) -> int:
        return self.image_count

    def __getitem__(self, key: str) -> Any:
        aliases = {
            "loss": self.losses,
            "losses": self.losses,
            "per_image_loss": self.losses,
            "gradients": self.gradients,
            "spatial_gradients": self.gradients,
            "valid_pixels": self.valid_pixels,
            "valid_pixel_counts": self.valid_pixels,
            "denominator_status": self.denominator_status,
            "denominator_states": self.denominator_status,
            "denominator_scope": self.denominator_scope,
            "denominators": self.denominators,
            "numerators": self.numerators,
            "image_ids": self.image_ids,
            "stats": self.stats,
        }
        try:
            return aliases[key]
        except KeyError as exc:
            raise KeyError(f"unknown DiceResult field {key!r}") from exc

    def records(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for index, image_id in enumerate(self.image_ids):
            rows.append(
                {
                    "index": index,
                    "image_id": image_id,
                    "loss": float(self.losses[index]),
                    "valid_pixels": int(self.valid_pixels[index]),
                    "denominator_scope": "per_image",
                    "denominator_status": self.denominator_status[index],
                    "denominator": float(self.denominators[index]),
                    "numerator": float(self.numerators[index]),
                    "prediction_sum": float(self.prediction_sums[index]),
                    "target_sum": float(self.target_sums[index]),
                    "intersection": float(self.intersections[index]),
                    "gradient_sum": float(np.sum(self.gradients[index])),
                }
            )
        return rows

    def to_jsonable(self, *, include_gradients: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": "segmentation-dice-result-v1",
            "image_count": self.image_count,
            "loss": self.loss,
            "total_loss": self.total_loss,
            "smooth": self.smooth,
            "image_ids": list(self.image_ids),
            "losses": self.losses.tolist(),
            "valid_pixels": self.valid_pixels.tolist(),
            "denominator_status": list(self.denominator_status),
            "denominator_scope": list(self.denominator_scope),
            "denominators": self.denominators.tolist(),
            "numerators": self.numerators.tolist(),
            "prediction_sums": self.prediction_sums.tolist(),
            "target_sums": self.target_sums.tolist(),
            "intersections": self.intersections.tolist(),
            "records": self.records(),
            "stats": dict(self.stats),
        }
        if include_gradients:
            payload["gradients"] = self.gradients.tolist()
        return payload
