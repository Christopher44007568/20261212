"""Independent arbitrary-precision natural/clamped cubic spline reference."""

from __future__ import annotations

from bisect import bisect_right
from decimal import Decimal, localcontext
from typing import Sequence


def _solve_tridiagonal(
    lower: list[Decimal],
    diagonal: list[Decimal],
    upper: list[Decimal],
    rhs: list[Decimal],
) -> list[Decimal]:
    count = len(diagonal)
    for index in range(1, count):
        factor = lower[index] / diagonal[index - 1]
        diagonal[index] -= factor * upper[index - 1]
        rhs[index] -= factor * rhs[index - 1]
    rhs[-1] /= diagonal[-1]
    for index in range(count - 2, -1, -1):
        rhs[index] = (
            rhs[index] - upper[index] * rhs[index + 1]
        ) / diagonal[index]
    return rhs


class ReferenceSpline:
    def __init__(
        self,
        points: Sequence[Sequence[float]],
        *,
        mode: str = "natural",
        left_derivative: float | None = None,
        right_derivative: float | None = None,
        precision: int = 100,
    ) -> None:
        self.precision = precision
        if mode not in {"natural", "clamped"}:
            raise ValueError("unknown reference boundary mode")
        if len(points) < 2:
            raise ValueError("reference needs at least two controls")
        self.mode = mode
        self.left_derivative = Decimal.from_float(float(left_derivative or 0.0))
        self.right_derivative = Decimal.from_float(float(right_derivative or 0.0))
        self.control_x: list[Decimal] = []
        self.control_y: list[Decimal] = []
        self.knot_x: list[Decimal] = []
        self.knot_y: list[Decimal] = []
        self.first_control: list[int] = []
        self.last_control: list[int] = []
        self.canonical: list[int] = []
        for index, point in enumerate(points):
            x = Decimal.from_float(float(point[0]))
            y = Decimal.from_float(float(point[1]))
            self.control_x.append(x)
            self.control_y.append(y)
            if index == 0:
                self.knot_x.append(x)
                self.knot_y.append(y)
                self.first_control.append(0)
                self.last_control.append(0)
                self.canonical.append(0)
                continue
            if x < self.control_x[index - 1]:
                raise ValueError("reference controls are not sorted")
            if x == self.control_x[index - 1]:
                if y != self.control_y[index - 1]:
                    raise ValueError("reference duplicate conflict")
                self.last_control[-1] = index
                self.canonical.append(len(self.knot_x) - 1)
            else:
                self.knot_x.append(x)
                self.knot_y.append(y)
                self.first_control.append(index)
                self.last_control.append(index)
                self.canonical.append(len(self.knot_x) - 1)
        with localcontext() as context:
            context.prec = precision
            self._build()

    def _build(self) -> None:
        count = len(self.knot_x)
        self.h = [
            self.knot_x[index + 1] - self.knot_x[index]
            for index in range(count - 1)
        ]
        if any(value <= 0 for value in self.h):
            raise ValueError("reference has a non-positive interval")
        self.slope = [
            (self.knot_y[index + 1] - self.knot_y[index]) / self.h[index]
            for index in range(count - 1)
        ]
        curvature = [Decimal(0)] * count
        if self.mode == "clamped":
            lower = [Decimal(0)] * count
            diagonal = [Decimal(0)] * count
            upper = [Decimal(0)] * count
            rhs = [Decimal(0)] * count
            diagonal[0] = 2 * self.h[0]
            upper[0] = self.h[0]
            rhs[0] = 3 * (self.slope[0] - self.left_derivative)
            for index in range(1, count - 1):
                lower[index] = self.h[index - 1]
                diagonal[index] = 2 * (self.h[index - 1] + self.h[index])
                upper[index] = self.h[index]
                rhs[index] = 3 * (self.slope[index] - self.slope[index - 1])
            lower[-1] = self.h[-2]
            diagonal[-1] = 2 * self.h[-2]
            rhs[-1] = 3 * (self.right_derivative - self.slope[-1])
            curvature = _solve_tridiagonal(lower, diagonal, upper, rhs)
        elif count > 2:
            size = count - 2
            lower = [Decimal(0)] * size
            diagonal = [Decimal(0)] * size
            upper = [Decimal(0)] * size
            rhs = [Decimal(0)] * size
            for row in range(size):
                index = row + 1
                if row:
                    lower[row] = self.h[index - 1]
                diagonal[row] = 2 * (self.h[index - 1] + self.h[index])
                if row + 1 < size:
                    upper[row] = self.h[index]
                rhs[row] = 3 * (self.slope[index] - self.slope[index - 1])
            solved = _solve_tridiagonal(lower, diagonal, upper, rhs)
            for row, value in enumerate(solved):
                curvature[row + 1] = value
        self.curvature = curvature
        self.b: list[Decimal] = []
        self.d: list[Decimal] = []
        for index in range(count - 1):
            self.b.append(
                self.slope[index]
                - self.h[index]
                * (2 * curvature[index] + curvature[index + 1])
                / 3
            )
            self.d.append(
                (curvature[index + 1] - curvature[index])
                / (3 * self.h[index])
            )

    def evaluate(self, x: float) -> dict[str, object]:
        if self.mode == "clamped":
            mode = "clamped"
        else:
            mode = "natural"
        with localcontext() as context:
            context.prec = self.precision
            query = Decimal.from_float(float(x))
            if query < self.knot_x[0] or query > self.knot_x[-1]:
                return {
                    "value": None,
                    "derivative": None,
                    "state": "outside",
                    "interval_index": None,
                    "left_node": None,
                    "right_node": None,
                }
            upper = bisect_right(self.knot_x, query)
            exact = upper > 0 and self.knot_x[upper - 1] == query
            if query == self.knot_x[0]:
                segment = 0
                state = "left_boundary"
            elif query == self.knot_x[-1]:
                segment = len(self.h) - 1
                state = "right_boundary"
            else:
                segment = upper - 1
                state = "at_knot" if exact else "inside"
            t = query - self.knot_x[segment]
            value = (
                self.knot_y[segment]
                + t
                * (
                    self.b[segment]
                    + t * (self.curvature[segment] + t * self.d[segment])
                )
            )
            if exact:
                if query == self.knot_x[segment]:
                    value = self.knot_y[segment]
                else:
                    value = self.knot_y[segment + 1]
            derivative = (
                self.b[segment]
                + 2 * self.curvature[segment] * t
                + 3 * self.d[segment] * t * t
            )
            logical_interval = self.last_control[segment]
            return {
                "value": value,
                "derivative": derivative,
                "state": state,
                "mode": mode,
                "interval_index": logical_interval,
                "left_node": logical_interval,
                "right_node": logical_interval + 1,
                "segment_index": segment,
            }
