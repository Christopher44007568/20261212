from __future__ import annotations

import copy
import math
import unittest

from cubic_spline import IntervalState, QueryState, Spline, SplineError
from cubic_spline import _native


UINT32_MAX = 0xFFFFFFFF


def _checksum(data: bytes) -> int:
    value = 0xCBF29CE484222325
    for byte in data:
        value ^= byte
        value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    value ^= value >> 30
    value = (value * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    value ^= value >> 27
    value = (value * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return value ^ (value >> 31)


def _with_valid_payload_checksum(data: bytes) -> bytes:
    mutable = bytearray(data)
    payload = bytes(mutable[128:])
    mutable[80:88] = _checksum(payload).to_bytes(8, "little")
    return bytes(mutable)


class ValidationTests(unittest.TestCase):
    def assert_status(self, status: int, points: list[tuple[float, float]]) -> None:
        with self.assertRaises(SplineError) as raised:
            Spline(points)
        self.assertEqual(raised.exception.status, status)

    def test_invalid_control_sets_are_rejected(self) -> None:
        self.assert_status(_native.CSPLINE_EMPTY_INPUT, [])
        self.assert_status(_native.CSPLINE_TOO_FEW_POINTS, [(0.0, 1.0)])
        self.assert_status(
            _native.CSPLINE_TOO_FEW_POINTS,
            [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        )
        self.assert_status(
            _native.CSPLINE_CONFLICTING_DUPLICATE,
            [(0.0, 0.0), (1.0, 1.0), (1.0, 2.0)],
        )
        self.assert_status(
            _native.CSPLINE_UNSORTED_CONTROL_POINTS,
            [(1.0, 0.0), (0.0, 1.0)],
        )
        self.assert_status(
            _native.CSPLINE_NON_FINITE_INPUT,
            [(0.0, 0.0), (1.0, math.nan), (2.0, 0.0)],
        )

    def test_clamped_requires_both_derivatives(self) -> None:
        with self.assertRaises(ValueError):
            Spline([(0.0, 0.0), (1.0, 1.0)], boundary="clamped")


class OwnershipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.points = [
            (0.0, 0.0),
            (0.0, 0.0),
            (1.0, 1.0),
            (2.0, 0.0),
            (2.0, 0.0),
            (2.0, 0.0),
            (3.0, 1.0),
        ]
        self.spline = Spline(self.points)

    def test_empty_intervals_are_preserved_and_never_borrowed(self) -> None:
        self.assertEqual(self.spline.control_count, 7)
        self.assertEqual(self.spline.knot_count, 4)
        self.assertEqual(self.spline.segment_count, 3)
        self.assertEqual(self.spline.interval_count, 6)
        self.assertEqual(self.spline.empty_interval_count, 3)
        self.assertEqual(self.spline.duplicate_group_count, 2)
        self.assertEqual(self.spline.empty_intervals(), [0, 3, 4])
        for index in self.spline.empty_intervals():
            interval = self.spline.interval(index)
            self.assertEqual(interval.state, IntervalState.EMPTY)
            self.assertEqual(interval.segment_index, UINT32_MAX)
            self.assertEqual(interval.x0, interval.x1)
        for query in (0.0, 1.0, 2.0, 3.0):
            result = self.spline.evaluate(query)
            self.assertEqual(result.interval_state, IntervalState.ACTIVE)
            self.assertNotIn(result.interval_index, self.spline.empty_intervals())

    def test_node_ownership_and_boundary_states(self) -> None:
        left = self.spline.evaluate(0.0)
        self.assertEqual(left.state, QueryState.LEFT_BOUNDARY)
        self.assertEqual((left.left_node, left.right_node), (1, 2))
        self.assertEqual(left.interval_index, 1)

        middle = self.spline.evaluate(1.0)
        self.assertEqual(middle.state, QueryState.AT_KNOT)
        self.assertEqual((middle.left_node, middle.right_node), (2, 3))
        self.assertEqual(middle.interval_index, 2)

        duplicate_knot = self.spline.evaluate(2.0)
        self.assertEqual(duplicate_knot.state, QueryState.AT_KNOT)
        self.assertEqual((duplicate_knot.left_node, duplicate_knot.right_node), (5, 6))
        self.assertEqual(duplicate_knot.interval_index, 5)

        right = self.spline.evaluate(3.0)
        self.assertEqual(right.state, QueryState.RIGHT_BOUNDARY)
        self.assertEqual(right.interval_index, 5)
        self.assertEqual(right.value, self.points[-1][1])

    def test_outside_queries_do_not_invent_ownership(self) -> None:
        for query in (-1.0, 4.0, math.nan, math.inf):
            result = self.spline.evaluate(query)
            self.assertEqual(result.state, QueryState.OUTSIDE)
            self.assertEqual(result.interval_state, IntervalState.NONE)
            self.assertEqual(result.left_node, UINT32_MAX)
            self.assertEqual(result.right_node, UINT32_MAX)
            self.assertTrue(math.isnan(result.value))

    def test_bulk_and_scalar_queries_agree(self) -> None:
        values = [0.0, 0.25, 1.0, 1.5, 2.0, 2.75, 3.0]
        bulk = self.spline.evaluate_many(values)
        scalar = [self.spline.evaluate(value) for value in values]
        self.assertEqual([item.as_dict() for item in bulk],
                         [item.as_dict() for item in scalar])


class RestoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.points = [
            (-2.0, 3.0),
            (-1.0, -1.0),
            (0.0, 2.0),
            (0.0, 2.0),
            (0.5, -4.0),
            (1.5, 5.0),
            (2.0, -3.0),
        ]
        self.spline = Spline(self.points)

    def test_roundtrip_preserves_identity_values_and_signs(self) -> None:
        restored = Spline.from_bytes(self.spline.to_bytes())
        self.assertEqual(restored.identity, self.spline.identity)
        self.assertEqual(restored.control_count, self.spline.control_count)
        self.assertEqual(restored.empty_intervals(), self.spline.empty_intervals())
        start, end = self.spline.domain
        original_left = self.spline.evaluate(start)
        original_right = self.spline.evaluate(end)
        restored_left = restored.evaluate(start)
        restored_right = restored.evaluate(end)
        self.assertEqual(restored_left.derivative, original_left.derivative)
        self.assertEqual(restored_right.derivative, original_right.derivative)
        self.assertEqual(math.copysign(1.0, restored_left.derivative),
                         math.copysign(1.0, original_left.derivative))
        self.assertEqual(math.copysign(1.0, restored_right.derivative),
                         math.copysign(1.0, original_right.derivative))
        for index in range(5001):
            x = start + (end - start) * index / 5001
            self.assertEqual(
                restored.evaluate(x).as_dict(),
                self.spline.evaluate(x).as_dict(),
            )

    def test_copy_shares_no_mutable_native_state(self) -> None:
        cloned = copy.copy(self.spline)
        self.assertEqual(cloned.identity, self.spline.identity)
        self.spline.close()
        self.assertTrue(cloned.valid)
        self.assertTrue(math.isfinite(cloned.evaluate(0.25).derivative))

    def test_corruption_is_rejected(self) -> None:
        original = self.spline.to_bytes()
        for offset in (0, 8, 20, 32, 64, 80, 128, 140, 200, len(original) - 1):
            damaged = bytearray(original)
            damaged[offset] ^= 0x40
            with self.assertRaises(SplineError):
                Spline.from_bytes(damaged)

    def test_reordered_payload_is_rejected_even_with_valid_checksum(self) -> None:
        original = bytearray(self.spline.to_bytes())
        payload_start = 128
        control_count = 7
        first_x_offset = payload_start + 44
        second_x_offset = first_x_offset + 16
        first_x = bytes(original[first_x_offset:first_x_offset + 8])
        second_x = bytes(original[second_x_offset:second_x_offset + 8])
        original[first_x_offset:first_x_offset + 8] = second_x
        original[second_x_offset:second_x_offset + 8] = first_x
        damaged = _with_valid_payload_checksum(bytes(original))
        with self.assertRaises(SplineError) as raised:
            Spline.from_bytes(damaged)
        self.assertIn(
            raised.exception.status,
            (_native.CSPLINE_BAD_SERIALIZATION,
             _native.CSPLINE_IDENTITY_MISMATCH),
        )
        self.assertEqual(control_count, self.spline.control_count)

    def test_trailing_bytes_are_rejected(self) -> None:
        with self.assertRaises(SplineError):
            Spline.from_bytes(self.spline.to_bytes() + b"\x00")


class MemoryTests(unittest.TestCase):
    def test_storage_is_linear_and_query_independent(self) -> None:
        sizes: list[int] = []
        for count in (512, 1024, 2048, 4096):
            points = [
                (index * 0.01, math.sin(index * 0.1) + index * 1e-4)
                for index in range(count)
            ]
            spline = Spline(points)
            before = spline.storage_bytes
            values = [index * 0.01 + 0.003 for index in range(50000)]
            results = spline.evaluate_many(values)
            self.assertEqual(len(results), len(values))
            self.assertEqual(spline.storage_bytes, before)
            self.assertLess(spline.storage_bytes / count, 200.0)
            sizes.append(spline.storage_bytes)
            spline.close()
        for smaller, larger in zip(sizes, sizes[1:]):
            self.assertLess(larger / smaller, 2.2)


if __name__ == "__main__":
    unittest.main()
