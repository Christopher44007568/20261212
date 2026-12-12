import time
import unittest
from decimal import Decimal, localcontext

from funnel_audit import (
    DEFAULT_Z_SCORE,
    FunnelAudit,
    audit_reports,
)


def reference_funnel_limits(pooled_rate, denominator, z=DEFAULT_Z_SCORE):
    with localcontext() as context:
        context.prec = max(200, int(denominator).bit_length() + 40)
        z_squared = z * z
        common = z_squared / (Decimal(2) * denominator)
        width = z_squared.sqrt() * (
            pooled_rate * (Decimal(1) - pooled_rate) / denominator
            + z_squared
            / (Decimal(4) * denominator * denominator)
        ).sqrt()
        factor = Decimal(1) + z_squared / denominator
        lower = (pooled_rate + common - width) / factor
        upper = (pooled_rate + common + width) / factor
        return max(Decimal(0), lower), min(Decimal(1), upper)


class FunnelAuditTests(unittest.TestCase):
    def test_retains_small_institution_and_marks_low_direction(self):
        audit = FunnelAudit()
        for index in range(100):
            audit.add_report(f"large-{index}", 8, 10)
        for _ in range(3):
            audit.add_event("small", False)

        result = audit.audit()
        small = next(item for item in result.institutions if item.org_id == "small")
        expected_lower, expected_upper = reference_funnel_limits(
            result.pooled_rate, 3
        )

        self.assertEqual(audit.institution_count, 101)
        self.assertEqual(small.denominator, 3)
        self.assertEqual(small.numerator, 0)
        self.assertEqual(small.direction, "low")
        self.assertTrue(small.is_anomaly)
        self.assertEqual(small.lower_bound, expected_lower)
        self.assertEqual(small.upper_bound, expected_upper)
        self.assertIn(small, result.anomalies)

    def test_high_direction_uses_reference_and_keeps_denominator(self):
        audit = FunnelAudit()
        for index in range(100):
            audit.add_report(f"large-{index}", 2, 10)
        for _ in range(3):
            audit.add_event("small", True)

        result = audit.audit()
        small = next(item for item in result.institutions if item.org_id == "small")

        self.assertEqual(small.org_id, "small")
        self.assertEqual(small.direction, "high")
        self.assertEqual(small.denominator, 3)
        self.assertEqual(small.numerator, 3)

    def test_single_event_institution_is_retained_with_identity(self):
        audit = FunnelAudit()
        audit.add_report("large", 8, 9)
        audit.add_event("one-event", False, org_name="small identity")

        result = audit.audit()
        small = result.institutions[1]

        self.assertEqual(len(result.institutions), 2)
        self.assertEqual(small.org_id, "one-event")
        self.assertEqual(small.org_name, "small identity")
        self.assertEqual(small.denominator, 1)
        self.assertGreaterEqual(small.lower_bound, Decimal(0))
        self.assertLessEqual(small.upper_bound, Decimal(1))
        self.assertEqual(small.direction, "low")
        self.assertTrue(small.is_anomaly)

    def test_empty_batch_and_zero_denominator_are_deterministic(self):
        result = FunnelAudit().audit()

        self.assertEqual(result.institutions, ())
        self.assertEqual(result.anomalies, ())
        self.assertEqual(result.total_numerator, 0)
        self.assertEqual(result.total_denominator, 0)
        self.assertIsNone(result.pooled_rate)

        audit = FunnelAudit()
        audit.add_report("empty", 0, 0)
        empty = audit.audit().institutions[0]

        self.assertEqual(empty.denominator, 0)
        self.assertIsNone(empty.rate)
        self.assertIsNone(empty.lower_bound)
        self.assertIsNone(empty.upper_bound)
        self.assertEqual(empty.direction, "indeterminate")
        self.assertFalse(empty.is_anomaly)

    def test_all_zero_and_all_one_boundaries_are_not_anomalies(self):
        zero_audit = FunnelAudit()
        zero_audit.add_report("a", 0, 10)
        zero_audit.add_report("b", 0, 1)
        zero_result = zero_audit.audit()

        self.assertEqual(zero_result.pooled_rate, Decimal(0))
        self.assertEqual(zero_result.anomalies, ())
        self.assertEqual(zero_result.institutions[1].lower_bound, Decimal(0))
        self.assertGreater(zero_result.institutions[1].upper_bound, Decimal(0))

        one_audit = FunnelAudit()
        one_audit.add_report("a", 10, 10)
        one_audit.add_report("b", 1, 1)
        one_result = one_audit.audit()

        self.assertEqual(one_result.pooled_rate, Decimal(1))
        self.assertEqual(one_result.anomalies, ())
        self.assertEqual(one_result.institutions[1].rate, Decimal(1))
        self.assertEqual(one_result.institutions[1].direction, "within")

    def test_huge_denominator_uses_exact_integers_and_decimal_band(self):
        denominator = 10**40
        numerator = denominator // 2
        result = audit_reports(
            [
                ("org", numerator, denominator),
                ("small", 0, 1),
            ]
        )
        huge = result.institutions[0]
        lower, upper = reference_funnel_limits(result.pooled_rate, denominator)

        self.assertEqual(huge.denominator, denominator)
        self.assertEqual(huge.numerator, numerator)
        self.assertEqual(huge.rate, Decimal(1) / Decimal(2))
        self.assertEqual(huge.lower_bound, lower)
        self.assertEqual(huge.upper_bound, upper)
        self.assertNotIsInstance(huge.denominator, float)

    def test_identity_is_keyed_by_org_id_not_name(self):
        audit = FunnelAudit()
        audit.add_report("same-id", 1, 2, org_name="first name")
        audit.add_report("same-id", 2, 3, org_name="second name")
        audit.add_report("different-id", 1, 1, org_name="same display name")

        result = audit.audit()
        by_id = {item.org_id: item for item in result.institutions}

        self.assertEqual(audit.institution_count, 2)
        self.assertEqual(by_id["same-id"].org_name, "first name")
        self.assertEqual(by_id["same-id"].numerator, 3)
        self.assertEqual(by_id["same-id"].denominator, 5)
        self.assertEqual(by_id["different-id"].org_name, "same display name")

    def test_same_name_and_counts_remain_separate_identities(self):
        result = audit_reports(
            [
                {
                    "org_id": "org-1",
                    "org_name": "same name",
                    "numerator": 2,
                    "denominator": 5,
                },
                {
                    "org_id": "org-2",
                    "org_name": "same name",
                    "numerator": 2,
                    "denominator": 5,
                },
            ]
        )

        self.assertEqual(len(result.institutions), 2)
        self.assertEqual(result.total_numerator, 4)
        self.assertEqual(result.total_denominator, 10)
        self.assertEqual(
            [item.org_id for item in result.institutions],
            ["org-1", "org-2"],
        )

    def test_shard_merge_matches_single_high_precision_batch(self):
        reports = [
            ("a", 3, 10),
            ("b", 0, 1),
            ("c", 9, 10),
            ("d", 0, 0),
        ]
        full = audit_reports(reports)

        left = FunnelAudit()
        right = FunnelAudit()
        left.add_report(*reports[0])
        left.add_report(*reports[1])
        right.add_report(*reports[2])
        right.add_report(*reports[3])
        merged = left.merge(right).audit()

        self.assertEqual(merged, full)
        self.assertEqual(merged.total_numerator, 12)
        self.assertEqual(merged.total_denominator, 21)

    def test_shard_arrival_order_does_not_change_identity_order(self):
        reports = [
            ("z", 1, 4),
            ("a", 3, 4),
            ("m", 2, 4),
        ]
        first = FunnelAudit()
        second = FunnelAudit()
        first.add_report(*reports[0])
        second.add_report(*reports[1])
        second.add_report(*reports[2])

        merged = first.merge(second).audit()

        self.assertEqual(
            [item.org_id for item in merged.institutions],
            ["a", "m", "z"],
        )

    def test_repeated_exact_report_is_counted_once(self):
        result = audit_reports(
            [
                ("a", 2, 5),
                ("a", 2, 5),
                {"org_id": "a", "numerator": 2, "denominator": 5},
            ]
        )

        institution = result.institutions[0]
        self.assertEqual(len(result.institutions), 1)
        self.assertEqual(institution.numerator, 2)
        self.assertEqual(institution.denominator, 5)

    def test_event_stream_matches_report_batch(self):
        events = []
        reports = [("a", 3, 7), ("b", 0, 2), ("c", 4, 5)]
        for org_id, numerator, denominator in reports:
            events.extend(
                (org_id, index < numerator)
                for index in range(denominator)
            )

        streaming = FunnelAudit()
        streaming.add_events(events)

        self.assertEqual(streaming.audit(), audit_reports(reports))

    def test_invalid_counts_are_rejected(self):
        audit = FunnelAudit()
        with self.assertRaises(ValueError):
            audit.add_report("bad", 2, 1)
        with self.assertRaises(ValueError):
            audit.add_report("bad", -1, 1)
        with self.assertRaises(ValueError):
            audit.add_report("bad", 1, -1)
        with self.assertRaises(TypeError):
            audit.add_event("bad", 1)

    def test_zero_denominator_remains_identity_and_can_accept_events_later(self):
        audit = FunnelAudit()
        audit.add_report("empty-project", 0, 0, org_name="Empty Project")
        audit.add_event("empty-project", True)

        institution = audit.audit().institutions[0]

        self.assertEqual(institution.org_id, "empty-project")
        self.assertEqual(institution.org_name, "Empty Project")
        self.assertEqual(institution.numerator, 1)
        self.assertEqual(institution.denominator, 1)
        self.assertEqual(institution.rate, Decimal(1))

    def test_two_million_events_complete_inside_one_minute_budget(self):
        audit = FunnelAudit()
        started = time.perf_counter()
        for index in range(2_000_000):
            audit.add_event(index % 1000, index % 3 == 0)
        elapsed = time.perf_counter() - started
        result = audit.audit()

        self.assertEqual(result.total_denominator, 2_000_000)
        self.assertEqual(audit.institution_count, 1000)
        self.assertLess(elapsed, 60)


if __name__ == "__main__":
    unittest.main()
