"""Correctness tests for the streaming ordinal agreement implementation."""

import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "ordinal-agreement"


def reference(rows, weight="quadratic"):
    """Whole-table Fraction oracle for two-rater ordered categories."""
    first_vote = {}
    ticket_owner = {}
    duplicates = 0
    missing = 0
    tickets = set()
    processed = 0

    for item, rater, category, ticket in rows:
        processed += 1
        owner = (item, rater)
        if ticket:
            if ticket in tickets and ticket_owner[ticket] != owner:
                raise ValueError("reused ticket")
            tickets.add(ticket)
            ticket_owner[ticket] = owner

        if category == "":
            missing += 1
            continue

        if owner in first_vote:
            duplicates += 1
            continue
        first_vote[owner] = category

    by_item = {}
    item_order = []
    for (item, rater), category in first_vote.items():
        if item not in by_item:
            item_order.append(item)
        by_item.setdefault(item, {})[rater] = category

    pairs = []
    rater_votes = {}
    rater_order = []
    cells = {}
    ordered_cells = {}
    completed_items = set()
    open_raters = {}
    for item in item_order:
        votes = by_item[item]
        if len(votes) != 2:
            continue
        raters = list(votes)
        pair = (votes[raters[0]], votes[raters[1]])
        pairs.append(pair)
    for item, rater, category, _ in rows:
        owner = (item, rater)
        if owner not in first_vote:
            continue
        if item in completed_items:
            continue
        if item not in open_raters:
            open_raters[item] = [rater]
            continue
        if rater not in by_item[item]:
            continue
        if rater in open_raters[item]:
            continue
        if len(by_item[item]) == 2:
            votes = by_item[item]
            raters = [open_raters[item][0], rater]
            pair = (votes[raters[0]], votes[raters[1]])
            for completed_rater in raters:
                if completed_rater not in rater_votes:
                    rater_order.append(completed_rater)
                    rater_votes[completed_rater] = 0
                rater_votes[completed_rater] += 1
            ordered_cells[pair] = ordered_cells.get(pair, 0) + 1
            completed_items.add(item)
    cells = ordered_cells

    category_order = []
    seen_category = set()
    emitted_owner = set()
    for item, rater, category, _ in rows:
        owner = (item, rater)
        if owner in first_vote and owner not in emitted_owner and \
                category not in seen_category:
            emitted_owner.add(owner)
            seen_category.add(category)
            category_order.append(category)
    used = [
        category for category in category_order
        if any(category in pair for pair in pairs)
    ]
    position = {category: index for index, category in enumerate(used)}
    n = len(pairs)
    row_margin = {category: 0 for category in used}
    column_margin = {category: 0 for category in used}

    for left, right in pairs:
        row_margin[left] += 1
        column_margin[right] += 1

    result = {
        "weight_identity": weight,
        "has_coefficient": False,
        "coefficient": None,
        "status": "insufficient_effective_pairs",
        "processed_records": processed,
        "missing_ratings": missing,
        "unique_tickets": len(tickets),
        "duplicate_vote_submissions": duplicates,
        "effective_paired_items": n,
        "categories": used,
        "row_margins": [row_margin[category] for category in used],
        "column_margins": [column_margin[category] for category in used],
        "confusion_matrix": [
            {
                "row_category": left,
                "column_category": right,
                "count": count,
            }
            for (left, right), count in cells.items()
        ],
        "effective_rater_mapping": [
            {"rater": rater, "effective_votes": rater_votes[rater]}
            for rater in rater_order
        ],
    }

    if n == 0 or not used:
        result.update(
            observed_agreement=0.0,
            expected_agreement=0.0,
            observed_distance=0.0,
            expected_distance=0.0,
        )
        return result

    def distance(left, right):
        normalized = Fraction(
            abs(position[left] - position[right]),
            max(1, len(used) - 1),
        )
        return normalized if weight == "linear" else normalized ** 2

    observed_distance = Fraction(
        sum(count * distance(left, right)
            for (left, right), count in cells.items()),
        n,
    )
    expected_distance = Fraction(
        sum(
            row_margin[left] * column_margin[right] * distance(left, right)
            for left in used
            for right in used
        ),
        n * n,
    )

    result["observed_distance"] = float(observed_distance)
    result["expected_distance"] = float(expected_distance)
    result["observed_agreement"] = float(1 - observed_distance)
    result["expected_agreement"] = float(1 - expected_distance)

    if expected_distance == 0:
        result["status"] = "indeterminate_single_category_or_extreme_margin"
        return result

    kappa = (expected_distance - observed_distance) / expected_distance
    result["has_coefficient"] = True
    result["coefficient"] = float(kappa)
    result["status"] = "ok"
    return result


def write_tsv(path, rows):
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write("\t".join(row) + "\n")


def run_cli(input_path, weight="quadratic"):
    return subprocess.run(
        [str(BIN), "--weight", weight, str(input_path)],
        capture_output=True,
        text=True,
        check=False,
    )


def assert_close_case(name, got, want):
    assert got["weight_identity"] == want["weight_identity"], name
    assert got["status"] == want["status"], name
    assert got["has_coefficient"] == want["has_coefficient"], name
    assert got["coefficient"] == want["coefficient"], name
    for key in (
        "processed_records",
        "missing_ratings",
        "unique_tickets",
        "duplicate_vote_submissions",
        "effective_paired_items",
        "categories",
        "row_margins",
        "column_margins",
        "confusion_matrix",
        "effective_rater_mapping",
    ):
        assert got[key] == want[key], (name, key, got[key], want[key])

    if want["coefficient"] is None:
        for key in (
            "observed_agreement",
            "expected_agreement",
            "observed_distance",
            "expected_distance",
        ):
            assert abs(got[key] - want[key]) <= 1e-15, (name, key, got, want)
        return

    for key in (
        "observed_agreement",
        "expected_agreement",
        "observed_distance",
        "expected_distance",
        "coefficient",
    ):
        assert abs(got[key] - want[key]) <= 1e-15, (name, key, got, want)


CASES = []


def case(name):
    def decorator(function):
        CASES.append((name, function))
        return function

    return decorator


@case("empty_input")
def t_empty():
    return []


@case("single_category")
def t_single_category():
    return [
        ("i1", "a", "low", "t1"),
        ("i1", "b", "low", "t2"),
        ("i2", "a", "low", "t3"),
        ("i2", "b", "low", "t4"),
    ]


@case("extreme_margins")
def t_extreme_margins():
    return [
        ("i1", "a", "low", "t1"),
        ("i1", "b", "low", "t2"),
        ("i2", "a", "low", "t3"),
        ("i2", "b", "high", "t4"),
    ]


@case("missing_ratings_do_not_create_margins")
def t_missing():
    return [
        ("open", "a", "", "m1"),
        ("open", "b", "low", "m2"),
        ("i2", "a", "", ""),
        ("i2", "b", "", ""),
        ("i3", "a", "low", "t1"),
        ("i3", "b", "high", "t2"),
    ]


@case("duplicate_votes_counted_once")
def t_duplicates():
    rows = [
        ("i1", "a", "low", "t1"),
        ("i1", "a", "low", "d1"),
        ("i1", "a", "low", "d2"),
        ("i1", "b", "high", "t2"),
        ("i1", "b", "low", "t2"),
        ("i2", "a", "fair", "t3"),
        ("i2", "b", "good", "t4"),
    ]
    without_duplicates = [
        ("i1", "a", "low", "t1"),
        ("i1", "b", "high", "t2"),
        ("i2", "a", "fair", "t3"),
        ("i2", "b", "good", "t4"),
    ]
    assert reference(rows)["coefficient"] == \
        reference(without_duplicates)["coefficient"]
    return rows


@case("unordered_shards_match_whole_table")
def t_unordered():
    rows = [
        ("i1", "a", "low", "t1"),
        ("i2", "b", "good", "t4"),
        ("i3", "a", "fair", "t5"),
        ("i2", "a", "poor", "t3"),
        ("i1", "b", "excellent", "t2"),
        ("i3", "b", "good", "t6"),
    ]
    return rows[::-1]


@case("separate_shards_match_concatenated_table")
def t_separate_shards():
    return [
        ("i4", "a", "good", "t7"),
        ("i1", "b", "high", "t2"),
        ("i3", "b", "good", "t6"),
        ("i2", "a", "poor", "t3"),
        ("i4", "b", "poor", "t8"),
        ("i1", "a", "low", "t1"),
        ("i3", "a", "fair", "t5"),
        ("i2", "b", "good", "t4"),
    ]


@case("linear_and_quadratic_weight_identity")
def t_weights():
    return [
        ("i1", "a", "low", "t1"),
        ("i1", "b", "high", "t2"),
        ("i2", "a", "mid", "t3"),
        ("i2", "b", "low", "t4"),
        ("i3", "a", "high", "t5"),
        ("i3", "b", "high", "t6"),
    ]


@case("categories_grow_from_real_pairs")
def t_growth():
    return [
        ("i1", "a", "low", "t1"),
        ("i1", "b", "low", "t2"),
        ("i2", "a", "low", "t3"),
        ("i2", "b", "mid", "t4"),
        ("i3", "a", "high", "t5"),
        ("i3", "b", "mid", "t6"),
    ]


@case("margins_do_not_borrow_across_categories")
def t_margin_isolation():
    return [
        ("i1", "a", "low", "t1"),
        ("i1", "b", "mid", "t2"),
        ("i2", "a", "low", "t3"),
        ("i2", "b", "high", "t4"),
        ("i3", "a", "high", "t5"),
        ("i3", "b", "high", "t6"),
    ]


@case("duplicate_category_state_is_excluded")
def t_duplicate_category_state():
    return [
        ("i1", "a", "unused", "t1"),
        ("i1", "a", "low", "t2"),
        ("i2", "a", "low", "t3"),
        ("i2", "b", "high", "t4"),
    ]


def main():
    if not BIN.exists():
        print("build/ordinal-agreement missing; run make", file=__import__("sys").stderr)
        return 2

    failures = 0
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        for name, factory in CASES:
            rows = factory()
            write_tsv(tmp / "input.tsv", rows)
            weights = ("linear", "quadratic") if name.endswith("identity") else (
                "quadratic",
            )
            for weight in weights:
                label = f"{name}:{weight}"
                proc = run_cli(tmp / "input.tsv", weight)
                if proc.returncode != 0:
                    failures += 1
                    print(f"FAIL {label}: {proc.stderr.strip()}")
                    continue
                try:
                    got = json.loads(proc.stdout)
                    want = reference(rows, weight)
                    assert_close_case(label, got, want)
                    print(f"PASS {label}")
                except (AssertionError, json.JSONDecodeError) as exc:
                    failures += 1
                    print(f"FAIL {label}: {exc}")

        bad_ticket = tmp / "bad.tsv"
        write_tsv(
            bad_ticket,
            [
                ("i1", "a", "low", "shared"),
                ("i2", "b", "high", "shared"),
            ],
        )
        proc = run_cli(bad_ticket)
        if proc.returncode == 0:
            failures += 1
            print("FAIL reused_ticket: accepted")
        else:
            print("PASS reused_ticket")

        malformed = tmp / "malformed.tsv"
        malformed.write_text("i1\ta\tlow\n", encoding="utf-8")
        proc = run_cli(malformed)
        if proc.returncode == 0:
            failures += 1
            print("FAIL malformed_row: accepted")
        else:
            print("PASS malformed_row")

        too_many = tmp / "too_many.tsv"
        write_tsv(
            too_many,
            [
                ("i1", "a", "low", "t1"),
                ("i1", "b", "low", "t2"),
                ("i1", "c", "low", "t3"),
            ],
        )
        proc = run_cli(too_many)
        if proc.returncode == 0:
            failures += 1
            print("FAIL more_than_two_raters: accepted")
        else:
            print("PASS more_than_two_raters")

        shard_rows = t_separate_shards()
        split = len(shard_rows) // 2
        write_tsv(tmp / "shard_0.tsv", shard_rows[:split])
        write_tsv(tmp / "shard_1.tsv", shard_rows[split:])
        write_tsv(tmp / "all_shards.tsv", shard_rows)
        shard_output = subprocess.run(
            f"cat {tmp / 'shard_0.tsv'} {tmp / 'shard_1.tsv'} | "
            f"{BIN} --weight quadratic",
            shell=True,
            capture_output=True,
            text=True,
            check=False,
        )
        whole_output = run_cli(tmp / "all_shards.tsv")
        if shard_output.returncode != 0 or whole_output.returncode != 0 or \
                json.loads(shard_output.stdout) != json.loads(whole_output.stdout):
            failures += 1
            print("FAIL separate_shard_stream: mismatch")
        else:
            print("PASS separate_shard_stream")

    total = len(CASES) + 4
    print(f"\n{total - failures}/{total} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
