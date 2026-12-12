#include "leading_digit_audit/audit.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>

using lda::AuditAccumulator;
using lda::Policy;
using lda::RecordInput;
using lda::leading_digit;

namespace {

int checks = 0;

void check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        std::exit(1);
    }
}

RecordInput record(const std::string& segment, const std::string& amount,
                   uint64_t index, const std::string& source = "unit") {
    RecordInput result;
    result.segment_id = segment;
    result.amount = amount;
    result.source = source;
    result.ordinal = index;
    result.line = index + 1;
    return result;
}

void test_leading_digit_lexical_edges() {
    struct Case {
        std::string amount;
        int expected;
        bool valid;
    };
    const Case cases[] = {
        {"1", 1, true},
        {"9", 9, true},
        {"123.456", 1, true},
        {"0.00012345", 1, true},
        {"10", 1, true},
        {"1000000", 1, true},
        {"1e3", 1, true},
        {"1E-3", 1, true},
        {"0.001", 1, true},
        {"-12.50", 1, true},
        {"+9.9e10", 9, true},
        {"0.0009", 9, true},
        {"9" + std::string(10000, '0') + ".0001", 9, true},
        {"0." + std::string(10000, '0') + "2", 2, true},
        {"1e" + std::string(10000, '9'), 1, true},
        {"0", 0, false},
        {"0.000", 0, false},
        {"", 0, false},
        {"abc", 0, false},
        {"NaN", 0, false},
        {"Infinity", 0, false},
        {"1.2.3", 0, false},
        {"1e", 0, false},
        {"1e2x", 0, false},
        {"", 0, false},
    };

    for (const Case& test_case : cases) {
        auto result = leading_digit(test_case.amount);
        check(result.valid == test_case.valid,
              "validity for " + test_case.amount.substr(0, 32) +
                  " got " + result.error);
        if (test_case.valid) {
            check(result.digit == test_case.expected,
                  "digit for " + test_case.amount.substr(0, 32) +
                      " expected " + std::to_string(test_case.expected) +
                      " got " + std::to_string(result.digit));
        }
    }
}

void test_counts_denominators_and_duplicates() {
    AuditAccumulator audit;
    audit.add_record(record("A", "10", 0));
    audit.add_record(record("A", "10.0", 1));
    audit.add_record(record("A", "1e1", 2));
    audit.add_record(record("A", "0.1", 3));
    audit.add_record(record("A", "0", 4));
    audit.add_record(record("A", "not-an-amount", 5));
    audit.add_record(record("B", "345", 6));

    auto report = audit.finish();
    check(report.record_count == 7, "seven physical records");
    check(report.valid_sample_count == 5, "five valid records");
    check(report.invalid_record_count == 2, "two invalid records");
    check(report.digit_counts[1] == 4, "four power-of-ten digit-one records");
    check(report.digit_counts[3] == 1, "one digit-three record");

    const lda::SegmentAudit* segment_a = nullptr;
    const lda::SegmentAudit* segment_b = nullptr;
    for (const auto& segment : report.segments) {
        if (segment.segment_id == "A") segment_a = &segment;
        if (segment.segment_id == "B") segment_b = &segment;
    }
    check(segment_a != nullptr && segment_b != nullptr, "segments retained");
    check(segment_a->valid_sample_count == 4, "A denominator is its valid count");
    check(segment_a->invalid_record_count == 2, "A invalid count");
    check(segment_a->digit_counts[1] == 4, "A keeps digit one separate");
    check(segment_b->valid_sample_count == 1, "B tiny sample");
    check(segment_b->sample_status == "tiny", "B is tiny");
    check(report.first_invalid.present && report.first_invalid.position == 4,
          "first invalid is zero at position four");
    check(report.first_invalid.segment_id == "A", "first invalid segment");
}

void test_segment_identity_and_merge() {
    Policy policy;
    policy.digit_share_limit = 0.50;
    policy.mad_limit = 0.20;
    policy.chi_square_test = false;

    AuditAccumulator left(policy, "default");
    AuditAccumulator right(policy, "default");

    // Segment A is strongly biased to digit 3. Explicit global positions make
    // shard order irrelevant to the first anomaly location.
    for (uint64_t i = 0; i < 12; ++i) {
        std::string segment = "A";
        std::string amount = "3" + std::to_string(i);
        RecordInput r;
        r.segment_id = segment;
        r.amount = amount;
        r.source = "unit";
        r.ordinal = i;
        r.line = i + 1;
        r.has_explicit_position = true;
        r.explicit_position = i + 100;
        left.add_record(r);
    }
    for (uint64_t i = 0; i < 9; ++i) {
        std::string segment = "B";
        std::string amount = std::to_string(i + 1) + "00";
        RecordInput r;
        r.segment_id = segment;
        r.amount = amount;
        r.source = "unit";
        r.ordinal = i + 20;
        r.line = i + 21;
        r.has_explicit_position = true;
        r.explicit_position = i + 200;
        right.add_record(r);
    }

    AuditAccumulator merged(policy, "default");
    merged.merge_from(left);
    merged.merge_from(right);
    auto merged_report = merged.finish();

    AuditAccumulator whole(policy, "default");
    for (uint64_t i = 0; i < 12; ++i) {
        std::string segment = "A";
        std::string amount = "3" + std::to_string(i);
        RecordInput r;
        r.segment_id = segment;
        r.amount = amount;
        r.source = "unit";
        r.ordinal = i;
        r.line = i + 1;
        r.has_explicit_position = true;
        r.explicit_position = i + 100;
        whole.add_record(r);
    }
    for (uint64_t i = 0; i < 9; ++i) {
        std::string segment = "B";
        std::string amount = std::to_string(i + 1) + "00";
        RecordInput r;
        r.segment_id = segment;
        r.amount = amount;
        r.source = "unit";
        r.ordinal = i + 20;
        r.line = i + 21;
        r.has_explicit_position = true;
        r.explicit_position = i + 200;
        whole.add_record(r);
    }
    auto whole_report = whole.finish();

    check(merged_report.record_count == whole_report.record_count,
          "merged record count");
    check(merged_report.valid_sample_count == whole_report.valid_sample_count,
          "merged valid count");
    check(merged_report.digit_counts == whole_report.digit_counts,
          "merged fixed digit counts");
    check(merged_report.segments.size() == whole_report.segments.size(),
          "merged segment count");
    check(merged_report.suspicious_segments.size() == 1,
          "only biased A is suspicious");
    check(merged_report.suspicious_segments[0].segment_id == "A",
          "suspicious identity is A");
    check(merged_report.first_distribution_anomaly.present,
          "first distribution anomaly exists");
    check(merged_report.first_distribution_anomaly.position == 100,
          "earliest A anomaly uses global explicit position");
    check(merged_report.first_distribution_anomaly.digit == 3,
          "first anomaly digit is three");

    AuditAccumulator reversed(policy, "default");
    reversed.merge_from(right);
    reversed.merge_from(left);
    auto reversed_report = reversed.finish();
    check(reversed_report.suspicious_segments[0].segment_id == "A",
          "merge order does not change suspicious identity");
    check(reversed_report.first_distribution_anomaly.position == 100,
          "merge order does not change first anomaly");
}

void test_empty_report() {
    AuditAccumulator audit;
    auto report = audit.finish();
    check(report.record_count == 0, "empty records");
    check(report.valid_sample_count == 0, "empty valid samples");
    check(report.segments.empty(), "no segments");
    check(report.suspicious_segments.empty(), "no suspicious segments");
    check(!report.first_anomaly.present, "no first anomaly");
    check(report.overall.sample_status == "empty", "overall empty status");
    check(report.overall.mad == 0.0, "empty MAD is zero");
    check(report.overall.chi_square_p_value == 1.0, "empty p value is one");
}

void test_chi_square_survival() {
    // df=8, 0.05 critical value is approximately 15.5073.
    check(std::abs(lda::chi_square_survival_df8(15.5073) - 0.05) < 1e-4,
          "chi-square survival critical value");
    check(lda::chi_square_survival_df8(0.0) == 1.0, "zero statistic p=1");
}

}  // namespace

int main() {
    test_leading_digit_lexical_edges();
    test_counts_denominators_and_duplicates();
    test_segment_identity_and_merge();
    test_empty_report();
    test_chi_square_survival();
    std::cout << "leading-digit-audit C++ checks: " << checks
              << " passed\n";
    return 0;
}
