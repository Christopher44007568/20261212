#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <ostream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <unordered_map>
#include <vector>

namespace lda {

inline constexpr int kDigitCount = 9;
inline constexpr uint64_t kNoPosition = std::numeric_limits<uint64_t>::max();

struct Policy {
    // Nigrini's Benford MAD non-conformity boundary.
    double mad_limit = 0.015;

    // A single digit's observed share may not move by this effect size.
    double digit_share_limit = 0.10;

    // Chi-square test on eight degrees of freedom.
    double chi_square_alpha = 0.05;
    bool chi_square_test = true;

    // Samples below this size are reported as tiny but are still audited.
    uint64_t tiny_sample_limit = 30;
};

struct LeadingDigitResult {
    bool valid = false;
    int digit = 0;
    std::string error;
};

// Extract the first significant decimal digit without converting the amount
// to floating point. Decimal exponents and arbitrary-length mantissas do not
// overflow or change the result through ten-power scaling.
inline LeadingDigitResult leading_digit(std::string_view input) {
    size_t begin = 0;
    while (begin < input.size() &&
           std::isspace(static_cast<unsigned char>(input[begin]))) {
        ++begin;
    }
    size_t end = input.size();
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(input[end - 1]))) {
        --end;
    }

    if (begin == end) {
        return {false, 0, "missing_amount"};
    }

    size_t i = begin;
    if (input[i] == '+' || input[i] == '-') {
        ++i;
    }

    bool mantissa_digit = false;
    int first_significant = 0;

    while (i < end && input[i] >= '0' && input[i] <= '9') {
        mantissa_digit = true;
        if (first_significant == 0 && input[i] != '0') {
            first_significant = input[i] - '0';
        }
        ++i;
    }

    if (i < end && input[i] == '.') {
        ++i;
        while (i < end && input[i] >= '0' && input[i] <= '9') {
            mantissa_digit = true;
            if (first_significant == 0 && input[i] != '0') {
                first_significant = input[i] - '0';
            }
            ++i;
        }
    }

    if (!mantissa_digit) {
        return {false, 0, "invalid_decimal_syntax"};
    }

    if (i < end && (input[i] == 'e' || input[i] == 'E')) {
        ++i;
        if (i < end && (input[i] == '+' || input[i] == '-')) {
            ++i;
        }

        size_t exponent_begin = i;
        while (i < end && input[i] >= '0' && input[i] <= '9') {
            ++i;
        }
        if (i == exponent_begin) {
            return {false, 0, "invalid_exponent"};
        }
    }

    if (i != end) {
        return {false, 0, "invalid_decimal_syntax"};
    }

    if (first_significant == 0) {
        return {false, 0, "zero_amount_without_leading_digit"};
    }

    return {true, first_significant, {}};
}

inline double benford_expected_share(int digit) {
    return std::log10(1.0 + 1.0 / static_cast<double>(digit));
}

// Survival function for chi-square with eight degrees of freedom. For k=8,
// the upper incomplete gamma has the finite form
// Q(4, x/2) = exp(-x/2) * sum_{j=0..3} (x/2)^j / j!.
inline double chi_square_survival_df8(double statistic) {
    if (!std::isfinite(statistic) || statistic <= 0.0) {
        return 1.0;
    }
    double y = statistic / 2.0;
    double term = std::exp(-y);
    double sum = term;
    for (int j = 1; j <= 3; ++j) {
        term *= y / static_cast<double>(j);
        sum += term;
    }
    return std::clamp(sum, 0.0, 1.0);
}

struct Location {
    bool present = false;
    std::string kind;
    uint64_t position = 0;
    uint64_t line = 0;
    std::string source;
    std::string record_id;
    std::string segment_id;
    int digit = 0;
    std::string reason;
};

struct FirstMark {
    uint64_t position = kNoPosition;
    uint64_t line = 0;
    std::string source;
    std::string record_id;
    std::string segment_id;

    bool earlier_than(uint64_t candidate_position, uint64_t candidate_line,
                      std::string_view candidate_source,
                      std::string_view candidate_record_id) const {
        if (position != kNoPosition && position != candidate_position) {
            return candidate_position < position;
        }
        if (line != candidate_line) {
            return candidate_line < line;
        }
        int source_compare = candidate_source.compare(source);
        if (source_compare != 0) {
            return source_compare < 0;
        }
        return candidate_record_id.compare(record_id) < 0;
    }

    void assign(uint64_t candidate_position, uint64_t candidate_line,
                std::string_view candidate_source,
                std::string_view candidate_record_id) {
        position = candidate_position;
        line = candidate_line;
        source.assign(candidate_source);
        record_id.assign(candidate_record_id);
    }
};

struct SegmentState {
    std::string id;
    uint64_t record_count = 0;
    uint64_t valid_count = 0;
    uint64_t invalid_count = 0;
    std::array<uint64_t, 10> digit_counts{};
    std::array<FirstMark, 10> first_digit{};
    FirstMark first_invalid;
    FirstMark first_record;
};

inline bool mark_earlier(const FirstMark& candidate, const FirstMark& current) {
    if (candidate.position != current.position) {
        return candidate.position < current.position;
    }
    if (candidate.line != current.line) {
        return candidate.line < current.line;
    }
    int source_compare = candidate.source.compare(current.source);
    if (source_compare != 0) {
        return source_compare < 0;
    }
    return candidate.record_id.compare(current.record_id) < 0;
}

struct DigitAudit {
    int digit = 0;
    uint64_t count = 0;
    double expected_count = 0.0;
    double count_deviation = 0.0;
    double observed_share = 0.0;
    double expected_share = 0.0;
    double share_deviation = 0.0;
    double absolute_share_deviation = 0.0;
    double standardized_residual = 0.0;
};

struct SegmentAudit {
    std::string segment_id;
    uint64_t record_count = 0;
    uint64_t valid_sample_count = 0;
    uint64_t invalid_record_count = 0;
    std::array<uint64_t, 10> digit_counts{};
    std::vector<DigitAudit> digits;
    double mad = 0.0;
    double max_abs_share_deviation = 0.0;
    int max_share_deviation_digit = 1;
    double chi_square = 0.0;
    double chi_square_p_value = 1.0;
    std::string sample_status = "empty";
    bool suspicious = false;
    double severity_score = 0.0;
    std::vector<std::string> triggered_rules;
    Location first_anomaly;
    Location first_invalid;
    Location first_record;
};

struct AuditReport {
    std::string schema = "leading-digit-audit/1.0";
    Policy policy;
    uint64_t record_count = 0;
    uint64_t valid_sample_count = 0;
    uint64_t invalid_record_count = 0;
    uint64_t segment_count = 0;
    uint64_t retained_record_count = 0;
    std::array<uint64_t, 10> digit_counts{};
    std::vector<DigitAudit> digits;
    SegmentAudit overall;
    std::vector<SegmentAudit> segments;
    std::vector<SegmentAudit> suspicious_segments;
    Location first_anomaly;
    Location first_distribution_anomaly;
    Location first_invalid;
};

struct RecordInput {
    std::string_view segment_id;
    std::string_view amount;
    std::string_view record_id;
    std::string_view source;
    uint64_t ordinal = 0;
    uint64_t line = 0;
    bool has_explicit_position = false;
    uint64_t explicit_position = 0;
};

class AuditAccumulator {
public:
    AuditAccumulator() : AuditAccumulator(Policy{}, "__UNSEGMENTED__") {}

    explicit AuditAccumulator(Policy policy, std::string default_segment)
        : policy_(policy), default_segment_(std::move(default_segment)) {}

    void add_record(const RecordInput& record) {
        ++record_count_;

        const uint64_t position = record.has_explicit_position
                                      ? record.explicit_position
                                      : record.ordinal;
        const std::string segment_id = record.segment_id.empty()
                                           ? default_segment_
                                           : std::string(record.segment_id);

        SegmentState& segment = segments_[segment_id];
        if (segment.id.empty()) {
            segment.id = segment_id;
        }
        ++segment.record_count;

        if (segment.first_record.position == kNoPosition ||
            segment.first_record.earlier_than(position, record.line,
                                              record.source, record.record_id)) {
            segment.first_record.assign(position, record.line, record.source,
                                        record.record_id);
        }

        LeadingDigitResult leading = leading_digit(record.amount);
        if (!leading.valid) {
            ++invalid_record_count_;
            ++segment.invalid_count;
            if (segment.first_invalid.position == kNoPosition ||
                segment.first_invalid.earlier_than(position, record.line,
                                                   record.source,
                                                   record.record_id)) {
                segment.first_invalid.assign(position, record.line,
                                             record.source, record.record_id);
            }
            if (global_first_invalid_.position == kNoPosition ||
                global_first_invalid_.earlier_than(position, record.line,
                                                   record.source,
                                                   record.record_id)) {
                global_first_invalid_.assign(position, record.line,
                                             record.source, record.record_id);
                global_first_invalid_.segment_id = segment_id;
            }
            return;
        }

        ++valid_sample_count_;
        ++segment.valid_count;
        ++total_digit_counts_[leading.digit];
        ++segment.digit_counts[leading.digit];

        FirstMark& global_mark = global_first_digit_[leading.digit];
        if (global_mark.position == kNoPosition ||
            global_mark.earlier_than(position, record.line, record.source,
                                     record.record_id)) {
            global_mark.assign(position, record.line, record.source,
                               record.record_id);
        }

        FirstMark& segment_mark = segment.first_digit[leading.digit];
        if (segment_mark.position == kNoPosition ||
            segment_mark.earlier_than(position, record.line, record.source,
                                     record.record_id)) {
            segment_mark.assign(position, record.line, record.source,
                                record.record_id);
        }
    }

    void merge_from(const AuditAccumulator& other) {
        policy_ = other.policy_;
        record_count_ += other.record_count_;
        valid_sample_count_ += other.valid_sample_count_;
        invalid_record_count_ += other.invalid_record_count_;
        for (int digit = 1; digit <= kDigitCount; ++digit) {
            total_digit_counts_[digit] += other.total_digit_counts_[digit];
            merge_mark(global_first_digit_[digit], other.global_first_digit_[digit]);
        }
        merge_mark(global_first_invalid_, other.global_first_invalid_);

        for (const auto& [id, other_segment] : other.segments_) {
            SegmentState& target = segments_[id];
            if (target.id.empty()) {
                target.id = id;
            }
            target.record_count += other_segment.record_count;
            target.valid_count += other_segment.valid_count;
            target.invalid_count += other_segment.invalid_count;
            for (int digit = 1; digit <= kDigitCount; ++digit) {
                target.digit_counts[digit] += other_segment.digit_counts[digit];
                merge_mark(target.first_digit[digit],
                           other_segment.first_digit[digit]);
            }
            merge_mark(target.first_invalid, other_segment.first_invalid);
            merge_mark(target.first_record, other_segment.first_record);
        }
    }

    AuditReport finish() const {
        AuditReport report;
        report.policy = policy_;
        report.record_count = record_count_;
        report.valid_sample_count = valid_sample_count_;
        report.invalid_record_count = invalid_record_count_;
        report.segment_count = segments_.size();
        report.digit_counts = total_digit_counts_;
        report.retained_record_count = 0;

        SegmentState overall_state;
        overall_state.id = "__OVERALL__";
        overall_state.record_count = record_count_;
        overall_state.valid_count = valid_sample_count_;
        overall_state.invalid_count = invalid_record_count_;
        overall_state.digit_counts = total_digit_counts_;
        overall_state.first_digit = global_first_digit_;
        overall_state.first_invalid = global_first_invalid_;
        if (global_first_digit_[1].position != kNoPosition) {
            overall_state.first_record = global_first_digit_[1];
            for (int digit = 2; digit <= 9; ++digit) {
                if (global_first_digit_[digit].position != kNoPosition &&
                    overall_state.first_record.earlier_than(
                        global_first_digit_[digit].position,
                        global_first_digit_[digit].line,
                        global_first_digit_[digit].source,
                        global_first_digit_[digit].record_id)) {
                    overall_state.first_record = global_first_digit_[digit];
                }
            }
        }
        report.overall = evaluate_segment(overall_state, policy_, true);
        report.digits = report.overall.digits;

        report.segments.reserve(segments_.size());
        for (const auto& [id, state] : segments_) {
            report.segments.push_back(evaluate_segment(state, policy_, false));
        }
        std::sort(report.segments.begin(), report.segments.end(),
                  [](const SegmentAudit& left, const SegmentAudit& right) {
                      return left.segment_id < right.segment_id;
                  });

        for (const SegmentAudit& segment : report.segments) {
            if (segment.suspicious) {
                report.suspicious_segments.push_back(segment);
            }
        }
        std::sort(report.suspicious_segments.begin(),
                  report.suspicious_segments.end(),
                  [](const SegmentAudit& left, const SegmentAudit& right) {
                      if (left.severity_score != right.severity_score) {
                          return left.severity_score > right.severity_score;
                      }
                      if (left.chi_square != right.chi_square) {
                          return left.chi_square > right.chi_square;
                      }
                      return left.segment_id < right.segment_id;
                  });

        if (global_first_invalid_.position != kNoPosition) {
            report.first_invalid = make_location(global_first_invalid_,
                                                 global_first_invalid_.segment_id, 0,
                                                 "invalid_record");
            report.first_invalid.reason = "invalid_or_unparseable_amount";
        }

        for (const SegmentAudit& segment : report.suspicious_segments) {
            if (segment.first_anomaly.present &&
                (!report.first_distribution_anomaly.present ||
                 location_earlier(segment.first_anomaly,
                                  report.first_distribution_anomaly))) {
                report.first_distribution_anomaly = segment.first_anomaly;
            }
        }

        if (report.first_invalid.present &&
            (!report.first_distribution_anomaly.present ||
             location_earlier(report.first_invalid,
                              report.first_distribution_anomaly))) {
            report.first_anomaly = report.first_invalid;
        } else {
            report.first_anomaly = report.first_distribution_anomaly;
        }

        return report;
    }

    uint64_t record_count() const { return record_count_; }
    uint64_t valid_sample_count() const { return valid_sample_count_; }
    uint64_t invalid_record_count() const { return invalid_record_count_; }

private:
    static void merge_mark(FirstMark& target, const FirstMark& source) {
        if (source.position == kNoPosition) {
            return;
        }
        if (target.position == kNoPosition ||
            target.earlier_than(source.position, source.line, source.source,
                                target.record_id)) {
            target = source;
        }
    }

    static bool location_earlier(const Location& candidate,
                                 const Location& current) {
        return std::tie(candidate.position, candidate.line, candidate.source,
                         candidate.record_id) <
               std::tie(current.position, current.line, current.source,
                        current.record_id);
    }

    static Location make_location(const FirstMark& mark,
                                  std::string segment_id, int digit,
                                  std::string kind) {
        Location location;
        location.present = mark.position != kNoPosition;
        location.kind = std::move(kind);
        location.position = mark.position == kNoPosition ? 0 : mark.position;
        location.line = mark.line;
        location.source = mark.source;
        location.record_id = mark.record_id;
        location.segment_id = std::move(segment_id);
        location.digit = digit;
        return location;
    }

    SegmentAudit evaluate_segment(const SegmentState& state,
                                  const Policy& policy, bool overall) const {
        SegmentAudit audit;
        audit.segment_id = state.id;
        audit.record_count = state.record_count;
        audit.valid_sample_count = state.valid_count;
        audit.invalid_record_count = state.invalid_count;
        audit.digit_counts = state.digit_counts;

        if (state.first_record.position != kNoPosition) {
            audit.first_record = make_location(state.first_record, state.id, 0,
                                               "record");
        }
        if (state.first_invalid.position != kNoPosition) {
            audit.first_invalid = make_location(state.first_invalid, state.id, 0,
                                                "invalid_record");
            audit.first_invalid.reason = "invalid_or_unparseable_amount";
        }

        const double n = static_cast<double>(state.valid_count);
        double mad_sum = 0.0;

        for (int digit = 1; digit <= kDigitCount; ++digit) {
            DigitAudit item;
            item.digit = digit;
            item.count = state.digit_counts[digit];
            item.expected_share = benford_expected_share(digit);
            item.expected_count = n * item.expected_share;
            item.count_deviation = static_cast<double>(item.count) -
                                   item.expected_count;
            item.observed_share = state.valid_count == 0
                                       ? 0.0
                                       : static_cast<double>(item.count) / n;
            item.share_deviation = item.observed_share - item.expected_share;
            item.absolute_share_deviation = std::abs(item.share_deviation);
            const double variance = item.expected_count *
                                     (1.0 - item.expected_share);
            item.standardized_residual =
                variance > 0.0 ? item.count_deviation / std::sqrt(variance)
                                : 0.0;
            mad_sum += item.absolute_share_deviation;

            audit.digits.push_back(item);
            if (item.absolute_share_deviation >
                audit.max_abs_share_deviation) {
                audit.max_abs_share_deviation =
                    item.absolute_share_deviation;
                audit.max_share_deviation_digit = digit;
            }

            if (state.valid_count > 0 && item.expected_count > 0.0) {
                audit.chi_square += item.count_deviation *
                                    item.count_deviation /
                                    item.expected_count;
            }
        }

        audit.mad = state.valid_count == 0 ? 0.0 : mad_sum / kDigitCount;
        audit.chi_square_p_value = chi_square_survival_df8(audit.chi_square);

        if (state.valid_count == 0) {
            audit.sample_status = "empty";
        } else if (state.valid_count < policy.tiny_sample_limit) {
            audit.sample_status = "tiny";
        } else {
            audit.sample_status = "adequate";
        }

        if (state.valid_count > 0) {
            if (audit.mad > policy.mad_limit) {
                audit.triggered_rules.push_back(
                    "mad_gt_" + format_threshold(policy.mad_limit));
            }
            if (audit.max_abs_share_deviation >= policy.digit_share_limit) {
                audit.triggered_rules.push_back(
                    "max_digit_share_deviation_ge_" +
                    format_threshold(policy.digit_share_limit));
            }
            if (policy.chi_square_test &&
                audit.chi_square_p_value < policy.chi_square_alpha) {
                audit.triggered_rules.push_back(
                    "chi_square_p_lt_" +
                    format_threshold(policy.chi_square_alpha));
            }
        }

        audit.suspicious = !audit.triggered_rules.empty() && !overall;
        audit.severity_score = audit.max_abs_share_deviation;

        if (audit.suspicious) {
            std::vector<int> anomaly_digits;
            for (const DigitAudit& item : audit.digits) {
                if (item.absolute_share_deviation >=
                    policy.digit_share_limit) {
                    anomaly_digits.push_back(item.digit);
                }
            }
            if (anomaly_digits.empty()) {
                anomaly_digits.push_back(audit.max_share_deviation_digit);
            }

            const FirstMark* earliest = nullptr;
            int earliest_digit = 0;
            for (int digit : anomaly_digits) {
                const FirstMark& mark = state.first_digit[digit];
                if (mark.position == kNoPosition) {
                    continue;
                }
                if (earliest == nullptr || mark_earlier(mark, *earliest)) {
                    earliest = &mark;
                    earliest_digit = digit;
                }
            }

            if (earliest != nullptr) {
                audit.first_anomaly = make_location(
                    *earliest, state.id, earliest_digit,
                    "leading_digit_deviation");
                audit.first_anomaly.reason =
                    join_rules(audit.triggered_rules);
            } else if (state.first_record.position != kNoPosition) {
                audit.first_anomaly = audit.first_record;
                audit.first_anomaly.kind = "leading_digit_deviation";
                audit.first_anomaly.digit = audit.max_share_deviation_digit;
                audit.first_anomaly.reason = join_rules(audit.triggered_rules);
            }
        }

        return audit;
    }

    static std::string format_double(double value) {
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), "%.17g", value);
        return buffer;
    }

    static std::string format_threshold(double value) {
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), "%.12g", value);
        return buffer;
    }

    static std::string join_rules(const std::vector<std::string>& rules) {
        std::string result;
        for (size_t i = 0; i < rules.size(); ++i) {
            if (i) {
                result += "|";
            }
            result += rules[i];
        }
        return result;
    }

    Policy policy_;
    std::string default_segment_;
    uint64_t record_count_ = 0;
    uint64_t valid_sample_count_ = 0;
    uint64_t invalid_record_count_ = 0;
    std::array<uint64_t, 10> total_digit_counts_{};
    std::array<FirstMark, 10> global_first_digit_{};
    FirstMark global_first_invalid_;
    std::unordered_map<std::string, SegmentState> segments_;
};

inline void write_json_string(std::ostream& out, std::string_view value) {
    out << '"';
    for (unsigned char c : value) {
        switch (c) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 0x20) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
                    out << buffer;
                } else {
                    out << static_cast<char>(c);
                }
        }
    }
    out << '"';
}

inline void write_json_number(std::ostream& out, double value) {
    if (!std::isfinite(value)) {
        out << "null";
        return;
    }
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    out << buffer;
}

inline void write_location_json(std::ostream& out, const Location& location,
                               const std::string& indent) {
    if (!location.present) {
        out << "null";
        return;
    }
    out << "{\n" << indent << "  \"kind\": ";
    write_json_string(out, location.kind);
    out << ",\n" << indent << "  \"position\": " << location.position;
    out << ",\n" << indent << "  \"line\": " << location.line;
    out << ",\n" << indent << "  \"source\": ";
    write_json_string(out, location.source);
    out << ",\n" << indent << "  \"record_id\": ";
    write_json_string(out, location.record_id);
    out << ",\n" << indent << "  \"segment_id\": ";
    write_json_string(out, location.segment_id);
    out << ",\n" << indent << "  \"digit\": " << location.digit;
    out << ",\n" << indent << "  \"reason\": ";
    write_json_string(out, location.reason);
    out << '\n' << indent << '}';
}

inline void write_digit_audit_json(std::ostream& out, const DigitAudit& digit,
                                  const std::string& indent) {
    out << "{\n" << indent << "  \"digit\": " << digit.digit;
    out << ",\n" << indent << "  \"count\": " << digit.count;
    out << ",\n" << indent << "  \"expected_count\": ";
    write_json_number(out, digit.expected_count);
    out << ",\n" << indent << "  \"count_deviation\": ";
    write_json_number(out, digit.count_deviation);
    out << ",\n" << indent << "  \"observed_share\": ";
    write_json_number(out, digit.observed_share);
    out << ",\n" << indent << "  \"expected_share\": ";
    write_json_number(out, digit.expected_share);
    out << ",\n" << indent << "  \"share_deviation\": ";
    write_json_number(out, digit.share_deviation);
    out << ",\n" << indent << "  \"absolute_share_deviation\": ";
    write_json_number(out, digit.absolute_share_deviation);
    out << ",\n" << indent << "  \"standardized_residual\": ";
    write_json_number(out, digit.standardized_residual);
    out << '\n' << indent << '}';
}

inline void write_segment_audit_json(std::ostream& out,
                                     const SegmentAudit& segment,
                                     const std::string& indent) {
    out << "{\n" << indent << "  \"segment_id\": ";
    write_json_string(out, segment.segment_id);
    out << ",\n" << indent << "  \"record_count\": " << segment.record_count;
    out << ",\n" << indent << "  \"valid_sample_count\": "
        << segment.valid_sample_count;
    out << ",\n" << indent << "  \"invalid_record_count\": "
        << segment.invalid_record_count;
    out << ",\n" << indent << "  \"digit_counts\": [";
    for (int digit = 1; digit <= kDigitCount; ++digit) {
        if (digit > 1) out << ", ";
        out << segment.digit_counts[digit];
    }
    out << "],\n" << indent << "  \"digits\": [";
    for (size_t i = 0; i < segment.digits.size(); ++i) {
        if (i) out << ",\n" << indent << "  ";
        write_digit_audit_json(out, segment.digits[i], indent + "  ");
    }
    out << "],\n" << indent << "  \"mad\": ";
    write_json_number(out, segment.mad);
    out << ",\n" << indent << "  \"max_abs_share_deviation\": ";
    write_json_number(out, segment.max_abs_share_deviation);
    out << ",\n" << indent << "  \"max_share_deviation_digit\": "
        << segment.max_share_deviation_digit;
    out << ",\n" << indent << "  \"chi_square\": ";
    write_json_number(out, segment.chi_square);
    out << ",\n" << indent << "  \"chi_square_p_value\": ";
    write_json_number(out, segment.chi_square_p_value);
    out << ",\n" << indent << "  \"sample_status\": ";
    write_json_string(out, segment.sample_status);
    out << ",\n" << indent << "  \"suspicious\": "
        << (segment.suspicious ? "true" : "false");
    out << ",\n" << indent << "  \"severity_score\": ";
    write_json_number(out, segment.severity_score);
    out << ",\n" << indent << "  \"triggered_rules\": [";
    for (size_t i = 0; i < segment.triggered_rules.size(); ++i) {
        if (i) out << ", ";
        write_json_string(out, segment.triggered_rules[i]);
    }
    out << "],\n" << indent << "  \"first_anomaly\": ";
    write_location_json(out, segment.first_anomaly, indent + "  ");
    out << ",\n" << indent << "  \"first_invalid\": ";
    write_location_json(out, segment.first_invalid, indent + "  ");
    out << ",\n" << indent << "  \"first_record\": ";
    write_location_json(out, segment.first_record, indent + "  ");
    out << '\n' << indent << '}';
}

inline void write_report_json(std::ostream& out, const AuditReport& report) {
    out << "{\n";
    out << "  \"schema\": ";
    write_json_string(out, report.schema);
    out << ",\n  \"policy\": {\n";
    out << "    \"mad_limit\": ";
    write_json_number(out, report.policy.mad_limit);
    out << ",\n    \"digit_share_limit\": ";
    write_json_number(out, report.policy.digit_share_limit);
    out << ",\n    \"chi_square_alpha\": ";
    write_json_number(out, report.policy.chi_square_alpha);
    out << ",\n    \"chi_square_test\": "
        << (report.policy.chi_square_test ? "true" : "false");
    out << ",\n    \"tiny_sample_limit\": "
        << report.policy.tiny_sample_limit;
    out << "\n  },\n";
    out << "  \"record_count\": " << report.record_count << ",\n";
    out << "  \"valid_sample_count\": " << report.valid_sample_count << ",\n";
    out << "  \"invalid_record_count\": " << report.invalid_record_count
        << ",\n";
    out << "  \"segment_count\": " << report.segment_count << ",\n";
    out << "  \"retained_record_count\": " << report.retained_record_count
        << ",\n";
    out << "  \"digit_counts\": {";
    for (int digit = 1; digit <= kDigitCount; ++digit) {
        if (digit > 1) out << ", ";
        out << '"' << digit << "\": " << report.digit_counts[digit];
    }
    out << "},\n";

    out << "  \"overall\": ";
    write_segment_audit_json(out, report.overall, "  ");
    out << ",\n  \"digits\": [";
    for (size_t i = 0; i < report.digits.size(); ++i) {
        if (i) out << ",\n  ";
        write_digit_audit_json(out, report.digits[i], "    ");
    }
    out << "],\n";

    out << "  \"segments\": [";
    for (size_t i = 0; i < report.segments.size(); ++i) {
        if (i) out << ",\n  ";
        write_segment_audit_json(out, report.segments[i], "    ");
    }
    out << "],\n";

    out << "  \"suspicious_segments\": [";
    for (size_t i = 0; i < report.suspicious_segments.size(); ++i) {
        if (i) out << ",\n  ";
        write_segment_audit_json(out, report.suspicious_segments[i], "    ");
    }
    out << "],\n";

    out << "  \"first_anomaly\": ";
    write_location_json(out, report.first_anomaly, "  ");
    out << ",\n  \"first_distribution_anomaly\": ";
    write_location_json(out, report.first_distribution_anomaly, "  ");
    out << ",\n  \"first_invalid\": ";
    write_location_json(out, report.first_invalid, "  ");
    out << "\n}\n";
}

}  // namespace lda
