#include "poisson_stream/poisson.hpp"

#include <limits>
#include <sstream>

namespace poisson_stream {
namespace {

std::string quote(const std::string& value) {
    std::ostringstream output;
    output << '"';
    for (const unsigned char character : value) {
        switch (character) {
            case '"': output << "\\\""; break;
            case '\\': output << "\\\\"; break;
            case '\b': output << "\\b"; break;
            case '\f': output << "\\f"; break;
            case '\n': output << "\\n"; break;
            case '\r': output << "\\r"; break;
            case '\t': output << "\\t"; break;
            default:
                if (character < 0x20) {
                    constexpr char digits[] = "0123456789abcdef";
                    output << "\\u00" << digits[character >> 4]
                           << digits[character & 15];
                } else {
                    output << static_cast<char>(character);
                }
        }
    }
    output << '"';
    return output.str();
}

std::string vector_json(const std::vector<Real>& values) {
    std::ostringstream output;
    output << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) output << ',';
        output << format_real(values[i]);
    }
    output << ']';
    return output.str();
}

std::string strings_json(const std::vector<std::string>& values) {
    std::ostringstream output;
    output << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) output << ',';
        output << quote(values[i]);
    }
    output << ']';
    return output.str();
}

std::string row_json(const RowResult& row) {
    std::ostringstream output;
    output << "{\"id\":" << quote(row.id)
           << ",\"feature_score\":" << format_real(row.feature_score)
           << ",\"offset\":" << format_real(row.offset)
           << ",\"linear_predictor\":"
           << format_real(row.linear_predictor)
           << ",\"mean\":" << format_real(row.mean)
           << ",\"log_likelihood\":" << format_real(row.log_likelihood)
           << ",\"gradient_factor\":" << format_real(row.gradient_factor)
           << ",\"gradient\":" << vector_json(row.gradient)
           << ",\"offset_derived_from_exposure\":"
           << (row.offset_derived_from_exposure ? "true" : "false")
           << ",\"zero_exposure\":"
           << (row.zero_exposure ? "true" : "false") << '}';
    return output.str();
}

}  // namespace

std::string batch_to_json(const BatchResult& result) {
    std::ostringstream output;
    output << "{\"schema\":" << quote(result.schema)
           << ",\"dim\":" << result.dim
           << ",\"shard_id\":" << quote(result.shard_id)
           << ",\"update_number\":";
    if (result.update_number == std::numeric_limits<std::uint64_t>::max()) {
        output << "-1";
    } else {
        output << result.update_number;
    }
    output << ",\"observation_count\":" << result.observation_count
           << ",\"effective_observation_count\":"
           << result.effective_observation_count
           << ",\"zero_event_count\":" << result.zero_event_count
           << ",\"zero_exposure_count\":" << result.zero_exposure_count
           << ",\"invalid_zero_exposure_positive_count\":"
           << result.invalid_zero_exposure_positive_count
           << ",\"count_sum\":" << format_real(result.count_sum)
           << ",\"exposure_sum\":" << format_real(result.exposure_sum)
           << ",\"log_likelihood_sum\":"
           << format_real(result.log_likelihood_sum)
           << ",\"negative_log_likelihood_sum\":"
           << format_real(result.negative_log_likelihood_sum)
           << ",\"gradient_sum\":" << vector_json(result.gradient_sum)
           << ",\"gradient_mean\":" << vector_json(result.gradient_mean)
           << ",\"offset_fingerprint\":"
           << quote(result.offset_fingerprint)
           << ",\"offset_complete\":"
           << (result.offset_complete ? "true" : "false")
           << ",\"rows\":[";
    for (std::size_t i = 0; i < result.rows.size(); ++i) {
        if (i != 0) output << ',';
        output << row_json(result.rows[i]);
    }
    output << "]}";
    return output.str();
}

std::string step_to_json(const StepResult& result) {
    std::ostringstream output;
    output << "{\"schema\":" << quote(result.schema)
           << ",\"update_number\":" << result.update_number
           << ",\"applied\":" << (result.applied ? "true" : "false")
           << ",\"empty_step\":" << (result.empty_step ? "true" : "false")
           << ",\"learning_rate\":" << format_real(result.learning_rate)
           << ",\"l2\":" << format_real(result.l2)
           << ",\"observation_count\":" << result.observation_count
           << ",\"effective_observation_count\":"
           << result.effective_observation_count
           << ",\"zero_event_count\":" << result.zero_event_count
           << ",\"zero_exposure_count\":" << result.zero_exposure_count
           << ",\"count_sum\":" << format_real(result.count_sum)
           << ",\"exposure_sum\":" << format_real(result.exposure_sum)
           << ",\"log_likelihood_sum\":"
           << format_real(result.log_likelihood_sum)
           << ",\"negative_log_likelihood_sum\":"
           << format_real(result.negative_log_likelihood_sum)
           << ",\"beta_before\":" << vector_json(result.beta_before)
           << ",\"beta_after\":" << vector_json(result.beta_after)
           << ",\"gradient_sum\":" << vector_json(result.gradient_sum)
           << ",\"gradient_mean\":" << vector_json(result.gradient_mean)
           << ",\"regularized_gradient_mean\":"
           << vector_json(result.regularized_gradient_mean)
           << ",\"shard_ids\":" << strings_json(result.shard_ids)
           << ",\"offset_fingerprint\":"
           << quote(result.offset_fingerprint) << '}';
    return output.str();
}

}  // namespace poisson_stream
