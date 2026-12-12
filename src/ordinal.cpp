#include "cumulative_link/ordinal.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <utility>

namespace cumulative_link {

namespace {

using real = long double;

constexpr real kPi = 3.141592653589793238462643383279502884L;
constexpr real kSqrt2 = 1.414213562373095048801688724209698079L;
constexpr real kInvSqrt2 = 0.707106781186547524400844362104849039L;
constexpr double kInvSqrt2Double = 0.707106781186547524400844362104849039;
constexpr real kInvSqrt2Pi = 0.398942280401432677939946059934381868L;
constexpr real kSqrt2Pi = 2.506628274631000502415765284811045253L;
constexpr real kLog2Pi = 1.837877066409345483560659472811235279L;
constexpr real kTiny = 1.0e-4930L;

bool finite_real(real value) {
#if defined(__FAST_MATH__)
    return std::isfinite(static_cast<double>(value));
#else
    return std::isfinite(value);
#endif
}

real clamp01(real value) {
    if (value < 0.0L) return 0.0L;
    if (value > 1.0L) return 1.0L;
    return value;
}

real log1pexp(real value) {
    if (value > 0.0L) return value + std::log1p(std::exp(-value));
    return std::log1p(std::exp(value));
}

real normal_logcdf(real z) {
    if (z >= -38.0L) {
        const real value = 0.5L * std::erfc(-z * kInvSqrt2);
        if (value > 0.0L) return std::log(value);
    }
    // Mills-ratio asymptotic, written in terms of positive x=-z.
    const real x = -z;
    const real inv2 = 1.0L / (x * x);
    real series = 1.0L - inv2;
    series += 3.0L * inv2 * inv2;
    series -= 15.0L * inv2 * inv2 * inv2;
    series += 105.0L * inv2 * inv2 * inv2 * inv2;
    if (!(series > 0.0L)) series = 1.0L;
    return -0.5L * x * x - std::log(x) - 0.5L * kLog2Pi +
           std::log(series);
}

struct LinkOps {
    LinkFunction link;

    real cdf(real z) const {
        switch (link) {
        case LinkFunction::Logit: {
            if (z > -700.0L && z < 700.0L) {
                const double value = static_cast<double>(z);
                if (value >= 0.0) {
                    return static_cast<real>(1.0 / (1.0 + std::exp(-value)));
                }
                const double e = std::exp(value);
                return static_cast<real>(e / (1.0 + e));
            }
            if (z >= 0.0L) return 1.0L / (1.0L + std::exp(-z));
            const real e = std::exp(z);
            return e / (1.0L + e);
        }
        case LinkFunction::Probit:
            if (z > -37.5L && z < 37.5L) {
                return static_cast<real>(
                    0.5 * std::erfc(-static_cast<double>(z) *
                                   kInvSqrt2Double));
            }
            return clamp01(0.5L * std::erfc(-z * kInvSqrt2));
        case LinkFunction::Cauchit:
            if (std::fabs(z) < 1.0e15L) {
                const double value = static_cast<double>(z);
                if (value >= 0.0) {
                    return static_cast<real>(0.5 +
                                             std::atan(value) /
                                                 static_cast<double>(kPi));
                }
                return static_cast<real>(
                    std::atan(-1.0 / value) /
                    static_cast<double>(kPi));
            }
            if (z >= 0.0L) return 0.5L + std::atan(z) / kPi;
            return std::atan(-1.0L / z) / kPi;
        case LinkFunction::Cloglog:
            if (z > -700.0L && z < 35.0L) {
                const double value = static_cast<double>(z);
                return clamp01(
                    static_cast<real>(-std::expm1(-std::exp(value))));
            }
            if (z <= -11350.0L) return 0.0L;
            if (z > 40.0L) return 1.0L;
            return clamp01(-std::expm1(-std::exp(z)));
        }
        return 0.0L;
    }

    real logcdf(real z) const {
        switch (link) {
        case LinkFunction::Logit:
            if (z > -700.0L && z < 700.0L) {
                const double value = static_cast<double>(z);
                if (value >= 0.0) {
                    return static_cast<real>(-std::log1p(std::exp(-value)));
                }
                return static_cast<real>(
                    value - std::log1p(std::exp(value)));
            }
            return -log1pexp(-z);
        case LinkFunction::Probit:
            return normal_logcdf(z);
        case LinkFunction::Cauchit: {
            if (std::fabs(z) < 1.0e15L) {
                const double value = static_cast<double>(z);
                const double probability =
                    value >= 0.0
                        ? 0.5 + std::atan(value) / static_cast<double>(kPi)
                        : std::atan(-1.0 / value) /
                              static_cast<double>(kPi);
                if (probability > 0.0) {
                    return static_cast<real>(std::log(probability));
                }
            }
            const real value = cdf(z);
            if (value > 0.0L) return std::log(value);
            return -std::log(kPi) - std::log(-z);
        }
        case LinkFunction::Cloglog:
            if (z > -700.0L && z < 35.0L) {
                const double value = static_cast<double>(z);
                return static_cast<real>(
                    std::log(-std::expm1(-std::exp(value))));
            }
            if (z <= -11350.0L) return z;
            if (z > 45.0L) return 0.0L;
            return std::log(-std::expm1(-std::exp(z)));
        }
        return -std::numeric_limits<real>::infinity();
    }

    real logsf(real z) const {
        if (link == LinkFunction::Cloglog) {
            if (z > 60.0L) return -std::numeric_limits<real>::infinity();
            return -std::exp(z);
        }
        return logcdf(-z);
    }

    real pdf(real z) const {
        switch (link) {
        case LinkFunction::Logit: {
            const real c = cdf(z);
            return c * (1.0L - c);
        }
        case LinkFunction::Probit: {
            const real exponent = -0.5L * z * z;
            if (exponent < -7000.0L) return 0.0L;
            if (z > -37.5L && z < 37.5L) {
                const double value = static_cast<double>(z);
                return static_cast<real>(
                    0.398942280401432677939946059934381868 *
                    std::exp(-0.5 * value * value));
            }
            return kInvSqrt2Pi * std::exp(exponent);
        }
        case LinkFunction::Cauchit:
            if (std::fabs(z) < 1.0e15L) {
                const double value = static_cast<double>(z);
                return static_cast<real>(
                    1.0 / (static_cast<double>(kPi) *
                           (1.0 + value * value)));
            }
            return 1.0L / (kPi * (1.0L + z * z));
        case LinkFunction::Cloglog: {
            if (z > 60.0L) return 0.0L;
            if (z > -700.0L && z < 35.0L) {
                const double value = static_cast<double>(z);
                const double ez = std::exp(value);
                return static_cast<real>(std::exp(value - ez));
            }
            if (z <= -11350.0L) return 0.0L;
            const real ez = std::exp(z);
            return std::exp(z - ez);
        }
        }
        return 0.0L;
    }

    real logpdf(real z) const {
        switch (link) {
        case LinkFunction::Logit:
            return logcdf(z) + logsf(z);
        case LinkFunction::Probit: {
            const real square = z * z;
            if (!std::isfinite(square)) {
                return -std::numeric_limits<real>::infinity();
            }
            return -0.5L * square - 0.5L * kLog2Pi;
        }
        case LinkFunction::Cauchit:
            return -std::log(kPi) - std::log1p(z * z);
        case LinkFunction::Cloglog:
            if (z > 60.0L) return -std::numeric_limits<real>::infinity();
            return z - std::exp(z);
        }
        return -std::numeric_limits<real>::infinity();
    }
};

real logdiffexp(real log_high, real log_low) {
    const real ninf = -std::numeric_limits<real>::infinity();
    if (log_high == ninf) return ninf;
    if (log_low == ninf) return log_high;
    const real delta = log_low - log_high;
    if (delta >= 0.0L) {
        if (delta < 1.0e-18L) return ninf;
        return std::numeric_limits<real>::quiet_NaN();
    }
    const real term = std::exp(delta);
    if (term >= 1.0L) return ninf;
    return log_high + std::log1p(-term);
}

std::string lower_copy(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

std::string hex_encode(const std::string& input) {
    static const char* digits = "0123456789abcdef";
    std::string output;
    output.reserve(input.size() * 2);
    for (unsigned char c : input) {
        output.push_back(digits[c >> 4]);
        output.push_back(digits[c & 0x0f]);
    }
    return output;
}

std::string hex_decode(const std::string& input) {
    if (input.size() % 2 != 0) throw CheckpointError("odd-length hex field");
    auto value = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::string output;
    output.reserve(input.size() / 2);
    for (std::size_t i = 0; i < input.size(); i += 2) {
        const int hi = value(input[i]);
        const int lo = value(input[i + 1]);
        if (hi < 0 || lo < 0) throw CheckpointError("invalid hex field");
        output.push_back(static_cast<char>((hi << 4) | lo));
    }
    return output;
}

std::string read_token(std::istream& in, const std::string& context) {
    std::string token;
    if (!(in >> token)) throw CheckpointError("truncated checkpoint: " + context);
    return token;
}

std::uint64_t read_u64(std::istream& in, const std::string& context) {
    const std::string token = read_token(in, context);
    std::size_t used = 0;
    unsigned long long value = 0;
    try {
        value = std::stoull(token, &used, 10);
    } catch (...) {
        throw CheckpointError("invalid integer in checkpoint: " + context);
    }
    if (used != token.size()) throw CheckpointError("invalid integer: " + token);
    return static_cast<std::uint64_t>(value);
}

std::int64_t read_i64(std::istream& in, const std::string& context) {
    const std::string token = read_token(in, context);
    std::size_t used = 0;
    long long value = 0;
    try {
        value = std::stoll(token, &used, 10);
    } catch (...) {
        throw CheckpointError("invalid level id in checkpoint: " + context);
    }
    if (used != token.size()) throw CheckpointError("invalid level id: " + token);
    return static_cast<std::int64_t>(value);
}

real read_real(std::istream& in, const std::string& context) {
    const std::string token = read_token(in, context);
    char* end = nullptr;
    const real value = std::strtold(token.c_str(), &end);
    if (end == token.c_str() || *end != '\0' || !finite_real(value)) {
        throw CheckpointError("invalid real in checkpoint: " + context);
    }
    return value;
}

std::vector<real> read_real_vector(std::istream& in, const std::string& context) {
    const std::uint64_t count = read_u64(in, context + " length");
    std::vector<real> values;
    values.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
        values.push_back(read_real(in, context));
    }
    return values;
}

std::vector<std::uint64_t> read_count_vector(std::istream& in,
                                             const std::string& context) {
    const std::uint64_t count = read_u64(in, context + " length");
    std::vector<std::uint64_t> values;
    values.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
        values.push_back(read_u64(in, context));
    }
    return values;
}

}  // namespace

LinkFunction parse_link(const std::string& name) {
    const std::string value = lower_copy(name);
    if (value == "logit") return LinkFunction::Logit;
    if (value == "probit") return LinkFunction::Probit;
    if (value == "cauchit") return LinkFunction::Cauchit;
    if (value == "cloglog" || value == "clog-log") return LinkFunction::Cloglog;
    throw InputError("unknown link function: " + name);
}

std::string link_name(LinkFunction link) {
    switch (link) {
    case LinkFunction::Logit: return "logit";
    case LinkFunction::Probit: return "probit";
    case LinkFunction::Cauchit: return "cauchit";
    case LinkFunction::Cloglog: return "cloglog";
    }
    return "logit";
}

LevelUniverse::LevelUniverse(std::vector<LevelId> level_ids)
    : ids_(std::move(level_ids)) {
    if (ids_.empty()) throw LevelError("at least one declared level is required");
    std::sort(ids_.begin(), ids_.end());
    if (std::adjacent_find(ids_.begin(), ids_.end()) != ids_.end()) {
        throw LevelError("declared level ids must be unique");
    }
    level_ids_.reserve(ids_.size());
    for (LevelId id : ids_) level_ids_.push_back(std::to_string(id));
}

std::size_t LevelUniverse::threshold_count() const noexcept {
    return ids_.empty() ? 0 : ids_.size() - 1;
}

bool LevelUniverse::contains(LevelId level) const noexcept {
    return std::binary_search(ids_.begin(), ids_.end(), level);
}

std::size_t LevelUniverse::ordinal(LevelId level) const {
    const auto it = std::lower_bound(ids_.begin(), ids_.end(), level);
    if (it == ids_.end() || *it != level) {
        throw LevelError("unregistered ordinal level: " + std::to_string(level));
    }
    return static_cast<std::size_t>(it - ids_.begin());
}

const std::string& LevelUniverse::level_id(std::size_t ordinal_value) const {
    if (ordinal_value >= level_ids_.size()) {
        throw LevelError("level ordinal out of range");
    }
    return level_ids_[ordinal_value];
}

std::string LevelUniverse::threshold_id(std::size_t threshold_index_value) const {
    if (threshold_index_value + 1 >= ids_.size()) {
        throw LevelError("threshold index out of range");
    }
    return "threshold:" + level_ids_[threshold_index_value] + "|" +
           level_ids_[threshold_index_value + 1];
}

Model::Model(LevelUniverse levels_value, std::size_t feature_dim,
             LinkFunction link_value)
    : link(link_value),
      levels(std::move(levels_value)),
      beta(feature_dim, 0.0),
      thresholds(levels.threshold_count(), 0.0) {
    const real center = thresholds.empty()
                            ? 0.0L
                            : 0.5L * static_cast<real>(thresholds.size() - 1);
    for (std::size_t i = 0; i < thresholds.size(); ++i) {
        thresholds[i] = static_cast<double>(static_cast<real>(i) - center);
    }
}

void Model::validate() const {
    for (double value : beta) {
        if (!std::isfinite(value)) throw InputError("beta must be finite");
    }
    if (thresholds.size() != levels.threshold_count()) {
        throw InputError("threshold count must equal effective level count minus one");
    }
    for (std::size_t i = 0; i < thresholds.size(); ++i) {
        if (!std::isfinite(thresholds[i])) {
            throw InputError("thresholds must be finite");
        }
        if (i > 0 && !(thresholds[i - 1] < thresholds[i])) {
            throw ProbabilityOrderError(
                "threshold identity order violation at " +
                levels.threshold_id(i - 1) + " / " + levels.threshold_id(i));
        }
    }
}

BatchResult evaluate_batch(const Model& model,
                           const std::vector<Observation>& observations,
                           const BatchOptions& options) {
    model.validate();
    const std::size_t level_count = model.level_count();
    const std::size_t feature_dim = model.feature_dim();
    const std::size_t n = observations.size();
    const LinkOps link{model.link};

    BatchResult result;
    result.level_ids = model.levels.ids();
    result.thresholds = model.thresholds;
    result.threshold_ids.reserve(model.levels.threshold_count());
    for (std::size_t i = 0; i < model.levels.threshold_count(); ++i) {
        result.threshold_ids.push_back(model.levels.threshold_id(i));
    }
    result.level_counts.assign(level_count, 0);
    result.level_weights.assign(level_count, 0.0);
    result.grad_beta_sum.assign(feature_dim, 0.0);
    result.grad_beta_mean.assign(feature_dim, 0.0);
    result.grad_thresholds_sum.assign(model.threshold_count(), 0.0);
    result.grad_thresholds_mean.assign(model.threshold_count(), 0.0);
    if (options.keep_outputs) {
        result.cumulative.resize(n * level_count);
        result.class_probability.resize(n * level_count);
    }
    if (options.keep_sample_losses) result.sample_loss.resize(n);

    std::vector<real> cdf(model.threshold_count());
    std::vector<real> grad_beta(feature_dim, 0.0L);
    std::vector<real> grad_thresholds(model.threshold_count(), 0.0L);
    std::vector<real> level_weights(level_count, 0.0L);
    real loss_sum = 0.0L;
    real weight_sum = 0.0L;
    std::uint64_t positive_weight_count = 0;
    std::uint64_t zero_weight_count = 0;

    for (std::size_t i = 0; i < n; ++i) {
        const Observation& observation = observations[i];
        if (observation.features.size() != feature_dim) {
            throw InputError("observation " + std::to_string(i) +
                             " has the wrong feature dimension");
        }
        if (!std::isfinite(observation.weight) || observation.weight < 0.0) {
            throw InputError("observation " + std::to_string(i) +
                             " has a negative or non-finite weight");
        }
        const std::size_t label = model.levels.ordinal(observation.level);
        ++result.level_counts[label];
        if (observation.weight > 0.0) {
            ++positive_weight_count;
        } else {
            ++zero_weight_count;
        }

        real eta = 0.0L;
        for (std::size_t d = 0; d < feature_dim; ++d) {
            const double value = observation.features[d];
            if (!std::isfinite(value)) {
                throw InputError("observation " + std::to_string(i) +
                                 " contains a non-finite feature");
            }
            eta += static_cast<real>(model.beta[d]) *
                   static_cast<real>(value);
        }

        for (std::size_t k = 0; k < model.threshold_count(); ++k) {
            const real z =
                static_cast<real>(model.thresholds[k]) - eta;
            cdf[k] = link.cdf(z);
            if (!finite_real(cdf[k]) || cdf[k] < 0.0L || cdf[k] > 1.0L) {
                throw InputError("link produced an invalid cumulative probability");
            }
            if (k > 0 && cdf[k] < cdf[k - 1]) {
                throw ProbabilityOrderError(
                    "cumulative probability decreases at threshold " +
                    model.levels.threshold_id(k) +
                    " for observation " + std::to_string(i));
            }
        }

        const real weight = static_cast<real>(observation.weight);
        weight_sum += weight;
        level_weights[label] += weight;

        if (options.keep_outputs) {
            const std::size_t row = i * level_count;
            for (std::size_t k = 0; k < model.threshold_count(); ++k) {
                result.cumulative[row + k] =
                    static_cast<double>(cdf[k]);
            }
            if (level_count > 0) result.cumulative[row + level_count - 1] = 1.0;
        }

        real previous_cdf = 0.0L;
        real class_sum = 0.0L;
        for (std::size_t category = 0; category < level_count; ++category) {
            const real current_cdf =
                category + 1 < level_count ? cdf[category] : 1.0L;
            const real class_probability = current_cdf - previous_cdf;
            if (class_probability < 0.0L) {
                throw ProbabilityOrderError(
                    "category probability became negative at threshold " +
                    model.levels.threshold_id(category));
            }
            class_sum += class_probability;
            if (options.keep_outputs) {
                result.class_probability[i * level_count + category] =
                    static_cast<double>(class_probability);
            }
            if (category != label) {
                previous_cdf = current_cdf;
                continue;
            }
            if (weight == 0.0L) {
                previous_cdf = current_cdf;
                continue;
            }

            real log_probability = 0.0L;
            real low_pdf = 0.0L;
            real high_pdf = 0.0L;
            real low_logpdf = -std::numeric_limits<real>::infinity();
            real high_logpdf = -std::numeric_limits<real>::infinity();
            if (level_count == 1) {
                log_probability = 0.0L;
            } else if (category == 0) {
                const real high_z =
                    static_cast<real>(model.thresholds[0]) - eta;
                log_probability = link.logcdf(high_z);
                high_pdf = link.pdf(high_z);
                high_logpdf = link.logpdf(high_z);
            } else if (category + 1 == level_count) {
                const real low_z =
                    static_cast<real>(model.thresholds[level_count - 2]) -
                    eta;
                log_probability = link.logsf(low_z);
                low_pdf = link.pdf(low_z);
                low_logpdf = link.logpdf(low_z);
            } else {
                const real low_z =
                    static_cast<real>(model.thresholds[category - 1]) - eta;
                const real high_z =
                    static_cast<real>(model.thresholds[category]) - eta;
                const real log_cdf_low = link.logcdf(low_z);
                const real log_cdf_high = link.logcdf(high_z);
                const real log_sf_low = link.logsf(low_z);
                const real log_sf_high = link.logsf(high_z);
                if (log_cdf_high <= log_sf_low) {
                    log_probability =
                        logdiffexp(log_cdf_high, log_cdf_low);
                } else {
                    log_probability =
                        logdiffexp(log_sf_low, log_sf_high);
                }
                low_pdf = link.pdf(low_z);
                high_pdf = link.pdf(high_z);
                low_logpdf = link.logpdf(low_z);
                high_logpdf = link.logpdf(high_z);
            }
            if (std::isnan(log_probability)) {
                throw ProbabilityOrderError(
                    "unresolvable cumulative probability difference at " +
                    model.levels.threshold_id(category == 0 ? 0 : category - 1));
            }
            if (log_probability == -std::numeric_limits<real>::infinity() &&
                class_probability > 0.0L) {
                log_probability = std::log(class_probability);
            }
            if (log_probability > 0.0L) log_probability = 0.0L;

            // CDF differences are the published probabilities.  The stable
            // logarithmic expression is the loss path when a tail difference
            // would otherwise round to zero.
            real loss_probability = class_probability;
            if (!(loss_probability > 0.0L)) {
                loss_probability = std::exp(log_probability);
            }
            if (log_probability == -std::numeric_limits<real>::infinity()) {
                throw ProbabilityOrderError(
                    "category probability underflow at observation " +
                    std::to_string(i));
            }
            const real nll = -log_probability;
            if (!finite_real(nll)) {
                throw InputError("loss is not finite");
            }
            loss_sum += weight * nll;
            if (options.keep_sample_losses) {
                result.sample_loss[i] = static_cast<double>(weight * nll);
            }

            if (weight > 0.0L) {
                real ratio_low = 0.0L;
                real ratio_high = 0.0L;
                if (loss_probability > 1.0e-300L) {
                    ratio_low = low_pdf / loss_probability;
                    ratio_high = high_pdf / loss_probability;
                } else {
                    ratio_low = low_logpdf ==
                                        -std::numeric_limits<real>::infinity()
                                    ? 0.0L
                                    : std::exp(low_logpdf - log_probability);
                    ratio_high = high_logpdf ==
                                         -std::numeric_limits<real>::infinity()
                                     ? 0.0L
                                     : std::exp(high_logpdf - log_probability);
                }
                const real deta = ratio_high - ratio_low;
                if (!finite_real(deta) || !finite_real(ratio_low) ||
                    !finite_real(ratio_high)) {
                    throw InputError("gradient is not finite");
                }
                if (category > 0) {
                    grad_thresholds[category - 1] += weight * ratio_low;
                }
                if (category + 1 < level_count) {
                    grad_thresholds[category] -= weight * ratio_high;
                }
                for (std::size_t d = 0; d < feature_dim; ++d) {
                    grad_beta[d] +=
                        weight * deta *
                        static_cast<real>(observation.features[d]);
                }
            }
            previous_cdf = current_cdf;
        }
        if (std::fabs(class_sum - 1.0L) > 1.0e-12L) {
            throw ProbabilityOrderError(
                "category probabilities do not sum to one at observation " +
                std::to_string(i));
        }
    }

    result.observation_count = n;
    result.positive_weight_count = positive_weight_count;
    result.zero_weight_count = zero_weight_count;
    result.weight_sum = static_cast<double>(weight_sum);
    result.loss_sum = static_cast<double>(loss_sum);
    result.loss_mean =
        weight_sum > 0.0L ? static_cast<double>(loss_sum / weight_sum) : 0.0;
    result.empty_level_count = static_cast<std::size_t>(
        std::count(result.level_counts.begin(), result.level_counts.end(), 0));
    for (std::size_t k = 0; k < level_count; ++k) {
        result.level_weights[k] = static_cast<double>(level_weights[k]);
    }
    for (std::size_t d = 0; d < feature_dim; ++d) {
        result.grad_beta_sum[d] = static_cast<double>(grad_beta[d]);
        result.grad_beta_mean[d] =
            weight_sum > 0.0L ? static_cast<double>(grad_beta[d] / weight_sum)
                              : 0.0;
    }
    for (std::size_t k = 0; k < model.threshold_count(); ++k) {
        result.grad_thresholds_sum[k] = static_cast<double>(grad_thresholds[k]);
        result.grad_thresholds_mean[k] =
            weight_sum > 0.0L
                ? static_cast<double>(grad_thresholds[k] / weight_sum)
                : 0.0;
    }
    result.probability_order_verified = true;
    return result;
}

namespace {

void write_real_vector(std::ostream& out, const std::vector<real>& values) {
    out << values.size();
    for (real value : values) out << ' ' << std::hexfloat << value;
}

void write_double_vector(std::ostream& out,
                         const std::vector<double>& values) {
    out << values.size();
    for (double value : values) out << ' ' << std::hexfloat << value;
}

void write_count_vector(std::ostream& out,
                        const std::vector<std::uint64_t>& values) {
    out << values.size();
    for (std::uint64_t value : values) out << ' ' << value;
}

}  // namespace

Trainer::Trainer(Model model, const TrainerConfig& config)
    : model_(std::move(model)), config_(config) {
    if (!(config_.learning_rate >= 0.0) ||
        !std::isfinite(config_.learning_rate)) {
        throw InputError("learning rate must be finite and non-negative");
    }
    if (!(config_.l2_beta >= 0.0) || !std::isfinite(config_.l2_beta)) {
        throw InputError("l2_beta must be finite and non-negative");
    }
    if (!(config_.minimum_learning_rate >= 0.0) ||
        !std::isfinite(config_.minimum_learning_rate)) {
        throw InputError("minimum learning rate must be finite and non-negative");
    }
    model_.validate();
    reset_accumulator();
}

Trainer::Trainer(CheckpointData data)
    : model_(std::move(data.model)),
      config_(data.config),
      step_number_(data.step_number),
      accumulator_(std::move(data.accumulator)),
      shard_ids_(std::move(data.shard_ids)) {
    model_.validate();
    if (!(config_.learning_rate >= 0.0) ||
        !std::isfinite(config_.learning_rate) ||
        !(config_.l2_beta >= 0.0) || !std::isfinite(config_.l2_beta) ||
        !(config_.minimum_learning_rate >= 0.0) ||
        !std::isfinite(config_.minimum_learning_rate)) {
        throw CheckpointError("checkpoint contains invalid trainer configuration");
    }
    validate_accumulator();
}

void Trainer::reset_accumulator() {
    accumulator_ = Accumulator{};
    accumulator_.level_counts.assign(model_.level_count(), 0);
    accumulator_.level_weights.assign(model_.level_count(), 0.0L);
    accumulator_.grad_beta.assign(model_.feature_dim(), 0.0L);
    accumulator_.grad_thresholds.assign(model_.threshold_count(), 0.0L);
    accumulator_.probability_order_verified = true;
    shard_ids_.clear();
}

void Trainer::validate_accumulator() const {
    if (accumulator_.level_counts.size() != model_.level_count() ||
        accumulator_.level_weights.size() != model_.level_count() ||
        accumulator_.grad_beta.size() != model_.feature_dim() ||
        accumulator_.grad_thresholds.size() != model_.threshold_count()) {
        throw CheckpointError("checkpoint accumulator dimensions do not match model");
    }
    if (!std::isfinite(static_cast<double>(accumulator_.weight_sum)) ||
        !std::isfinite(static_cast<double>(accumulator_.loss_sum))) {
        throw CheckpointError("checkpoint contains non-finite accumulators");
    }
    for (long double value : accumulator_.level_weights) {
        if (!std::isfinite(static_cast<double>(value))) {
            throw CheckpointError("checkpoint contains non-finite level weights");
        }
    }
    for (long double value : accumulator_.grad_beta) {
        if (!std::isfinite(static_cast<double>(value))) {
            throw CheckpointError("checkpoint contains non-finite beta gradient");
        }
    }
    for (long double value : accumulator_.grad_thresholds) {
        if (!std::isfinite(static_cast<double>(value))) {
            throw CheckpointError(
                "checkpoint contains non-finite threshold gradient");
        }
    }
    const std::uint64_t counted = std::accumulate(
        accumulator_.level_counts.begin(), accumulator_.level_counts.end(),
        std::uint64_t{0});
    if (counted != accumulator_.observations) {
        throw CheckpointError("checkpoint level counts do not match observations");
    }
    std::set<std::string> unique(shard_ids_.begin(), shard_ids_.end());
    if (unique.size() != shard_ids_.size()) {
        throw CheckpointError("checkpoint contains duplicate staged shard ids");
    }
}

void Trainer::merge(const BatchResult& result) {
    if (result.level_counts.size() != model_.level_count() ||
        result.level_weights.size() != model_.level_count() ||
        result.grad_beta_sum.size() != model_.feature_dim() ||
        result.grad_thresholds_sum.size() != model_.threshold_count()) {
        throw InputError("batch result dimensions do not match trainer model");
    }
    accumulator_.observations += result.observation_count;
    accumulator_.positive_weight_count += result.positive_weight_count;
    accumulator_.zero_weight_count += result.zero_weight_count;
    accumulator_.weight_sum += static_cast<real>(result.weight_sum);
    accumulator_.loss_sum += static_cast<real>(result.loss_sum);
    for (std::size_t k = 0; k < model_.level_count(); ++k) {
        accumulator_.level_counts[k] += result.level_counts[k];
        accumulator_.level_weights[k] +=
            static_cast<real>(result.level_weights[k]);
    }
    for (std::size_t d = 0; d < model_.feature_dim(); ++d) {
        accumulator_.grad_beta[d] +=
            static_cast<real>(result.grad_beta_sum[d]);
    }
    for (std::size_t k = 0; k < model_.threshold_count(); ++k) {
        accumulator_.grad_thresholds[k] +=
            static_cast<real>(result.grad_thresholds_sum[k]);
    }
    accumulator_.probability_order_verified =
        accumulator_.probability_order_verified &&
        result.probability_order_verified;
}

BatchResult Trainer::add_shard(const Shard& shard,
                               const BatchOptions& options) {
    if (shard.shard_id.empty()) {
        throw InputError("shard id must not be empty");
    }
    if (std::find(shard_ids_.begin(), shard_ids_.end(), shard.shard_id) !=
        shard_ids_.end()) {
        throw InputError("shard id was already staged in this step: " +
                         shard.shard_id);
    }
    BatchResult result = evaluate_batch(model_, shard.observations, options);
    if (result.observation_count == 0) ++accumulator_.empty_shards;
    merge(result);
    shard_ids_.push_back(shard.shard_id);
    return result;
}

StepResult Trainer::snapshot_step() const {
    StepResult result(model_);
    result.step = step_number_;
    result.observations = accumulator_.observations;
    result.shards = shard_ids_.size();
    result.empty_shards = accumulator_.empty_shards;
    result.weight_sum = static_cast<double>(accumulator_.weight_sum);
    result.loss_sum = static_cast<double>(accumulator_.loss_sum);
    result.loss_mean = accumulator_.weight_sum > 0.0L
                           ? static_cast<double>(accumulator_.loss_sum /
                                                 accumulator_.weight_sum)
                           : 0.0;
    result.grad_beta_sum.resize(model_.feature_dim());
    result.grad_beta_mean.assign(model_.feature_dim(), 0.0);
    result.grad_thresholds_sum.resize(model_.threshold_count());
    result.grad_thresholds_mean.assign(model_.threshold_count(), 0.0);
    for (std::size_t d = 0; d < model_.feature_dim(); ++d) {
        result.grad_beta_sum[d] =
            static_cast<double>(accumulator_.grad_beta[d]);
        if (accumulator_.weight_sum > 0.0L) {
            result.grad_beta_mean[d] = static_cast<double>(
                accumulator_.grad_beta[d] / accumulator_.weight_sum);
        }
    }
    for (std::size_t k = 0; k < model_.threshold_count(); ++k) {
        result.grad_thresholds_sum[k] =
            static_cast<double>(accumulator_.grad_thresholds[k]);
        if (accumulator_.weight_sum > 0.0L) {
            result.grad_thresholds_mean[k] = static_cast<double>(
                accumulator_.grad_thresholds[k] / accumulator_.weight_sum);
        }
    }
    result.level_counts = accumulator_.level_counts;
    result.level_ids = model_.levels.ids();
    result.empty_level_count = static_cast<std::size_t>(std::count(
        accumulator_.level_counts.begin(), accumulator_.level_counts.end(), 0));
    result.level_weights.resize(model_.level_count());
    for (std::size_t k = 0; k < model_.level_count(); ++k) {
        result.level_weights[k] =
            static_cast<double>(accumulator_.level_weights[k]);
    }
    result.threshold_ids.reserve(model_.threshold_count());
    for (std::size_t k = 0; k < model_.threshold_count(); ++k) {
        result.threshold_ids.push_back(model_.levels.threshold_id(k));
    }
    result.thresholds = model_.thresholds;
    result.probability_order_verified =
        accumulator_.probability_order_verified;
    return result;
}

void Trainer::update_model(const std::vector<long double>& grad_beta,
                           const std::vector<long double>& grad_thresholds) {
    if (accumulator_.weight_sum <= 0.0L || config_.learning_rate == 0.0) return;
    const real scale = config_.normalize_by_weight
                           ? 1.0L / accumulator_.weight_sum
                           : 1.0L;
    long double alpha = config_.learning_rate;
    const long double minimum =
        std::max<long double>(config_.minimum_learning_rate, 0.0L);
    for (int attempt = 0; attempt < 80; ++attempt) {
        Model candidate = model_;
        bool finite = true;
        for (std::size_t d = 0; d < candidate.beta.size(); ++d) {
            const real updated =
                static_cast<real>(candidate.beta[d]) -
                static_cast<real>(alpha) *
                    (grad_beta[d] * scale +
                     static_cast<real>(config_.l2_beta) *
                         static_cast<real>(candidate.beta[d]));
            candidate.beta[d] = static_cast<double>(updated);
            finite = finite && std::isfinite(candidate.beta[d]);
        }
        for (std::size_t k = 0; k < candidate.thresholds.size(); ++k) {
            const real updated =
                static_cast<real>(candidate.thresholds[k]) -
                static_cast<real>(alpha) *
                    (grad_thresholds[k] * scale);
            candidate.thresholds[k] = static_cast<double>(updated);
            finite = finite && std::isfinite(candidate.thresholds[k]);
        }
        if (finite) {
            try {
                candidate.validate();
                model_ = std::move(candidate);
                return;
            } catch (const ProbabilityOrderError&) {
                // Backtracking is the only threshold repair.  No threshold is
                // synthesized, sorted implicitly, or dropped.
            }
        }
        alpha *= 0.5L;
        if (alpha < minimum) break;
    }
    throw ProbabilityOrderError(
        "the requested update would break threshold probability order");
}

StepResult Trainer::step() {
    if (shard_ids_.empty()) {
        throw InputError("no shards are staged for this step");
    }
    StepResult result = snapshot_step();
    std::vector<real> grad_beta = accumulator_.grad_beta;
    std::vector<real> grad_thresholds = accumulator_.grad_thresholds;
    update_model(grad_beta, grad_thresholds);
    ++step_number_;
    result.step = step_number_;
    result.model = model_;
    reset_accumulator();
    return result;
}

std::size_t Trainer::state_bytes() const {
    std::size_t bytes = sizeof(*this);
    bytes += accumulator_.level_counts.capacity() * sizeof(std::uint64_t);
    bytes += accumulator_.level_weights.capacity() * sizeof(long double);
    bytes += accumulator_.grad_beta.capacity() * sizeof(long double);
    bytes += accumulator_.grad_thresholds.capacity() * sizeof(long double);
    bytes += shard_ids_.capacity() * sizeof(std::string);
    for (const std::string& id : shard_ids_) bytes += id.capacity();
    bytes += model_.beta.capacity() * sizeof(double);
    bytes += model_.thresholds.capacity() * sizeof(double);
    bytes += model_.levels.ids().capacity() * sizeof(LevelId);
    for (std::size_t k = 0; k < model_.levels.size(); ++k) {
        bytes += model_.levels.level_id(k).capacity();
    }
    return bytes;
}

std::string Trainer::checkpoint() const {
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<long double>::max_digits10);
    out << "CLM_CHECKPOINT 1\n";
    out << "link " << link_name(model_.link) << "\n";
    out << "levels " << model_.levels.size();
    for (LevelId level : model_.levels.ids()) out << ' ' << level;
    out << "\n";
    out << "beta ";
    write_double_vector(out, model_.beta);
    out << "\n";
    out << "thresholds ";
    write_double_vector(out, model_.thresholds);
    out << "\n";
    out << "learning_rate " << std::hexfloat << config_.learning_rate << "\n";
    out << "l2_beta " << std::hexfloat << config_.l2_beta << "\n";
    out << "normalize_by_weight " << (config_.normalize_by_weight ? 1 : 0) << "\n";
    out << "minimum_learning_rate " << std::hexfloat
        << config_.minimum_learning_rate << "\n";
    out << "step " << step_number_ << "\n";
    out << "accum_observations " << accumulator_.observations << "\n";
    out << "accum_positive " << accumulator_.positive_weight_count << "\n";
    out << "accum_zero " << accumulator_.zero_weight_count << "\n";
    out << "accum_empty_shards " << accumulator_.empty_shards << "\n";
    out << "accum_weight " << std::hexfloat << accumulator_.weight_sum << "\n";
    out << "accum_loss " << std::hexfloat << accumulator_.loss_sum << "\n";
    out << "level_counts ";
    write_count_vector(out, accumulator_.level_counts);
    out << "\nlevel_weights ";
    write_real_vector(out, accumulator_.level_weights);
    out << "\ngrad_beta ";
    write_real_vector(out, accumulator_.grad_beta);
    out << "\ngrad_thresholds ";
    write_real_vector(out, accumulator_.grad_thresholds);
    out << "\nledger " << shard_ids_.size();
    for (const std::string& id : shard_ids_) {
        out << ' ' << hex_encode(id);
    }
    out << "\nEND\n";
    return out.str();
}

Trainer Trainer::from_checkpoint(const std::string& text) {
    std::istringstream in(text);
    if (read_token(in, "magic") != "CLM_CHECKPOINT") {
        throw CheckpointError("not a cumulative-link checkpoint");
    }
    if (read_u64(in, "version") != 1) {
        throw CheckpointError("unsupported checkpoint version");
    }
    if (read_token(in, "link key") != "link") {
        throw CheckpointError("missing link");
    }
    const LinkFunction link = parse_link(read_token(in, "link value"));
    if (read_token(in, "levels key") != "levels") {
        throw CheckpointError("missing levels");
    }
    const std::uint64_t level_count = read_u64(in, "level count");
    if (level_count == 0) throw CheckpointError("checkpoint has no levels");
    std::vector<LevelId> level_ids;
    level_ids.reserve(static_cast<std::size_t>(level_count));
    for (std::uint64_t i = 0; i < level_count; ++i) {
        level_ids.push_back(read_i64(in, "level id"));
    }
    if (read_token(in, "beta key") != "beta") {
        throw CheckpointError("missing beta");
    }
    const std::vector<real> beta_values = read_real_vector(in, "beta");
    if (read_token(in, "thresholds key") != "thresholds") {
        throw CheckpointError("missing thresholds");
    }
    const std::vector<real> threshold_values =
        read_real_vector(in, "thresholds");

    TrainerConfig config;
    if (read_token(in, "learning_rate key") != "learning_rate") {
        throw CheckpointError("missing learning_rate");
    }
    config.learning_rate = static_cast<double>(read_real(in, "learning_rate"));
    if (read_token(in, "l2 key") != "l2_beta") {
        throw CheckpointError("missing l2_beta");
    }
    config.l2_beta = static_cast<double>(read_real(in, "l2_beta"));
    if (read_token(in, "normalize key") != "normalize_by_weight") {
        throw CheckpointError("missing normalize_by_weight");
    }
    config.normalize_by_weight = read_u64(in, "normalize_by_weight") != 0;
    if (read_token(in, "minimum key") != "minimum_learning_rate") {
        throw CheckpointError("missing minimum_learning_rate");
    }
    config.minimum_learning_rate =
        static_cast<double>(read_real(in, "minimum_learning_rate"));

    Model model(LevelUniverse(level_ids), beta_values.size(), link);
    model.beta.assign(beta_values.begin(), beta_values.end());
    model.thresholds.assign(threshold_values.begin(), threshold_values.end());
    model.validate();

    CheckpointData data{std::move(model), config, 0, Accumulator{}, {}};
    if (read_token(in, "step key") != "step") {
        throw CheckpointError("missing step");
    }
    data.step_number = read_u64(in, "step");
    if (read_token(in, "observations key") != "accum_observations") {
        throw CheckpointError("missing accum_observations");
    }
    data.accumulator.observations = read_u64(in, "accum_observations");
    if (read_token(in, "positive key") != "accum_positive") {
        throw CheckpointError("missing accum_positive");
    }
    data.accumulator.positive_weight_count = read_u64(in, "accum_positive");
    if (read_token(in, "zero key") != "accum_zero") {
        throw CheckpointError("missing accum_zero");
    }
    data.accumulator.zero_weight_count = read_u64(in, "accum_zero");
    if (read_token(in, "empty shard key") != "accum_empty_shards") {
        throw CheckpointError("missing accum_empty_shards");
    }
    data.accumulator.empty_shards = read_u64(in, "accum_empty_shards");
    if (read_token(in, "weight key") != "accum_weight") {
        throw CheckpointError("missing accum_weight");
    }
    data.accumulator.weight_sum = read_real(in, "accum_weight");
    if (read_token(in, "loss key") != "accum_loss") {
        throw CheckpointError("missing accum_loss");
    }
    data.accumulator.loss_sum = read_real(in, "accum_loss");
    if (read_token(in, "level counts key") != "level_counts") {
        throw CheckpointError("missing level_counts");
    }
    data.accumulator.level_counts = read_count_vector(in, "level_counts");
    if (read_token(in, "level weights key") != "level_weights") {
        throw CheckpointError("missing level_weights");
    }
    data.accumulator.level_weights = read_real_vector(in, "level_weights");
    if (read_token(in, "grad beta key") != "grad_beta") {
        throw CheckpointError("missing grad_beta");
    }
    data.accumulator.grad_beta = read_real_vector(in, "grad_beta");
    if (read_token(in, "grad threshold key") != "grad_thresholds") {
        throw CheckpointError("missing grad_thresholds");
    }
    data.accumulator.grad_thresholds =
        read_real_vector(in, "grad_thresholds");
    if (read_token(in, "ledger key") != "ledger") {
        throw CheckpointError("missing ledger");
    }
    const std::uint64_t ledger_count = read_u64(in, "ledger count");
    data.shard_ids.reserve(static_cast<std::size_t>(ledger_count));
    for (std::uint64_t i = 0; i < ledger_count; ++i) {
        data.shard_ids.push_back(hex_decode(read_token(in, "shard id")));
    }
    if (read_token(in, "end") != "END") {
        throw CheckpointError("checkpoint missing END marker");
    }
    return Trainer(std::move(data));
}

void Trainer::save_checkpoint(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw CheckpointError("cannot open checkpoint for writing: " + path);
    out << checkpoint();
    if (!out) throw CheckpointError("failed while writing checkpoint: " + path);
}

Trainer Trainer::load_checkpoint(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw CheckpointError("cannot open checkpoint: " + path);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return from_checkpoint(buffer.str());
}

}  // namespace cumulative_link
