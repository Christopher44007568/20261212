#include "gmm_responsibility.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <unordered_map>

namespace gmm {
namespace {

using Clock = std::chrono::steady_clock;

constexpr long double kPi = 3.141592653589793238462643383279502884L;
constexpr long double kTwoPi = 2.0L * kPi;
constexpr long double kLogTwoPi = 1.837877066409345483560659472811235279L;

long double checked_number(long double value, const char* what) {
    if (!std::isfinite(value)) {
        throw GmmError(std::string(what) + " must be finite");
    }
    return value;
}

double elapsed_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct ComponentCache {
    std::size_t index = 0;
    std::string id;
    long double weight = 0.0L;
    std::vector<long double> mean;
    std::vector<long double> covariance;
    std::vector<long double> chol; // row-major lower triangle, upper entries zero
    long double log_weight = -std::numeric_limits<long double>::infinity();
    long double log_norm = -std::numeric_limits<long double>::infinity();
    bool has_positive_weight = false;
    bool regularized = false;
};

void validate_dimension(const Model& model) {
    if (model.dim == 0) {
        throw GmmError("dimension must be positive");
    }
    if (model.components.empty()) {
        throw GmmError("at least one component is required");
    }
    if (!(model.covariance_floor >= 0.0L) || !std::isfinite(model.covariance_floor)) {
        throw GmmError("covariance_floor must be finite and non-negative");
    }
}

void validate_component(const Component& component, std::size_t dim) {
    if (component.id.empty()) {
        throw GmmError("component identity must not be empty");
    }
    checked_number(component.weight, "component weight");
    if (component.weight < 0.0L) {
        throw GmmError("component weight must be non-negative");
    }
    if (component.mean.size() != dim) {
        throw GmmError("component mean has the wrong dimension");
    }
    if (component.covariance.size() != dim * dim) {
        throw GmmError("component covariance must be d*d row-major");
    }
    for (long double value : component.mean) {
        checked_number(value, "component mean entry");
    }
    for (std::size_t i = 0; i < dim; ++i) {
        for (std::size_t j = 0; j < dim; ++j) {
            long double a = component.covariance[i * dim + j];
            long double b = component.covariance[j * dim + i];
            checked_number(a, "component covariance entry");
            if (std::fabs(a - b) > 1e-18L * std::max(1.0L, std::fabs(a) + std::fabs(b))) {
                throw GmmError("component covariance must be symmetric");
            }
        }
    }
}

void validate_samples(const Model& model, const std::vector<Sample>& samples) {
    std::set<std::string> ids;
    for (const Sample& sample : samples) {
        if (sample.id.empty()) {
            throw GmmError("sample identity must not be empty");
        }
        if (!ids.insert(sample.id).second) {
            throw GmmError("duplicate sample identity: " + sample.id);
        }
        if (sample.x.size() != model.dim) {
            throw GmmError("sample has the wrong dimension");
        }
        for (long double value : sample.x) {
            checked_number(value, "sample value");
        }
    }
}

std::vector<long double> cholesky_with_floor(
    const Component& component,
    std::size_t dim,
    long double floor,
    bool& regularized) {
    std::vector<long double> a = component.covariance;
    regularized = false;
    long double scale = floor;
    for (std::size_t i = 0; i < dim; ++i) {
        scale = std::max(scale, std::fabs(a[i * dim + i]) * 1e-18L);
    }
    const long double min_diag = std::max(floor, scale);

    for (int attempt = 0; attempt < 12; ++attempt) {
        std::vector<long double> l(dim * dim, 0.0L);
        bool ok = true;
        for (std::size_t i = 0; i < dim && ok; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                long double sum = a[i * dim + j];
                for (std::size_t k = 0; k < j; ++k) {
                    sum -= l[i * dim + k] * l[j * dim + k];
                }
                if (i == j) {
                    if (!(sum > 0.0L) || !std::isfinite(sum)) {
                        ok = false;
                        break;
                    }
                    l[i * dim + j] = std::sqrt(sum);
                } else {
                    if (!(l[j * dim + j] > 0.0L)) {
                        ok = false;
                        break;
                    }
                    l[i * dim + j] = sum / l[j * dim + j];
                }
            }
        }
        if (ok) {
            for (std::size_t i = 0; i < dim; ++i) {
                if (!(l[i * dim + i] > 0.0L) || !std::isfinite(l[i * dim + i])) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            return l;
        }
        for (std::size_t i = 0; i < dim; ++i) {
            a[i * dim + i] += min_diag;
        }
        regularized = true;
    }
    throw GmmError("covariance is not positive definite for component " + component.id);
}

std::vector<ComponentCache> build_cache(const Model& model) {
    validate_dimension(model);
    std::set<std::string> ids;
    std::vector<ComponentCache> cache;
    cache.reserve(model.components.size());
    for (std::size_t index = 0; index < model.components.size(); ++index) {
        const Component& component = model.components[index];
        validate_component(component, model.dim);
        if (!ids.insert(component.id).second) {
            throw GmmError("duplicate component identity: " + component.id);
        }
        ComponentCache entry;
        entry.index = index;
        entry.id = component.id;
        entry.weight = component.weight;
        entry.mean = component.mean;
        entry.covariance = component.covariance;
        entry.chol = cholesky_with_floor(component, model.dim, model.covariance_floor, entry.regularized);
        entry.has_positive_weight = component.weight > 0.0L;
        if (entry.has_positive_weight) {
            entry.log_weight = std::log(component.weight);
            long double log_det = 0.0L;
            for (std::size_t i = 0; i < model.dim; ++i) {
                log_det += 2.0L * std::log(entry.chol[i * model.dim + i]);
            }
            entry.log_norm = entry.log_weight
                - 0.5L * (static_cast<long double>(model.dim) * kLogTwoPi + log_det);
        }
        cache.push_back(std::move(entry));
    }
    return cache;
}

long double gaussian_log_density(
    const ComponentCache& component,
    const std::vector<long double>& x,
    std::size_t dim,
    std::vector<long double>& work,
    bool& finite) {
    if (!component.has_positive_weight) {
        finite = true;
        return -std::numeric_limits<long double>::infinity();
    }
    long double quadratic = 0.0L;
    finite = true;
    for (std::size_t i = 0; i < dim; ++i) {
        long double sum = x[i] - component.mean[i];
        for (std::size_t j = 0; j < i; ++j) {
            sum -= component.chol[i * dim + j] * work[j];
        }
        const long double diag = component.chol[i * dim + i];
        if (!(diag > 0.0L) || !std::isfinite(diag)) {
            finite = false;
            return -std::numeric_limits<long double>::infinity();
        }
        work[i] = sum / diag;
        quadratic += work[i] * work[i];
        if (!std::isfinite(quadratic)) {
            finite = false;
            return -std::numeric_limits<long double>::infinity();
        }
    }
    return component.log_norm - 0.5L * quadratic;
}

std::vector<std::string> canonical_component_ids(const Model& model) {
    std::vector<std::string> ids;
    ids.reserve(model.components.size());
    for (const Component& component : model.components) {
        ids.push_back(component.id);
    }
    return ids;
}

} // namespace

Model normalize_model(const Model& model) {
    validate_dimension(model);
    Model normalized = model;
    std::set<std::string> ids;
    for (Component& component : normalized.components) {
        validate_component(component, normalized.dim);
        if (!ids.insert(component.id).second) {
            throw GmmError("duplicate component identity: " + component.id);
        }
    }
    return normalized;
}

EStepResult e_step(const Model& model, const std::vector<Sample>& samples) {
    Clock::time_point start = Clock::now();
    Model checked = normalize_model(model);
    validate_samples(checked, samples);

    const std::size_t n = samples.size();
    const std::size_t k = checked.components.size();
    const std::size_t d = checked.dim;
    std::vector<ComponentCache> cache = build_cache(checked);

    EStepResult result;
    result.sample_count = n;
    result.component_count = k;
    result.dim = d;
    result.component_ids = canonical_component_ids(checked);
    result.sample_ids.reserve(n);
    result.responsibilities.assign(n * k, 0.0);
    result.assignments.assign(n, 0);

    std::vector<ComponentStats> stats(k);
    std::vector<long double> logp(k);
    std::vector<long double> weights(k);
    std::vector<long double> solve_work(d);
    for (std::size_t c = 0; c < k; ++c) {
        stats[c].sum_x.assign(d, 0.0L);
        stats[c].sum_xx.assign(d * d, 0.0L);
    }

    const auto scratch_bytes =
        static_cast<std::uint64_t>(k * sizeof(long double) * 2 + d * sizeof(long double));
    result.metrics.sample_count = n;
    result.metrics.component_count = k;
    result.metrics.pair_count = static_cast<std::uint64_t>(n) * k;
    result.metrics.responsibility_bytes =
        static_cast<std::uint64_t>(n) * k * sizeof(double);
    result.metrics.scratch_bytes = scratch_bytes;
    result.metrics.scratch_ratio =
        result.metrics.responsibility_bytes == 0
            ? 0.0
            : static_cast<double>(scratch_bytes) /
                  static_cast<double>(result.metrics.responsibility_bytes);

    long double log_likelihood = 0.0L;
    long double responsibility_mass = 0.0L;

    for (std::size_t i = 0; i < n; ++i) {
        const Sample& sample = samples[i];
        result.sample_ids.push_back(sample.id);

        long double max_logp = -std::numeric_limits<long double>::infinity();
        bool any_finite = false;
        for (std::size_t c = 0; c < k; ++c) {
            bool finite = false;
            logp[c] = gaussian_log_density(cache[c], sample.x, d, solve_work, finite);
            if (finite && logp[c] > max_logp) {
                max_logp = logp[c];
            }
            any_finite = any_finite || finite;
        }
        if (!any_finite || !std::isfinite(max_logp)) {
            throw GmmError("no finite component density for sample " + sample.id);
        }

        long double sum_exp = 0.0L;
        for (std::size_t c = 0; c < k; ++c) {
            if (!cache[c].has_positive_weight) {
                weights[c] = 0.0L;
                continue;
            }
            weights[c] = std::exp(logp[c] - max_logp);
            if (weights[c] < 0.0L || !std::isfinite(weights[c])) {
                throw GmmError("responsibility normalization failed for sample " + sample.id);
            }
            sum_exp += weights[c];
        }
        if (!(sum_exp > 0.0L) || !std::isfinite(sum_exp)) {
            throw GmmError("responsibility denominator is zero for sample " + sample.id);
        }
        const long double log_denom = max_logp + std::log(sum_exp);
        log_likelihood += log_denom;

        std::uint32_t best = 0;
        long double best_value = -1.0L;
        for (std::size_t c = 0; c < k; ++c) {
            long double r = 0.0L;
            if (cache[c].has_positive_weight) {
                r = weights[c] / sum_exp;
                if (r < 0.0L || r > 1.0L) {
                    throw GmmError("normalized responsibility is outside [0,1]");
                }
            }
            result.responsibilities[i * k + c] = static_cast<double>(r);
            responsibility_mass += r;

            stats[c].n += r;
            for (std::size_t a = 0; a < d; ++a) {
                stats[c].sum_x[a] += r * sample.x[a];
            }
            for (std::size_t a = 0; a < d; ++a) {
                const long double rx = r * sample.x[a];
                for (std::size_t b = 0; b <= a; ++b) {
                    stats[c].sum_xx[a * d + b] += rx * sample.x[b];
                }
            }
            if (r > best_value || (r == best_value && cache[c].id < cache[best].id)) {
                best_value = r;
                best = static_cast<std::uint32_t>(c);
            }
        }
        result.assignments[i] = best;
    }

    result.components.reserve(k);
    for (std::size_t c = 0; c < k; ++c) {
        ComponentView view;
        view.id = cache[c].id;
        view.weight = cache[c].weight;
        view.mean = cache[c].mean;
        view.covariance = cache[c].covariance;
        view.stats.n = stats[c].n;
        view.stats.sum_x = stats[c].sum_x;
        view.stats.sum_xx.assign(d * d, 0.0L);
        for (std::size_t a = 0; a < d; ++a) {
            for (std::size_t b = 0; b <= a; ++b) {
                const long double value = stats[c].sum_xx[a * d + b];
                view.stats.sum_xx[a * d + b] = value;
                view.stats.sum_xx[b * d + a] = value;
            }
        }
        view.empty = !(stats[c].n > 0.0L);
        result.components.push_back(std::move(view));
    }

    result.log_likelihood = log_likelihood;
    result.metrics.responsibility_mass = responsibility_mass;
    result.metrics.elapsed_seconds = elapsed_since(start);
    if (result.metrics.elapsed_seconds > 0.0) {
        result.metrics.pairs_per_second =
            static_cast<double>(result.metrics.pair_count) /
            result.metrics.elapsed_seconds;
    }
    return result;
}

std::vector<ShardResult> e_step_shards(
    const Model& model,
    const std::vector<std::string>& shard_ids,
    const std::vector<std::vector<Sample>>& samples) {
    if (shard_ids.size() != samples.size()) {
        throw GmmError("shard identity and sample-shard counts differ");
    }
    std::set<std::string> ids;
    std::vector<ShardResult> shards;
    shards.reserve(shard_ids.size());
    for (std::size_t i = 0; i < shard_ids.size(); ++i) {
        if (shard_ids[i].empty()) {
            throw GmmError("shard identity must not be empty");
        }
        if (!ids.insert(shard_ids[i]).second) {
            throw GmmError("duplicate shard identity: " + shard_ids[i]);
        }
        ShardResult shard;
        shard.shard_id = shard_ids[i];
        shard.result = e_step(model, samples[i]);
        shards.push_back(std::move(shard));
    }
    return shards;
}

EStepResult merge_shards(const std::vector<ShardResult>& shards) {
    if (shards.empty()) {
        throw GmmError("at least one shard is required");
    }
    std::vector<const ShardResult*> ordered;
    ordered.reserve(shards.size());
    for (const ShardResult& shard : shards) {
        ordered.push_back(&shard);
    }
    std::sort(ordered.begin(), ordered.end(), [](const auto* a, const auto* b) {
        return a->shard_id < b->shard_id;
    });
    for (std::size_t i = 1; i < ordered.size(); ++i) {
        if (ordered[i - 1]->shard_id == ordered[i]->shard_id) {
            throw GmmError("duplicate shard identity: " + ordered[i]->shard_id);
        }
        if (ordered[i - 1]->result.component_ids != ordered[i]->result.component_ids) {
            throw GmmError("shards disagree on component identity order");
        }
        if (ordered[i - 1]->result.dim != ordered[i]->result.dim) {
            throw GmmError("shards disagree on dimension");
        }
    }

    EStepResult merged;
    merged.dim = ordered.front()->result.dim;
    merged.component_count = ordered.front()->result.component_count;
    merged.component_ids = ordered.front()->result.component_ids;
    merged.components.resize(merged.component_count);
    for (std::size_t c = 0; c < merged.component_count; ++c) {
        merged.components[c].id = merged.component_ids[c];
        merged.components[c].stats.sum_x.assign(merged.dim, 0.0L);
        merged.components[c].stats.sum_xx.assign(merged.dim * merged.dim, 0.0L);
    }

    std::map<std::string, std::pair<const ShardResult*, std::size_t>> samples_by_id;
    for (const ShardResult* shard : ordered) {
        for (std::size_t i = 0; i < shard->result.sample_count; ++i) {
            const std::string& sample_id = shard->result.sample_ids[i];
            auto inserted = samples_by_id.emplace(sample_id, std::make_pair(shard, i));
            if (!inserted.second) {
                throw GmmError("duplicate sample identity across shards: " + sample_id);
            }
        }
    }

    merged.sample_count = samples_by_id.size();
    merged.sample_ids.reserve(merged.sample_count);
    merged.responsibilities.reserve(merged.sample_count * merged.component_count);
    merged.assignments.reserve(merged.sample_count);
    for (const auto& item : samples_by_id) {
        const ShardResult* shard = item.second.first;
        const std::size_t local = item.second.second;
        merged.sample_ids.push_back(item.first);
        const std::size_t base = local * merged.component_count;
        for (std::size_t c = 0; c < merged.component_count; ++c) {
            merged.responsibilities.push_back(shard->result.responsibilities[base + c]);
        }
        merged.assignments.push_back(shard->result.assignments[local]);
    }
    merged.metrics.responsibility_mass = 0.0L;
    for (std::size_t i = 0; i < merged.sample_count; ++i) {
        long double row_sum = 0.0L;
        for (std::size_t c = 0; c < merged.component_count; ++c) {
            row_sum += static_cast<long double>(
                merged.responsibilities[i * merged.component_count + c]);
        }
        merged.metrics.responsibility_mass += row_sum;
    }

    long double log_likelihood = 0.0L;
    for (const ShardResult* shard : ordered) {
        log_likelihood += shard->result.log_likelihood;
        for (std::size_t c = 0; c < merged.component_count; ++c) {
            const ComponentView& source = shard->result.components[c];
            ComponentView& target = merged.components[c];
            target.stats.n += source.stats.n;
            for (std::size_t a = 0; a < merged.dim; ++a) {
                target.stats.sum_x[a] += source.stats.sum_x[a];
            }
            for (std::size_t a = 0; a < merged.dim * merged.dim; ++a) {
                target.stats.sum_xx[a] += source.stats.sum_xx[a];
            }
        }
    }
    merged.log_likelihood = log_likelihood;
    for (std::size_t c = 0; c < merged.component_count; ++c) {
        ComponentView& component = merged.components[c];
        component.weight = ordered.front()->result.components[c].weight;
        component.mean = ordered.front()->result.components[c].mean;
        component.covariance = ordered.front()->result.components[c].covariance;
        component.empty = !(component.stats.n > 0.0L);
        component.recovered = false;
    }

    merged.metrics.sample_count = merged.sample_count;
    merged.metrics.component_count = merged.component_count;
    merged.metrics.pair_count =
        static_cast<std::uint64_t>(merged.sample_count) * merged.component_count;
    merged.metrics.responsibility_bytes =
        static_cast<std::uint64_t>(merged.sample_count) * merged.component_count *
        sizeof(double);
    merged.metrics.scratch_bytes =
        static_cast<std::uint64_t>(
            merged.component_count * sizeof(long double) * 2 +
            merged.dim * sizeof(long double));
    merged.metrics.scratch_ratio =
        merged.metrics.responsibility_bytes == 0
            ? 0.0
            : static_cast<double>(merged.metrics.scratch_bytes) /
                  static_cast<double>(merged.metrics.responsibility_bytes);
    merged.metrics.elapsed_seconds =
        std::accumulate(ordered.begin(), ordered.end(), 0.0, [](double sum, const auto* shard) {
            return sum + shard->result.metrics.elapsed_seconds;
        });
    if (merged.metrics.elapsed_seconds > 0.0) {
        merged.metrics.pairs_per_second =
            static_cast<double>(merged.metrics.pair_count) /
            merged.metrics.elapsed_seconds;
    }
    return merged;
}

namespace {

std::vector<long double> repaired_covariance(
    std::vector<long double> covariance,
    std::size_t dim,
    long double floor) {
    if (covariance.size() != dim * dim) {
        throw GmmError("covariance dimension mismatch during repair");
    }
    for (std::size_t i = 0; i < dim; ++i) {
        for (std::size_t j = i + 1; j < dim; ++j) {
            long double average = 0.5L * (covariance[i * dim + j] + covariance[j * dim + i]);
            covariance[i * dim + j] = average;
            covariance[j * dim + i] = average;
        }
        if (covariance[i * dim + i] < floor) {
            covariance[i * dim + i] = floor;
        }
    }
    long double jitter = std::max(floor, 1e-300L);
    for (int attempt = 0; attempt < 24; ++attempt) {
        Component probe;
        probe.id = "probe";
        probe.covariance = covariance;
        bool regularized = false;
        try {
            (void)cholesky_with_floor(probe, dim, 0.0L, regularized);
            return covariance;
        } catch (const GmmError&) {
            for (std::size_t i = 0; i < dim; ++i) {
                covariance[i * dim + i] += jitter;
            }
            jitter *= 4.0L;
        }
    }
    throw GmmError("unable to repair covariance to positive definiteness");
}

} // namespace

Model update_model(
    const Model& model,
    const EStepResult& estep,
    EmptyPolicy policy,
    long double empty_weight_floor,
    long double covariance_floor) {
    Model updated = normalize_model(model);
    if (estep.component_count != updated.components.size() ||
        estep.component_ids != canonical_component_ids(updated)) {
        throw GmmError("E-step result and model component identities differ");
    }
    if (estep.sample_count == 0) {
        return updated;
    }
    if (!(empty_weight_floor >= 0.0L) || !std::isfinite(empty_weight_floor)) {
        throw GmmError("empty_weight_floor must be finite and non-negative");
    }
    if (!(covariance_floor >= 0.0L) || !std::isfinite(covariance_floor)) {
        throw GmmError("covariance_floor must be finite and non-negative");
    }

    const std::size_t d = updated.dim;
    const long double sample_count = static_cast<long double>(estep.sample_count);
    std::vector<long double> next_weights(updated.components.size(), 0.0L);
    for (std::size_t c = 0; c < updated.components.size(); ++c) {
        Component& component = updated.components[c];
        const ComponentStats& stats = estep.components[c].stats;
        const long double nk = stats.n;
        if (nk > 0.0L) {
            next_weights[c] = nk / sample_count;
            component.mean.assign(d, 0.0L);
            for (std::size_t a = 0; a < d; ++a) {
                component.mean[a] = stats.sum_x[a] / nk;
            }
            component.covariance.assign(d * d, 0.0L);
            for (std::size_t a = 0; a < d; ++a) {
                for (std::size_t b = a; b < d; ++b) {
                    long double value = stats.sum_xx[a * d + b] / nk;
                    value -= component.mean[a] * component.mean[b];
                    if (a != b) {
                        value = 0.5L * (
                            value +
                            stats.sum_xx[b * d + a] / nk -
                            component.mean[b] * component.mean[a]);
                    }
                    component.covariance[a * d + b] = value;
                    component.covariance[b * d + a] = value;
                }
            }
            component.covariance =
                repaired_covariance(component.covariance, d, covariance_floor);
        } else {
            // Empty components retain identity and prior shape, but never prior
            // responsibilities or prior sufficient statistics.
            if (policy == EmptyPolicy::FloorWeight) {
                next_weights[c] = std::max(component.weight, empty_weight_floor);
            } else {
                next_weights[c] = component.weight;
            }
        }
    }

    long double weight_sum = std::accumulate(
        next_weights.begin(), next_weights.end(), 0.0L);
    if (!(weight_sum > 0.0L) || !std::isfinite(weight_sum)) {
        throw GmmError("updated component weights have zero total mass");
    }
    for (std::size_t c = 0; c < updated.components.size(); ++c) {
        updated.components[c].weight = next_weights[c] / weight_sum;
    }
    updated.covariance_floor = covariance_floor;
    return updated;
}

Trajectory run_em(
    const Model& model,
    const std::vector<Sample>& samples,
    const UpdateOptions& options) {
    Trajectory trajectory;
    trajectory.initial_model = normalize_model(model);
    Model current = trajectory.initial_model;
    std::vector<bool> was_empty(current.components.size(), false);
    std::vector<std::uint64_t> nonempty_updates(current.components.size(), 0);

    if (options.max_iterations == 0) {
        trajectory.final_estep = e_step(current, samples);
        trajectory.final_model = current;
        return trajectory;
    }

    for (std::size_t iteration = 0; iteration < options.max_iterations; ++iteration) {
        EStepResult estep = e_step(current, samples);
        for (std::size_t c = 0; c < estep.components.size(); ++c) {
            ComponentView& view = estep.components[c];
            const bool empty_now = view.empty;
            view.recovered = was_empty[c] && !empty_now;
            if (!empty_now) {
                nonempty_updates[c] += 1;
            }
            view.nonempty_updates = nonempty_updates[c];
            was_empty[c] = empty_now;
        }
        Model next = update_model(
            current,
            estep,
            options.empty_policy,
            options.empty_weight_floor,
            options.covariance_floor);

        UpdateStep step;
        step.iteration = iteration + 1;
        step.estep = estep;
        step.log_likelihood = estep.log_likelihood;
        step.model_after = next;
        step.component_ids = estep.component_ids;
        step.weights_after.reserve(next.components.size());
        for (const Component& component : next.components) {
            step.weights_after.push_back(static_cast<double>(component.weight));
        }
        trajectory.steps.push_back(std::move(step));
        trajectory.final_estep = trajectory.steps.back().estep;
        current = std::move(next);
    }
    trajectory.final_model = current;
    return trajectory;
}

} // namespace gmm
