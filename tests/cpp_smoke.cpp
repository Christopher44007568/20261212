#include "gmm_responsibility.hpp"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++failures;
    }
}

gmm::Model make_model() {
    gmm::Model model;
    model.dim = 1;
    model.covariance_floor = 1e-300L;
    for (int index = 0; index < 2; ++index) {
        gmm::Component component;
        component.id = index == 0 ? "left" : "right";
        component.weight = 0.5L;
        component.mean = {index == 0 ? -1.0L : 1.0L};
        component.covariance = {1.0L};
        model.components.push_back(std::move(component));
    }
    return model;
}

std::vector<gmm::Sample> make_samples() {
    return {
        {"s0", {0.0L}},
        {"s1", {-1.0L}},
        {"s2", {1.0L}},
        {"s3", {0.0L}},
    };
}

} // namespace

int main() {
    gmm::Model model = make_model();
    std::vector<gmm::Sample> samples = make_samples();
    gmm::EStepResult full = gmm::e_step(model, samples);
    require(full.sample_count == 4, "sample count");
    require(full.component_ids == std::vector<std::string>({"left", "right"}), "identities");
    for (std::size_t row = 0; row < full.sample_count; ++row) {
        long double sum = 0.0L;
        for (std::size_t col = 0; col < full.component_count; ++col) {
            sum += full.responsibilities[row * full.component_count + col];
        }
        require(std::fabs(static_cast<double>(sum) - 1.0) < 1e-15, "row normalization");
    }

    std::vector<std::string> shard_ids = {"right-half", "left-half"};
    std::vector<std::vector<gmm::Sample>> partitions = {
        {samples[2], samples[3]},
        {samples[0], samples[1]},
    };
    std::vector<gmm::ShardResult> shards =
        gmm::e_step_shards(model, shard_ids, partitions);
    gmm::EStepResult merged = gmm::merge_shards(shards);
    require(merged.sample_ids == std::vector<std::string>({"s0", "s1", "s2", "s3"}),
            "canonical sample order");
    for (std::size_t index = 0; index < merged.sample_count; ++index) {
        const auto full_row = static_cast<std::size_t>(std::stoi(merged.sample_ids[index].substr(1)));
        for (std::size_t col = 0; col < merged.component_count; ++col) {
            const long double left = merged.responsibilities[index * merged.component_count + col];
            const long double right =
                full.responsibilities[full_row * full.component_count + col];
            require(std::fabs(static_cast<double>(left - right)) < 1e-14,
                    "shard responsibility");
        }
    }

    gmm::UpdateOptions options;
    options.max_iterations = 3;
    gmm::Trajectory trajectory = gmm::run_em(model, samples, options);
    require(trajectory.steps.size() == 3, "trajectory length");
    for (const gmm::UpdateStep& step : trajectory.steps) {
        require(step.component_ids == std::vector<std::string>({"left", "right"}),
                "trajectory identities");
        long double weight_sum = 0.0L;
        for (const gmm::Component& component : step.model_after.components) {
            weight_sum += component.weight;
        }
        require(std::fabs(static_cast<double>(weight_sum) - 1.0) < 1e-15,
                "trajectory weight normalization");
    }

    if (failures == 0) {
        std::cout << "cpp smoke: ok\n";
    }
    return failures == 0 ? 0 : 1;
}
