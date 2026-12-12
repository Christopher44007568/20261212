#include "cumulative_link/ordinal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace cumulative_link;

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << "\n";
    }
}

void near(double actual, double expected, double tolerance,
          const std::string& message) {
    ++checks;
    if (!(std::fabs(actual - expected) <= tolerance)) {
        ++failures;
        std::cerr << "FAIL: " << message << " actual=" << actual
                  << " expected=" << expected << " tolerance=" << tolerance
                  << "\n";
    }
}

Model make_model(std::vector<LevelId> levels, std::size_t dim,
                 LinkFunction link = LinkFunction::Logit,
                 std::size_t spacing_index = 0) {
    Model model(LevelUniverse(std::move(levels)), dim, link);
    for (std::size_t d = 0; d < dim; ++d) {
        model.beta[d] = 0.11 * static_cast<double>(d + 1) - 0.23;
    }
    const double spacing = 0.7 + 0.03 * static_cast<double>(spacing_index);
    const double center =
        0.5 * static_cast<double>(model.thresholds.size() - 1);
    for (std::size_t k = 0; k < model.thresholds.size(); ++k) {
        model.thresholds[k] =
            (static_cast<double>(k) - center) * spacing;
    }
    return model;
}

std::vector<Observation> make_observations(std::size_t n,
                                           const std::vector<LevelId>& levels,
                                           std::size_t dim,
                                           std::uint64_t seed = 17) {
    std::vector<Observation> observations;
    observations.reserve(n);
    std::uint64_t state = seed;
    auto next = [&]() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state;
    };
    for (std::size_t i = 0; i < n; ++i) {
        Observation observation;
        // Only a subset of labels occurs; duplicates, ties and zero weights
        // are deliberately possible.
        const std::size_t label_pool[] = {0, 2, 2, 4, levels.size() - 1};
        observation.level = levels[label_pool[next() % 5]];
        observation.features.resize(dim);
        for (std::size_t d = 0; d < dim; ++d) {
            observation.features[d] =
                static_cast<double>((next() >> 11) % 7) * 0.125 - 0.25;
        }
        const std::uint64_t weight_selector = next() % 11;
        observation.weight = weight_selector == 0 ? 0.0
                              : weight_selector < 3 ? 0.5
                              : weight_selector < 4 ? 2.0
                                                    : 1.0;
        observation.sample_id = "row-" + std::to_string(i % 13);
        observations.push_back(std::move(observation));
    }
    return observations;
}

std::vector<Shard> make_shards(const std::vector<Observation>& observations,
                               std::size_t shard_count) {
    std::vector<Shard> shards(shard_count);
    for (std::size_t s = 0; s < shard_count; ++s) {
        shards[s].shard_id = "shard-" + std::to_string(s);
    }
    for (std::size_t i = 0; i < observations.size(); ++i) {
        shards[i % shard_count].observations.push_back(observations[i]);
    }
    return shards;
}

double batch_loss(const Model& model,
                  const std::vector<Observation>& observations) {
    return evaluate_batch(model, observations).loss_sum;
}

void test_level_and_missing_level_contract() {
    const std::vector<LevelId> levels = {10, 20, 30, 40, 50, 60};
    Model model = make_model(levels, 2);
    std::vector<Observation> observations = {
        {10, {0.1, 0.2}, 1.0, "a"},
        {30, {0.2, -0.1}, 2.0, "b"},
        {60, {1.0, 0.4}, 1.0, "c"},
        {30, {0.2, -0.1}, 2.0, "b"},
    };
    const BatchResult result = evaluate_batch(model, observations);
    check(result.level_ids == levels, "declared level identity is preserved");
    check(result.threshold_ids.size() == 5, "one threshold per adjacent declared level");
    check(result.threshold_ids[0] == "threshold:10|20",
          "threshold identity uses declared level ids");
    check(result.threshold_ids[4] == "threshold:50|60",
          "tail threshold identity is not skipped");
    check(result.level_counts ==
              std::vector<std::uint64_t>({1, 0, 2, 0, 0, 1}),
          "empty levels remain explicit zero counts");
    check(result.empty_level_count == 3, "empty level count is exact");
    check(result.cumulative.size() == 4 * 6, "every observation has every level");
    for (std::size_t i = 0; i < 4; ++i) {
        double previous = 0.0;
        double probability_sum = 0.0;
        for (std::size_t k = 0; k < 6; ++k) {
            const double cumulative =
                result.cumulative[i * 6 + k];
            check(cumulative >= previous, "cumulative probability is ordered");
            check(cumulative >= 0.0 && cumulative <= 1.0,
                  "cumulative probability is bounded");
            previous = cumulative;
            probability_sum += result.class_probability[i * 6 + k];
        }
        near(result.cumulative[i * 6 + 5], 1.0, 0.0,
             "tail cumulative probability is exactly one");
        near(probability_sum, 1.0, 1.0e-14,
             "category probabilities sum to one across missing levels");
    }
    near(result.level_weights[1], 0.0, 0.0, "empty level has zero weight");
    near(result.level_weights[2], 4.0, 0.0, "duplicate samples are not deduplicated");
}

void test_gradient_against_central_difference() {
    for (LinkFunction link : {LinkFunction::Logit, LinkFunction::Probit,
                              LinkFunction::Cauchit, LinkFunction::Cloglog}) {
        Model model = make_model({-2, -1, 0, 1, 2, 3}, 3, link);
        std::vector<Observation> observations = {
            {-2, {0.4, -0.2, 0.1}, 1.0, "a"},
            {0, {-0.3, 0.5, 0.2}, 2.0, "b"},
            {1, {0.2, -0.7, 0.4}, 0.5, "c"},
            {3, {0.8, 0.1, -0.6}, 1.5, "d"},
            {2, {0.2, -0.7, 0.4}, 1.0, "c"},
        };
        const BatchResult analytic = evaluate_batch(model, observations);
        const double epsilon = 2.0e-6;
        for (std::size_t d = 0; d < model.beta.size(); ++d) {
            Model plus = model;
            Model minus = model;
            plus.beta[d] += epsilon;
            minus.beta[d] -= epsilon;
            const double numeric =
                (batch_loss(plus, observations) -
                 batch_loss(minus, observations)) /
                (2.0 * epsilon);
            near(analytic.grad_beta_sum[d], numeric, 5.0e-5,
                 "beta gradient for " + link_name(link));
        }
        for (std::size_t k = 0; k < model.thresholds.size(); ++k) {
            Model plus = model;
            Model minus = model;
            plus.thresholds[k] += epsilon;
            minus.thresholds[k] -= epsilon;
            const double numeric =
                (batch_loss(plus, observations) -
                 batch_loss(minus, observations)) /
                (2.0 * epsilon);
            near(analytic.grad_thresholds_sum[k], numeric, 5.0e-5,
                 "threshold gradient for " + link_name(link));
        }
    }
}

void test_duplicates_ties_and_zero_weights() {
    Model model = make_model({0, 1, 2, 3}, 2);
    std::vector<Observation> one = {
        {0, {0.2, 0.2}, 1.0, "same"},
        {2, {0.2, 0.2}, 2.0, "same"},
        {1, {0.2, 0.2}, 0.0, "zero"},
    };
    std::vector<Observation> twice;
    twice.insert(twice.end(), one.begin(), one.end());
    twice.insert(twice.end(), one.begin(), one.end());
    const BatchResult a = evaluate_batch(model, one);
    const BatchResult b = evaluate_batch(model, twice);
    near(b.loss_sum, 2.0 * a.loss_sum, 1.0e-12,
         "identical duplicate observations contribute twice");
    near(b.grad_beta_sum[0], 2.0 * a.grad_beta_sum[0], 1.0e-12,
         "duplicate gradient is not deduplicated");
    check(b.level_counts[0] == 2 * a.level_counts[0],
          "duplicate label counts are preserved");
    check(b.zero_weight_count == 2 && b.positive_weight_count == 4,
          "zero-weight count is tracked separately");
    near(a.grad_beta_sum[0],
         evaluate_batch(model, {one[0], one[1]}).grad_beta_sum[0],
         1.0e-14, "zero-weight observation does not alter gradient");
}

void test_threshold_order_failure() {
    std::vector<Observation> observations = {{0, {0.0}, 1.0, "a"}};
    Model invalid = make_model({0, 1, 2}, 1);
    invalid.thresholds = {0.5, 0.5};
    bool threw = false;
    try {
        evaluate_batch(invalid, observations);
    } catch (const ProbabilityOrderError&) {
        threw = true;
    }
    check(threw, "equal adjacent thresholds are rejected");
    invalid.thresholds = {1.0, -1.0};
    threw = false;
    try {
        evaluate_batch(invalid, observations);
    } catch (const ProbabilityOrderError&) {
        threw = true;
    }
    check(threw, "descending thresholds are rejected");

    Model tight = make_model({0, 1, 2}, 1);
    tight.thresholds = {0.0, 1.0e-6};
    TrainerConfig config;
    config.learning_rate = 1.0;
    config.minimum_learning_rate = 0.75;
    Trainer trainer(tight, config);
    Shard shard;
    shard.shard_id = "order";
    shard.observations = {{0, {0.0}, 1.0, "a"}};
    trainer.add_shard(shard);
    threw = false;
    try {
        trainer.step();
    } catch (const ProbabilityOrderError&) {
        threw = true;
    }
    check(threw, "an update that cannot preserve threshold order fails");
}

void test_single_level_and_empty_batch() {
    Model model = make_model({42}, 2);
    std::vector<Observation> observations = {
        {42, {1.0, 2.0}, 1.0, "a"},
        {42, {-1.0, 0.0}, 0.0, "b"},
    };
    const BatchResult result = evaluate_batch(model, observations);
    check(result.thresholds.empty(), "one effective level has no thresholds");
    check(result.cumulative[0] == 1.0 && result.cumulative[1] == 1.0,
          "one-level cumulative probability is one");
    near(result.loss_sum, 0.0, 0.0, "one-level loss is zero");
    const BatchResult empty = evaluate_batch(model, {});
    check(empty.observation_count == 0, "empty batch count is zero");
    check(empty.empty_level_count == 1, "empty batch reports empty levels");
    near(empty.loss_mean, 0.0, 0.0, "empty batch has zero mean loss");
}

void test_shard_reorder_and_checkpoint_resume() {
    Model model = make_model({0, 1, 2, 3, 4, 5, 6}, 4);
    const std::vector<Observation> observations =
        make_observations(2500, {0, 1, 2, 3, 4, 5, 6}, 4, 12345);
    const std::vector<Shard> shards = make_shards(observations, 7);

    TrainerConfig config;
    config.learning_rate = 0.03;
    config.l2_beta = 0.0001;

    Trainer forward(model, config);
    for (const Shard& shard : shards) forward.add_shard(shard);
    const StepResult forward_step = forward.step();

    Trainer reverse(model, config);
    for (auto it = shards.rbegin(); it != shards.rend(); ++it) {
        reverse.add_shard(*it);
    }
    const StepResult reverse_step = reverse.step();
    near(reverse_step.loss_sum, forward_step.loss_sum, 1.0e-9,
         "shard reorder preserves loss");
    for (std::size_t d = 0; d < model.beta.size(); ++d) {
        near(reverse_step.grad_beta_sum[d], forward_step.grad_beta_sum[d],
             1.0e-9, "shard reorder preserves beta gradient");
        near(reverse_step.model.beta[d], forward_step.model.beta[d], 1.0e-10,
             "shard reorder preserves beta trajectory");
    }
    for (std::size_t k = 0; k < model.thresholds.size(); ++k) {
        near(reverse_step.grad_thresholds_sum[k],
             forward_step.grad_thresholds_sum[k], 1.0e-9,
             "shard reorder preserves threshold gradient");
        near(reverse_step.model.thresholds[k],
             forward_step.model.thresholds[k], 1.0e-10,
             "shard reorder preserves threshold trajectory");
    }

    Trainer interrupted(model, config);
    interrupted.add_shard(shards[0]);
    interrupted.add_shard(shards[1]);
    const std::string checkpoint = interrupted.checkpoint();
    Trainer restored = Trainer::from_checkpoint(checkpoint);
    for (std::size_t i = 2; i < shards.size(); ++i) {
        restored.add_shard(shards[i]);
    }
    const StepResult restored_step = restored.step();
    near(restored_step.loss_sum, forward_step.loss_sum, 1.0e-12,
         "checkpoint resume preserves loss exactly");
    for (std::size_t d = 0; d < model.beta.size(); ++d) {
        near(restored_step.grad_beta_sum[d], forward_step.grad_beta_sum[d],
             1.0e-12, "checkpoint resume preserves beta gradient");
        near(restored_step.model.beta[d], forward_step.model.beta[d], 1.0e-12,
             "checkpoint resume preserves beta trajectory");
    }

    bool duplicate_threw = false;
    Trainer duplicate(model, config);
    duplicate.add_shard(shards[0]);
    try {
        duplicate.add_shard(shards[0]);
    } catch (const InputError&) {
        duplicate_threw = true;
    }
    check(duplicate_threw, "staging the same shard twice is rejected");

    Trainer empty_ok(model, config);
    Shard empty;
    empty.shard_id = "empty";
    const BatchResult empty_result = empty_ok.add_shard(empty);
    check(empty_result.observation_count == 0, "empty shard is accepted");
    check(empty_ok.staged_shard_count() == 1, "empty shard still consumes its id");
}

void test_multi_step_trajectory_and_state_shape() {
    const Model initial = make_model({0, 1, 2, 3, 4, 5}, 3);
    const std::vector<Observation> observations =
        make_observations(1600, {0, 1, 2, 3, 4, 5}, 3, 999);
    const std::vector<Shard> shards = make_shards(observations, 6);
    TrainerConfig config;
    config.learning_rate = 0.02;

    Trainer forward(initial, config);
    Trainer reverse(initial, config);
    for (int epoch = 0; epoch < 4; ++epoch) {
        for (const Shard& shard : shards) forward.add_shard(shard);
        for (auto it = shards.rbegin(); it != shards.rend(); ++it) {
            reverse.add_shard(*it);
        }
        forward.step();
        reverse.step();
    }
    for (std::size_t d = 0; d < initial.beta.size(); ++d) {
        near(reverse.model().beta[d], forward.model().beta[d], 1.0e-10,
             "multi-step node reorder trajectory");
    }
    for (std::size_t k = 0; k < initial.thresholds.size(); ++k) {
        near(reverse.model().thresholds[k], forward.model().thresholds[k],
             1.0e-10, "multi-step threshold trajectory");
    }

    Trainer one(initial, config);
    Trainer two(initial, config);
    Shard large;
    large.shard_id = "large";
    large.observations = observations;
    one.add_shard(large);
    Shard tiny;
    tiny.shard_id = "large";
    tiny.observations.assign(observations.begin(), observations.begin() + 3);
    two.add_shard(tiny);
    // The ledger id is identical, so the difference is only the hidden batch
    // size.  Trainer state must not retain observation rows.
    check(one.state_bytes() <= two.state_bytes() + 64,
          "trainer state does not grow with observation count");

    Trainer two_levels(make_model({0, 1}, 3), config);
    std::vector<LevelId> many_levels;
    for (LevelId level = 0; level < 64; ++level) many_levels.push_back(level);
    Trainer sixty_four_levels(make_model(many_levels, 3), config);
    check(sixty_four_levels.state_bytes() > two_levels.state_bytes(),
          "trainer state grows with effective level count");
}

void test_checkpoint_roundtrip_and_live_ledger() {
    Model model = make_model({1, 3, 5, 7}, 2);
    TrainerConfig config;
    config.learning_rate = 0.04;
    config.l2_beta = 0.001;
    Trainer trainer(model, config);
    Shard shard;
    shard.shard_id = "worker/a with spaces";
    shard.observations = {{1, {0.1, 0.2}, 1.0, "a"},
                          {5, {0.4, -0.2}, 2.0, "b"}};
    trainer.add_shard(shard);
    const std::string text = trainer.checkpoint();
    Trainer restored = Trainer::from_checkpoint(text);
    check(restored.step_number() == trainer.step_number(),
          "checkpoint restores step number");
    check(restored.staged_shard_count() == 1,
          "checkpoint restores staged shard ledger");
    bool duplicate_threw = false;
    try {
        restored.add_shard(shard);
    } catch (const InputError&) {
        duplicate_threw = true;
    }
    check(duplicate_threw, "resume cannot reuse an already staged shard");
}

}  // namespace

int main() {
    test_level_and_missing_level_contract();
    test_gradient_against_central_difference();
    test_duplicates_ties_and_zero_weights();
    test_threshold_order_failure();
    test_single_level_and_empty_batch();
    test_shard_reorder_and_checkpoint_resume();
    test_multi_step_trajectory_and_state_shape();
    test_checkpoint_roundtrip_and_live_ledger();
    if (failures != 0) {
        std::cerr << failures << " of " << checks << " checks failed\n";
        return 1;
    }
    std::cout << "all " << checks << " checks passed\n";
    return 0;
}
