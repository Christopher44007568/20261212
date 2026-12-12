#include "poisson_stream/poisson.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace poisson_stream;

namespace {

int checks = 0;
int failures = 0;

void check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

void check_close(Real actual, Real expected, Real tolerance,
                 const std::string& message) {
    const Real scale = std::max(1.0L, std::max(std::fabs(actual),
                                               std::fabs(expected)));
    check(std::fabs(actual - expected) <= tolerance * scale,
          message + " actual=" + format_real(actual) +
              " expected=" + format_real(expected));
}

Observation observation(std::string id, Real count, Real exposure,
                        std::vector<Real> features) {
    Observation row;
    row.id = std::move(id);
    row.count = count;
    row.exposure = exposure;
    row.features = std::move(features);
    return row;
}

Shard shard(std::string id, std::vector<Observation> rows,
            std::uint64_t update = 0) {
    Shard result;
    result.shard_id = std::move(id);
    result.observations = std::move(rows);
    result.update_number = update;
    return result;
}

void test_smoke() {
    Model model(std::vector<Real>{0.1L, -0.2L});
    Shard input = shard(
        "smoke",
        {observation("r1", 3, 2, {1, 0.2L}),
         observation("r2", 0, 1, {1, -0.3L}),
         observation("r3", 10, 100, {1, 0.1L})});
    const BatchResult result = evaluate_batch(model, input);
    check(result.observation_count == 3, "smoke row count");
    check(result.effective_observation_count == 3,
          "smoke effective row count");
    check(result.zero_event_count == 1, "smoke zero event count");
    check_close(result.log_likelihood_sum, -79.4109193723212056L, 1e-15L,
                "smoke likelihood");
    check_close(result.gradient_sum[0], 98.6258907315783849L, 1e-15L,
                "smoke gradient 0");
    check_close(result.gradient_sum[1], 9.3055520340701863L, 1e-15L,
                "smoke gradient 1");
    check_close(result.rows[0].gradient_factor, -0.8763269069092808L,
                1e-15L, "smoke row gradient sign");
}

void test_zero_and_missing() {
    Model model(2);
    Shard input = shard(
        "zero-events",
        {observation("zero", 0, 2, {1, 0}),
         observation("placeholder", 0, 0, {1, 0}),
         observation("positive", 1, 3, {1, 1})});
    const BatchResult batch = evaluate_batch(model, input);
    check(batch.effective_observation_count == 2,
          "zero exposure excluded from effective rows");
    check(batch.exposure_sum == 5, "zero exposure excluded from exposure");
    check(batch.zero_event_count == 1, "zero event retained");
    check(batch.zero_exposure_count == 1, "zero exposure diagnosed");
    check_close(batch.rows[0].log_likelihood, -2.0L, 1e-15L,
                "zero event likelihood");

    Trainer trainer(model);
    Shard positive_zero = shard(
        "bad-zero", {observation("bad", 1, 0, {1, 0})});
    bool rejected = false;
    try {
        trainer.add_shard(positive_zero);
    } catch (const OffsetIntegrityError&) {
        rejected = true;
    }
    check(rejected, "positive count with zero exposure rejected");
    check(trainer.update_number() == 0, "zero exposure keeps update watermark");
    check(trainer.pending_observation_count() == 0,
          "zero exposure does not advance state");

    Shard missing = shard(
        "missing", {observation("m", 1,
                                std::numeric_limits<Real>::quiet_NaN(),
                                {1, 0})});
    rejected = false;
    try {
        trainer.add_shard(missing);
    } catch (const OffsetIntegrityError&) {
        rejected = true;
    }
    check(rejected, "missing offset rejected");
    check(trainer.pending_observation_count() == 0,
          "missing offset does not advance state");

    Shard corrected = shard(
        "corrected", {observation("m", 1, 4, {1, 0})});
    const BatchResult accepted = trainer.add_shard(corrected);
    check(accepted.exposure_sum == 4, "corrected exposure counted");
    check(trainer.pending_observation_count() == 1,
          "corrected observation retained");
}

void test_offset_binding() {
    Observation with_offset = observation("o", 2, 5, {1, -1});
    with_offset.offset = std::log(5.0L);
    with_offset.has_offset = true;
    check_close(evaluate_batch(Model(2), shard("ok", {with_offset}))
                    .rows[0]
                    .linear_predictor,
                std::log(5.0L), 1e-15L, "explicit offset accepted");

    Observation mismatch = with_offset;
    mismatch.offset += 0.01L;
    bool rejected = false;
    try {
        evaluate_batch(Model(2), shard("mismatch", {mismatch}));
    } catch (const OffsetIntegrityError&) {
        rejected = true;
    }
    check(rejected, "explicit offset must bind its exposure");

    Observation offset_only;
    offset_only.id = "offset-only";
    offset_only.count = 2;
    offset_only.exposure = std::numeric_limits<Real>::quiet_NaN();
    offset_only.features = {1, 0};
    offset_only.offset = std::log(5.0L);
    offset_only.has_offset = true;
    const BatchResult offset_batch =
        evaluate_batch(Model(2), shard("offset-only", {offset_only}));
    check_close(offset_batch.exposure_sum, 5.0L, 1e-15L,
                "offset-only derives exposure");
    check_close(offset_batch.rows[0].linear_predictor, std::log(5.0L),
                1e-15L, "offset-only linear predictor");
    offset_only.exposure = 0.0L;
    const BatchResult default_offset_batch =
        evaluate_batch(Model(2), shard("offset-only-zero", {offset_only}));
    check_close(default_offset_batch.exposure_sum, 5.0L, 1e-15L,
                "explicit offset overrides zero exposure placeholder");

    Shard baseline = shard(
        "fingerprint", {observation("a", 0, 2, {1}),
                        observation("b", 1, 4, {1})});
    const std::string fingerprint =
        evaluate_batch(Model(1), baseline).offset_fingerprint;
    baseline.expected_offset_fingerprint = fingerprint;
    evaluate_batch(Model(1), baseline);
    baseline.observations[1].exposure = 8;
    rejected = false;
    try {
        evaluate_batch(Model(1), baseline);
    } catch (const OffsetIntegrityError&) {
        rejected = true;
    }
    check(rejected, "offset fingerprint binds exposure");
}

void test_empty_tail_and_numbers() {
    Trainer trainer(Model(2),
                    TrainerConfig{0.1L, 0.0L, true, true, false});
    Shard empty;
    empty.shard_id = "empty";
    const BatchResult empty_batch = trainer.add_shard(empty);
    check(empty_batch.exposure_sum == 0, "empty shard exposure zero");
    StepResult empty_step = trainer.step();
    check(empty_step.empty_step && !empty_step.applied,
          "empty shard is an empty step");
    check(trainer.update_number() == 0,
          "empty shard does not advance update number");

    Shard first = shard(
        "first", {observation("f1", 2, 3, {1, 0}),
                  observation("tail", 7, 11, {1, 1})});
    trainer.add_shard(first);
    StepResult one = trainer.step();
    check(one.update_number == 1, "first canonical update number");
    check_close(one.count_sum, 9, 0, "tail observation retained");
    check_close(one.exposure_sum, 14, 0, "tail exposure retained");

    Shard second = shard(
        "second", {observation("s", 1, 2, {1, 0})});
    trainer.add_shard(second);
    check(trainer.step().update_number == 2,
          "second canonical update number");
    bool old_rejected = false;
    try {
        trainer.add_shard(first);
    } catch (const ReplayError&) {
        old_rejected = true;
    }
    check(old_rejected, "older committed shard replay rejected");
    Trainer loaded_old = Trainer::from_checkpoint(trainer.checkpoint());
    old_rejected = false;
    try {
        loaded_old.add_shard(first);
    } catch (const ReplayError&) {
        old_rejected = true;
    }
    check(old_rejected, "replay filter survives checkpoint recovery");
}

void test_reorder_and_recovery() {
    Model model(std::vector<Real>{-0.2L, 0.1L});
    TrainerConfig config{0.03L, 0.0L, true, true, false};
    std::vector<Shard> shards = {
        shard("a", {observation("a0", 0, 2, {1, 0.2L}),
                    observation("a1", 3, 5, {1, -0.4L})}),
        shard("b", {observation("b0", 1, 1, {1, 0.7L}),
                    observation("b1", 9, 20, {1, 0.1L})}),
        shard("c", {observation("c0", 4, 8, {1, -0.2L}),
                    observation("c1", 0, 3, {1, 0.4L})})};

    Trainer forward(model, config);
    forward.add_shard(shards[0]);
    forward.add_shard(shards[1]);
    const std::string checkpoint = forward.checkpoint();
    Trainer resumed = Trainer::from_checkpoint(checkpoint);
    const auto tail = resumed.add_shard(shards[2]);
    check(tail.update_number == 1, "recovery update number");
    const StepResult recovered = resumed.step();
    check(recovered.update_number == 1,
          "recovery committed update watermark");

    Trainer reversed(model, config);
    reversed.add_shard(shards[2]);
    reversed.add_shard(shards[1]);
    reversed.add_shard(shards[0]);
    const StepResult reordered = reversed.step();
    check(reordered.update_number == 1, "reordered update number");
    for (std::size_t d = 0; d < model.dim(); ++d) {
        check_close(recovered.beta_after[d], reordered.beta_after[d], 1e-18L,
                    "reordered trajectory matches");
    }

    bool rejected = false;
    try {
        resumed.add_shard(shards[0]);
    } catch (const ReplayError&) {
        rejected = true;
    }
    check(rejected, "committed shard replay rejected");

    Trainer duplicate(model, config);
    duplicate.add_shard(shards[0]);
    rejected = false;
    try {
        duplicate.add_shard(shards[0]);
    } catch (const ReplayError&) {
        rejected = true;
    }
    check(rejected, "duplicate pending shard rejected");

    const std::string path = "build/test-checkpoint.ckpt";
    resumed.save_checkpoint(path);
    Trainer loaded = Trainer::load_checkpoint(path);
    check(loaded.update_number() == 1, "checkpoint file round trip");
    std::string corrupted = checkpoint;
    corrupted[corrupted.size() / 2] ^= 1;
    rejected = false;
    try {
        Trainer::from_checkpoint(corrupted);
    } catch (const PoissonError&) {
        rejected = true;
    }
    check(rejected, "corrupted checkpoint rejected");
}

void test_extreme_numerics() {
    Model model(std::vector<Real>{-690.0L});
    Observation long_exposure{"long", 0, std::exp(690.0L), {1}};
    long_exposure.count = 0;
    const BatchResult long_batch =
        evaluate_batch(model, shard("long", {long_exposure}));
    check(std::isfinite(long_batch.rows[0].log_likelihood),
          "long exposure likelihood finite");
    check_close(long_batch.rows[0].mean, 1.0L, 1e-14L,
                "long exposure offset");

    Model zero(1);
    Observation extreme{"extreme", 1.0e18L, 1, {1}};
    const BatchResult extreme_batch =
        evaluate_batch(zero, shard("extreme", {extreme}));
    const Real expected = -std::lgamma(1.0e18L + 1.0L);
    const Real relative =
        std::fabs(extreme_batch.rows[0].log_likelihood - expected) /
        std::fabs(expected);
    check(relative < 1e-15L,
          "extreme count relative precision actual=" +
              format_real(extreme_batch.rows[0].log_likelihood) +
              " expected=" + format_real(expected) +
              " relative=" + format_real(relative));
}

void test_state_size_is_bounded() {
    auto make_bounded = [](std::size_t rows) {
        Shard input;
        input.shard_id = "bounded";
        input.observations.reserve(rows);
        for (std::size_t i = 0; i < rows; ++i) {
            input.observations.push_back(
                observation("r" + std::to_string(i), 1, 2, {1, 0}));
        }
        return input;
    };
    Trainer small(Model(2));
    small.add_shard(make_bounded(32), false);
    const std::size_t small_size = small.checkpoint().size();
    Trainer large(Model(2));
    large.add_shard(make_bounded(20000), false);
    const std::size_t large_size = large.checkpoint().size();
    check(large_size < small_size + 256,
          "trainer state does not grow with observation rows");
}

}  // namespace

int main() {
    test_smoke();
    test_zero_and_missing();
    test_offset_binding();
    test_empty_tail_and_numbers();
    test_reorder_and_recovery();
    test_extreme_numerics();
    test_state_size_is_bounded();
    std::cout << "core checks=" << checks << " failures=" << failures << '\n';
    return failures == 0 ? 0 : 1;
}
