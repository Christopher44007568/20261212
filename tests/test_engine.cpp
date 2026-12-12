#include <algorithm>
#include <cmath>
#include <vector>

#include "fusion/engine.hpp"
#include "test_harness.hpp"

using namespace fusion;

namespace {

Observation make_obs(uint32_t sensor, uint32_t generation, uint64_t version,
                     double timestamp, double x, double y) {
    Observation obs;
    obs.sensor_id = sensor;
    obs.generation = generation;
    obs.version = version;
    obs.timestamp = timestamp;
    obs.position[0] = x;
    obs.position[1] = y;
    return obs;
}

EngineConfig test_config() {
    EngineConfig config;
    config.reorder_window = 8;
    config.process_noise = 0.1;
    config.initial_variance = 1.0e4;
    config.default_measurement_variance = 0.25;
    config.strict_batch = true;
    return config;
}

void test_basic_outputs() {
    FusionEngine<> engine(test_config());
    engine.add_member(0);
    std::vector<Posterior> outputs;
    engine.set_sink([&](const Posterior& p) { outputs.push_back(p); });

    std::vector<Observation> batch;
    for (uint64_t v = 0; v < 5; ++v) {
        batch.push_back(make_obs(0, 1, v, 1.0 + 0.1 * v,
                                 1.0 + 0.05 * v, 2.0 - 0.02 * v));
    }
    CommitResult result = engine.submit(batch);

    CHECK("basic: all five applied", result.applied == 5);
    CHECK("basic: committed", result.committed);
    CHECK("basic: five posteriors", outputs.size() == 5);
    CHECK("basic: versions in order",
          outputs[0].version == 0 && outputs[4].version == 4);
    CHECK("basic: global sequence monotonic",
          outputs[0].global_seq == 1 && outputs[4].global_seq == 5);
    CHECK("basic: finite sigma",
          std::isfinite(outputs.back().position_sigma[0]) &&
          outputs.back().position_sigma[0] > 0.0);
    CHECK("basic: innovation finite",
          std::isfinite(outputs.front().innovation[0]));
}

void test_reorder_and_gap() {
    FusionEngine<> engine(test_config());
    engine.add_member(0);
    std::vector<Posterior> outputs;
    engine.set_sink([&](const Posterior& p) { outputs.push_back(p); });

    std::vector<Observation> first;
    first.push_back(make_obs(0, 1, 1, 1.1, 0.1, 0.0));
    first.push_back(make_obs(0, 1, 0, 1.0, 0.0, 0.0));
    first.push_back(make_obs(0, 1, 2, 1.2, 0.2, 0.0));
    CHECK("reorder: first batch applies three", engine.submit(first).applied == 3);

    std::vector<Observation> second;
    second.push_back(make_obs(0, 1, 4, 1.4, 0.4, 0.0));
    second.push_back(make_obs(0, 1, 5, 1.5, 0.5, 0.0));
    CommitResult gap_result = engine.submit(second);
    CHECK("reorder: missing version three is aged, five applied",
          gap_result.applied == 2);
    CHECK("reorder: emitted versions skip gap",
          outputs.size() == 5 &&
          outputs[3].version == 4 && outputs[4].version == 5);
}

void test_duplicates() {
    FusionEngine<> engine(test_config());
    engine.add_member(0);

    std::vector<Observation> batch;
    batch.push_back(make_obs(0, 1, 0, 1.0, 0.0, 0.0));
    batch.push_back(make_obs(0, 1, 1, 1.1, 0.1, 0.0));
    batch.push_back(make_obs(0, 1, 0, 1.0, 0.0, 0.0));
    CommitResult result = engine.submit(batch);

    CHECK("dup: strict batch not committed", !result.committed);
    CHECK("dup: nothing applied across breakpoint", result.applied == 0);
    CHECK("dup: one duplicate reject", result.rejected == 1);
    CHECK("dup: reason is duplicate version",
          result.rejects.front().reason == RejectReason::DuplicateVersion);
    CHECK("dup: global sequence unchanged", engine.global_seq() == 0);

    std::vector<Observation> clean;
    clean.push_back(make_obs(0, 1, 0, 1.0, 0.0, 0.0));
    clean.push_back(make_obs(0, 1, 1, 1.1, 0.1, 0.0));
    CHECK("dup: clean batch commits after abort",
          engine.submit(clean).applied == 2);

    std::vector<Observation> late;
    late.push_back(make_obs(0, 1, 0, 1.0, 0.0, 0.0));
    CommitResult late_result = engine.submit(late);
    CHECK("dup: replayed old version rejected",
          late_result.rejected == 1 && late_result.applied == 0);
    CHECK("dup: replay does not advance state", engine.global_seq() == 2);
}

void test_clock_rollback() {
    FusionEngine<> engine(test_config());
    engine.add_member(0);

    std::vector<Observation> good;
    good.push_back(make_obs(0, 1, 0, 2.0, 0.0, 0.0));
    good.push_back(make_obs(0, 1, 1, 2.1, 0.1, 0.0));
    CHECK("rollback: forward batch commits", engine.submit(good).applied == 2);

    std::vector<Observation> backwards;
    backwards.push_back(make_obs(0, 1, 2, 2.2, 0.2, 0.0));
    backwards.push_back(make_obs(0, 1, 3, 1.9, 0.3, 0.0));
    CommitResult result = engine.submit(backwards);
    CHECK("rollback: backward timestamp aborts batch", !result.committed);
    CHECK("rollback: no observation crosses breakpoint", result.applied == 0);
    CHECK("rollback: reason recorded",
          result.rejects.front().reason == RejectReason::ClockRollback);
    CHECK("rollback: sequence still at two", engine.global_seq() == 2);
}

void test_rejoin_generation() {
    FusionEngine<> engine(test_config());
    engine.add_member(0);

    std::vector<Observation> first_life;
    first_life.push_back(make_obs(0, 1, 0, 1.0, 0.0, 0.0));
    first_life.push_back(make_obs(0, 1, 1, 1.1, 0.1, 0.0));
    CHECK("rejoin: first life applies", engine.submit(first_life).applied == 2);

    engine.remove_member(0);
    engine.add_member(0);

    // The new life starts generation two and resets its local version watermark.
    std::vector<Observation> new_life;
    new_life.push_back(make_obs(0, 2, 0, 5.0, 2.0, 2.0));
    CommitResult fresh = engine.submit(new_life);
    CHECK("rejoin: new generation accepted", fresh.applied == 1);

    // Stale observations from the disconnected life must never touch state.
    std::vector<Observation> stale;
    stale.push_back(make_obs(0, 1, 0, 1.0, 0.0, 0.0));
    stale.push_back(make_obs(0, 1, 5, 1.5, 0.5, 0.0));
    CommitResult stale_result = engine.submit(stale);
    CHECK("rejoin: stale generation rejected",
          stale_result.rejected == 1 && stale_result.applied == 0);
    CHECK("rejoin: every reject is stale generation",
          std::all_of(stale_result.rejects.begin(), stale_result.rejects.end(),
                      [](const RejectedRecord& r) {
                          return r.reason == RejectReason::StaleGeneration;
                      }));
    CHECK("rejoin: sequence stays at three", engine.global_seq() == 3);
}

void test_empty_batch_and_unknown() {
    FusionEngine<> engine(test_config());
    engine.add_member(0);
    CommitResult empty = engine.submit({});
    CHECK("empty: committed with zero work",
          empty.committed && empty.applied == 0 && empty.rejected == 0);

    std::vector<Observation> unknown;
    unknown.push_back(make_obs(7, 1, 0, 1.0, 0.0, 0.0));
    CommitResult result = engine.submit(unknown);
    CHECK("empty: unknown sensor rejected",
          !result.committed && result.applied == 0 &&
          result.rejects.front().reason == RejectReason::UnknownSensor);
}

void test_non_strict_mode() {
    EngineConfig config = test_config();
    config.strict_batch = false;
    FusionEngine<> engine(config);
    engine.add_member(0);

    std::vector<Observation> batch;
    batch.push_back(make_obs(0, 1, 0, 1.0, 0.0, 0.0));
    batch.push_back(make_obs(0, 1, 1, 1.1, 0.1, 0.0));
    batch.push_back(make_obs(0, 1, 1, 1.1, 0.1, 0.0));
    batch.push_back(make_obs(0, 1, 2, 1.2, 0.2, 0.0));
    CommitResult result = engine.submit(batch);
    CHECK("lenient: valid records still applied", result.applied == 3);
    CHECK("lenient: duplicate recorded once", result.rejected == 1);
    CHECK("lenient: global sequence counts unique work",
          engine.global_seq() == 3);
}

void test_multi_sensor_merge() {
    FusionEngine<> engine(test_config());
    engine.add_member(0, 0.2);
    engine.add_member(1, 0.4);
    std::vector<Posterior> outputs;
    engine.set_sink([&](const Posterior& p) { outputs.push_back(p); });

    std::vector<Observation> batch;
    batch.push_back(make_obs(1, 1, 0, 1.0, 1.0, 1.0));
    batch.push_back(make_obs(0, 1, 1, 1.1, 0.1, 0.1));
    batch.push_back(make_obs(0, 1, 0, 1.0, 0.0, 0.0));
    batch.push_back(make_obs(1, 1, 1, 1.1, 1.1, 1.1));
    CommitResult result = engine.submit(batch);
    CHECK("multi: four unique observations applied", result.applied == 4);
    CHECK("multi: emitted in global version order",
          outputs[0].version == 0 && outputs[1].version == 0 &&
          outputs[2].version == 1 && outputs[3].version == 1);
    CHECK("multi: sensor ids preserved on posteriors",
          outputs[0].sensor_id == 0 && outputs[1].sensor_id == 1);
}

void test_single_contribution() {
    FusionEngine<> engine(test_config());
    engine.add_member(0);
    std::vector<Posterior> outputs;
    engine.set_sink([&](const Posterior& p) { outputs.push_back(p); });

    // The same version arrives many times through separate batches; exactly
    // one posterior may ever be produced for it.
    for (int replay = 0; replay < 5; ++replay) {
        std::vector<Observation> batch;
        batch.push_back(make_obs(0, 1, 7, 1.7, 0.7, 0.7));
        engine.submit(batch);
    }
    CHECK("once: a single posterior for the version", outputs.size() == 1);
    CHECK("once: global sequence advanced once", engine.global_seq() == 1);
    CHECK("once: posterior carries the version", outputs.front().version == 7);
}

void test_working_set_growth() {
    FusionEngine<> engine(test_config());
    CHECK("working: starts with no members", engine.member_count() == 0);
    for (uint32_t sensor = 0; sensor < 8; ++sensor) {
        engine.add_member(sensor);
    }
    CHECK("working: active members grow with sensor count",
          engine.member_count() == 8);
    engine.remove_member(3);
    CHECK("working: removal shrinks active set", engine.member_count() == 7);
    engine.add_member(3);
    CHECK("working: rejoin restores active set", engine.member_count() == 8);

    // Covariance is N x N; its working set scales with the state dimension.
    constexpr std::size_t entries =
        FusionEngine<>::N * FusionEngine<>::N;
    CHECK("working: covariance working set is N squared", entries == 16);
}

void test_no_state_crosses_breakpoint() {
    FusionEngine<> engine(test_config());
    engine.add_member(0);

    std::vector<Observation> good;
    good.push_back(make_obs(0, 1, 0, 1.0, 1.0, 1.0));
    good.push_back(make_obs(0, 1, 1, 1.1, 1.1, 1.1));
    engine.submit(good);

    const double seq_before = static_cast<double>(engine.global_seq());
    const double state_before[4] = {
        engine.filter().state()[0], engine.filter().state()[1],
        engine.filter().state()[2], engine.filter().state()[3]};
    const double cov00_before = engine.filter().covariance()[0];

    std::vector<Observation> stale;
    stale.push_back(make_obs(0, 1, 2, 1.2, 1.2, 1.2));
    stale.push_back(make_obs(0, 9, 0, 1.2, 9.0, 9.0));
    CommitResult stale_result = engine.submit(stale);
    CHECK("breakpoint: stale-generation batch aborts", !stale_result.committed);

    std::vector<Observation> rollback;
    rollback.push_back(make_obs(0, 1, 3, 0.5, 0.0, 0.0));
    CommitResult rollback_result = engine.submit(rollback);
    CHECK("breakpoint: rollback batch aborts", !rollback_result.committed);

    CHECK("breakpoint: global sequence unchanged",
          engine.global_seq() == static_cast<uint64_t>(seq_before));
    CHECK("breakpoint: state vector unchanged",
          engine.filter().state()[0] == state_before[0] &&
          engine.filter().state()[1] == state_before[1] &&
          engine.filter().state()[2] == state_before[2] &&
          engine.filter().state()[3] == state_before[3]);
    CHECK("breakpoint: covariance unchanged",
          engine.filter().covariance()[0] == cov00_before);
}

}  // namespace

int main() {
    test_basic_outputs();
    test_reorder_and_gap();
    test_duplicates();
    test_clock_rollback();
    test_rejoin_generation();
    test_empty_batch_and_unknown();
    test_non_strict_mode();
    test_multi_sensor_merge();
    test_single_contribution();
    test_working_set_growth();
    test_no_state_crosses_breakpoint();
    return testlib::report();
}
