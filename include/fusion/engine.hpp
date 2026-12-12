#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "fusion/dynamics.hpp"
#include "fusion/kalman.hpp"
#include "fusion/reorder_buffer.hpp"
#include "fusion/types.hpp"

namespace fusion {

template <typename Real = double, typename Model = ConstantVelocity2D<Real>>
class FusionEngine {
public:
    static constexpr std::size_t N = Model::StateDim;
    static constexpr std::size_t M = Model::MeasureDim;

    using Sink = std::function<void(const Posterior&)>;

    explicit FusionEngine(EngineConfig config = {}) : config_(config) {}

    void set_sink(Sink sink) { sink_ = std::move(sink); }

    void add_member(uint32_t sensor_id, double measurement_variance = -1.0) {
        if (sensor_id >= members_.size()) {
            const std::size_t old_size = members_.size();
            members_.resize(static_cast<std::size_t>(sensor_id) + 1);
            for (std::size_t i = old_size; i < members_.size(); ++i) {
                members_[i].buffer.configure(config_.reorder_window);
            }
        }
        Member& member = members_[sensor_id];
        member.active = true;
        member.generation += 1;
        member.buffer.reset();
        member.committed_version = 0;
        member.has_committed_version = false;
        member.last_committed_timestamp = 0.0;
        member.has_timestamp = false;
        member.measurement_variance =
            measurement_variance >= 0.0 ? measurement_variance
                                        : config_.default_measurement_variance;
    }

    void remove_member(uint32_t sensor_id) {
        if (sensor_id >= members_.size()) return;
        Member& member = members_[sensor_id];
        member.active = false;
        member.buffer.reset();
        member.has_timestamp = false;
        member.has_committed_version = false;
    }

    std::size_t member_count() const {
        std::size_t count = 0;
        for (const Member& member : members_) {
            if (member.active) ++count;
        }
        return count;
    }

    CommitResult submit(const std::vector<Observation>& batch) {
        CommitResult result;
        result.committed = true;
        if (batch.empty()) {
            return result;
        }

        std::vector<Snapshot> snapshots;
        snapshots.reserve(batch.size());

        const auto snapshot_index = [&](uint32_t sensor_id) -> long {
            for (std::size_t i = 0; i < snapshots.size(); ++i) {
                if (snapshots[i].sensor_id == sensor_id) {
                    return static_cast<long>(i);
                }
            }
            return -1;
        };

        for (const Observation& obs : batch) {
            if (obs.sensor_id >= members_.size() || !members_[obs.sensor_id].active) {
                reject(result, obs, RejectReason::UnknownSensor);
                if (config_.strict_batch) return abort_batch(result, snapshots);
                continue;
            }
            Member& member = members_[obs.sensor_id];
            if (obs.generation != member.generation) {
                reject(result, obs, RejectReason::StaleGeneration);
                if (config_.strict_batch) return abort_batch(result, snapshots);
                continue;
            }
            if (member.has_timestamp && obs.timestamp < member.last_committed_timestamp) {
                reject(result, obs, RejectReason::ClockRollback);
                if (config_.strict_batch) return abort_batch(result, snapshots);
                continue;
            }
            if (member.has_committed_version && obs.version <= member.committed_version) {
                reject(result, obs, RejectReason::DuplicateVersion);
                if (config_.strict_batch) return abort_batch(result, snapshots);
                continue;
            }

            long pre_index = snapshot_index(obs.sensor_id);
            if (pre_index < 0) {
                snapshots.push_back(capture_snapshot(member, obs.sensor_id));
            }

            RejectReason insert_reason = member.buffer.insert(obs);
            while (insert_reason == RejectReason::OutOfWindow) {
                Observation aged;
                bool gap = false;
                if (!member.buffer.force_pop_head(aged, gap)) break;
                if (!gap) {
                    apply_observation(member, obs.sensor_id, aged);
                    member.committed_version = aged.version;
                    member.has_committed_version = true;
                    result.applied += 1;
                }
                insert_reason = member.buffer.insert(obs);
            }
            if (insert_reason != RejectReason::Accepted) {
                reject(result, obs, insert_reason);
                if (config_.strict_batch) return abort_batch(result, snapshots);
                continue;
            }
        }

        release_all(result);
        return result;
    }

    const KalmanCore<N, M, Real>& filter() const { return kf_; }
    uint64_t global_seq() const { return global_seq_; }
    double global_timestamp() const { return global_timestamp_; }

private:
    struct Member {
        ReorderBuffer buffer;
        uint32_t generation = 0;
        uint64_t committed_version = 0;
        bool has_committed_version = false;
        double last_committed_timestamp = 0.0;
        double measurement_variance = 1.0;
        bool has_timestamp = false;
        bool active = false;
    };

    struct Snapshot {
        uint32_t sensor_id;
        uint32_t generation;
        uint64_t committed_version;
        bool has_committed_version;
        double last_committed_timestamp;
        bool has_timestamp;
        typename ReorderBuffer::BufferState buffer;
    };

    EngineConfig config_;
    std::vector<Member> members_;
    KalmanCore<N, M, Real> kf_;
    Sink sink_;
    double global_timestamp_ = 0.0;
    bool has_global_timestamp_ = false;
    uint64_t global_seq_ = 0;

    void release_all(CommitResult& result) {
        while (true) {
            int chosen = -1;
            for (std::size_t i = 0; i < members_.size(); ++i) {
                Member& member = members_[i];
                if (!member.active || member.buffer.empty()) continue;
                if (chosen < 0 || member.buffer.head() < members_[chosen].buffer.head()) {
                    chosen = static_cast<int>(i);
                }
            }
            if (chosen < 0) return;
            drain_head(members_[static_cast<std::size_t>(chosen)],
                       static_cast<uint32_t>(chosen), result);
        }
    }

    void drain_head(Member& member, uint32_t sensor_id, CommitResult& result) {
        Observation obs;
        bool gap = false;
        if (!member.buffer.pop(obs, gap)) return;
        if (gap) return;
        apply_observation(member, sensor_id, obs);
        member.committed_version = obs.version;
        member.has_committed_version = true;
        result.applied += 1;
    }

    void apply_observation(Member& member, uint32_t sensor_id, const Observation& obs) {
        std::array<Real, N * N> F{};
        std::array<Real, N * N> Q{};
        std::array<Real, M * N> H{};
        Model::measurement(H.data());

        std::array<Real, M * M> R{};
        const Real r = static_cast<Real>(member.measurement_variance);
        R[0] = r;
        R[M * M - 1] = r;

        std::array<Real, M> z{};
        z[0] = static_cast<Real>(obs.position[0]);
        z[1] = static_cast<Real>(obs.position[1]);

        if (!kf_.initialized()) {
            std::array<Real, N> initial_state{};
            std::array<Real, N * N> initial_covariance{};
            initial_state[0] = z[0];
            initial_state[2] = z[1];
            initial_covariance[0] = r;
            initial_covariance[5] = static_cast<Real>(config_.initial_variance);
            initial_covariance[10] = r;
            initial_covariance[15] = static_cast<Real>(config_.initial_variance);
            kf_.initialize(initial_state.data(), initial_covariance.data());
        }

        if (kf_.initialized() && has_global_timestamp_) {
            Real dt = static_cast<Real>(obs.timestamp - global_timestamp_);
            Model::clamp_dt(dt);
            Model::transition(dt, F.data());
            Model::process_noise(dt, static_cast<Real>(config_.process_noise), Q.data());
            kf_.predict(F.data(), Q.data());
        }

        std::array<Real, M> innovation{};
        const bool ok = kf_.update(H.data(), R.data(), z.data(), innovation.data());
        if (!ok) {
            // Singular measurement covariance is a configuration failure; never
            // advance bookkeeping so the same observation can be retried.
            return;
        }

        member.last_committed_timestamp = obs.timestamp;
        member.has_timestamp = true;
        member.committed_version = obs.version;
        member.has_committed_version = true;
        global_timestamp_ = obs.timestamp;
        has_global_timestamp_ = true;
        global_seq_ += 1;

        if (sink_) {
            const Real* state = kf_.state();
            const Real* covariance = kf_.covariance();
            Posterior posterior;
            posterior.sensor_id = sensor_id;
            posterior.generation = obs.generation;
            posterior.version = obs.version;
            posterior.global_seq = global_seq_;
            posterior.timestamp = obs.timestamp;
            posterior.position[0] = static_cast<double>(state[0]);
            posterior.position[1] = static_cast<double>(state[2]);
            posterior.position_sigma[0] =
                static_cast<double>(std::sqrt(std::max(covariance[0], Real(0))));
            posterior.position_sigma[1] =
                static_cast<double>(std::sqrt(std::max(covariance[10], Real(0))));
            posterior.innovation[0] = static_cast<double>(innovation[0]);
            posterior.innovation[1] = static_cast<double>(innovation[1]);
            sink_(posterior);
        }
    }

    Snapshot capture_snapshot(const Member& member, uint32_t sensor_id) {
        Snapshot snapshot;
        snapshot.sensor_id = sensor_id;
        snapshot.generation = member.generation;
        snapshot.committed_version = member.committed_version;
        snapshot.has_committed_version = member.has_committed_version;
        snapshot.last_committed_timestamp = member.last_committed_timestamp;
        snapshot.has_timestamp = member.has_timestamp;
        snapshot.buffer = member.buffer.capture();
        return snapshot;
    }

    static void reject(CommitResult& result, const Observation& obs, RejectReason reason) {
        result.committed = false;
        result.rejected += 1;
        result.rejects.push_back({obs.sensor_id, obs.generation, obs.version, reason});
    }

    CommitResult abort_batch(CommitResult& result,
                             const std::vector<Snapshot>& snapshots) {
        for (const Snapshot& snapshot : snapshots) {
            Member& member = members_[snapshot.sensor_id];
            member.generation = snapshot.generation;
            member.committed_version = snapshot.committed_version;
            member.has_committed_version = snapshot.has_committed_version;
            member.last_committed_timestamp = snapshot.last_committed_timestamp;
            member.has_timestamp = snapshot.has_timestamp;
            member.buffer.restore(snapshot.buffer);
        }
        result.applied = 0;
        return result;
    }
};

}  // namespace fusion
