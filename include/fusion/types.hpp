#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fusion {

enum class RejectReason : uint8_t {
    Accepted = 0,
    DuplicateVersion,
    ClockRollback,
    StaleGeneration,
    OutOfWindow,
    UnknownSensor,
};

struct Observation {
    uint32_t sensor_id = 0;
    uint32_t generation = 0;
    uint64_t version = 0;
    double   timestamp = 0.0;
    double   position[2] = {0.0, 0.0};
};

struct Posterior {
    uint32_t sensor_id = 0;
    uint32_t generation = 0;
    uint64_t version = 0;
    uint64_t global_seq = 0;
    double   timestamp = 0.0;
    double   position[2] = {0.0, 0.0};
    double   position_sigma[2] = {0.0, 0.0};
    double   innovation[2] = {0.0, 0.0};
};

struct RejectedRecord {
    uint32_t sensor_id = 0;
    uint32_t generation = 0;
    uint64_t version = 0;
    RejectReason reason = RejectReason::Accepted;
};

struct CommitResult {
    bool committed = false;
    std::size_t applied = 0;
    std::size_t rejected = 0;
    std::vector<RejectedRecord> rejects;
};

struct EngineConfig {
    std::size_t reorder_window = 64;
    double process_noise = 1.0;
    double initial_variance = 1.0e6;
    double default_measurement_variance = 1.0;
    bool strict_batch = true;
};

const char* to_string(RejectReason reason);

}  // namespace fusion
