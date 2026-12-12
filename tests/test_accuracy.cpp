#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "fusion/engine.hpp"
#include "test_harness.hpp"

using namespace fusion;

namespace {

struct Event {
    uint32_t sensor;
    uint32_t generation;
    uint64_t version;
    double timestamp;
    double position[2];
    bool lifecycle = false;  // true = reconnect marker, not an observation
};

EngineConfig accuracy_config() {
    EngineConfig config;
    config.reorder_window = 16;
    config.process_noise = 0.05;
    config.initial_variance = 1.0e5;
    config.default_measurement_variance = 0.09;
    config.strict_batch = false;
    return config;
}

// Builds a realistic, deliberately messy stream: shuffled within a window,
// duplicated records, missing versions, sensor removal and reconnection.
std::vector<Event> build_stream(std::mt19937_64& rng) {
    std::vector<Event> events;
    const uint32_t sensors = 3;
    std::vector<uint64_t> next_version(sensors, 0);
    std::vector<uint32_t> generation(sensors, 1);
    double clock = 0.0;

    for (uint64_t step = 0; step < 1200; ++step) {
        const uint32_t sensor = static_cast<uint32_t>(step % sensors);
        clock += 0.05;
        const double truth_x = 3.0 * std::sin(0.01 * step);
        const double truth_y = 2.0 * std::cos(0.013 * step);
        Event event;
        event.sensor = sensor;
        event.generation = generation[sensor];
        event.version = next_version[sensor]++;
        event.timestamp = clock;
        event.position[0] = truth_x;
        event.position[1] = truth_y;
        events.push_back(event);

        // Reconnect one sensor at a deterministic step; its local versions
        // restart while the generation changes.
        if (step == 400) {
            Event reconnect;
            reconnect.sensor = 1;
            reconnect.generation = generation[1] + 1;
            reconnect.version = 0;
            reconnect.timestamp = clock;
            reconnect.lifecycle = true;
            events.push_back(reconnect);
            generation[1] += 1;
            next_version[1] = 0;
        }

        // Deterministic duplicates and missing versions.
        if (step % 97 == 10) events.push_back(event);
        if (step % 53 == 25) next_version[sensor] += 1;
    }

    // Keep lifecycle markers anchored while shuffling observations in windows.
    std::vector<Event> shuffled;
    shuffled.reserve(events.size());
    for (std::size_t begin = 0; begin < events.size();) {
        if (events[begin].lifecycle) {
            shuffled.push_back(events[begin]);
            ++begin;
            continue;
        }
        std::size_t end = begin;
        std::vector<Event> window;
        while (end < events.size() && !events[end].lifecycle &&
               window.size() < 24) {
            window.push_back(events[end]);
            ++end;
        }
        std::shuffle(window.begin(), window.end(), rng);
        for (Event& event : window) shuffled.push_back(event);
        begin = end;
    }
    events.swap(shuffled);
    return events;
}

void to_batch(const std::vector<Event>& events, std::vector<Observation>& batch) {
    batch.clear();
    batch.reserve(events.size());
    for (const Event& event : events) {
        if (event.lifecycle) continue;
        Observation obs;
        obs.sensor_id = event.sensor;
        obs.generation = event.generation;
        obs.version = event.version;
        obs.timestamp = event.timestamp;
        obs.position[0] = event.position[0];
        obs.position[1] = event.position[1];
        batch.push_back(obs);
    }
}

void test_matches_high_precision() {
    std::mt19937_64 rng(0x5eed1234ULL);
    std::vector<Event> events = build_stream(rng);

    FusionEngine<double> online(accuracy_config());
    FusionEngine<long double> reference(accuracy_config());
    for (uint32_t sensor = 0; sensor < 3; ++sensor) {
        online.add_member(sensor);
        reference.add_member(sensor);
    }
    std::vector<Posterior> online_out;
    std::vector<Posterior> reference_out;
    online.set_sink([&](const Posterior& p) { online_out.push_back(p); });
    reference.set_sink([&](const Posterior& p) { reference_out.push_back(p); });

    const std::size_t batch_size = 37;
    std::vector<Observation> batch;
    for (std::size_t begin = 0; begin < events.size(); begin += batch_size) {
        std::size_t end = std::min(begin + batch_size, events.size());
        for (std::size_t i = begin; i < end; ++i) {
            if (!events[i].lifecycle) continue;
            online.remove_member(events[i].sensor);
            online.add_member(events[i].sensor);
            reference.remove_member(events[i].sensor);
            reference.add_member(events[i].sensor);
        }
        to_batch({events.begin() + begin, events.begin() + end}, batch);
        online.submit(batch);
        reference.submit(batch);
    }

    CHECK("accuracy: same posterior count",
          online_out.size() == reference_out.size());
    CHECK("accuracy: produced substantial output", online_out.size() > 500);

    double max_position_error = 0.0;
    double max_sigma_error = 0.0;
    std::size_t mismatched_versions = 0;
    for (std::size_t i = 0;
         i < std::min(online_out.size(), reference_out.size()); ++i) {
        const Posterior& a = online_out[i];
        const Posterior& b = reference_out[i];
        if (a.sensor_id != b.sensor_id || a.version != b.version ||
            a.generation != b.generation) {
            ++mismatched_versions;
        }
        max_position_error = std::max(
            max_position_error,
            std::max(std::fabs(a.position[0] - b.position[0]),
                     std::fabs(a.position[1] - b.position[1])));
        max_sigma_error = std::max(
            max_sigma_error,
            std::max(std::fabs(a.position_sigma[0] - b.position_sigma[0]),
                     std::fabs(a.position_sigma[1] - b.position_sigma[1])));
    }

    CHECK("accuracy: version order identical", mismatched_versions == 0);
    CHECK("accuracy: position within 1e-7 of high precision",
          max_position_error < 1e-7);
    CHECK("accuracy: uncertainty tracks high precision", max_sigma_error < 1e-6);
    std::printf("    max position delta = %.3e, max sigma delta = %.3e over %zu\n",
                max_position_error, max_sigma_error, online_out.size());
}

}  // namespace

int main() {
    test_matches_high_precision();
    return testlib::report();
}
