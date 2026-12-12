#include <cstdio>
#include <vector>

#include "fusion/engine.hpp"

using namespace fusion;

namespace {

Observation obs(uint32_t sensor, uint32_t generation, uint64_t version,
                double timestamp, double x, double y) {
    Observation result;
    result.sensor_id = sensor;
    result.generation = generation;
    result.version = version;
    result.timestamp = timestamp;
    result.position[0] = x;
    result.position[1] = y;
    return result;
}

void print(const Posterior& p) {
    std::printf("seq=%-4llu sensor=%u gen=%u ver=%-3llu t=%.2f "
                "pos=(%+.5f,%+.5f) sigma=(%.5f,%.5f) innov=(%+.5f,%+.5f)\n",
                static_cast<unsigned long long>(p.global_seq), p.sensor_id,
                p.generation, static_cast<unsigned long long>(p.version),
                p.timestamp, p.position[0], p.position[1],
                p.position_sigma[0], p.position_sigma[1],
                p.innovation[0], p.innovation[1]);
}

}  // namespace

int main() {
    EngineConfig config;
    config.reorder_window = 8;
    config.process_noise = 0.1;
    config.default_measurement_variance = 0.04;
    FusionEngine<> engine(config);
    engine.add_member(0, 0.04);
    engine.add_member(1, 0.09);
    engine.set_sink(print);

    std::puts("== out-of-order multi-sensor batch ==");
    std::vector<Observation> batch;
    batch.push_back(obs(1, 1, 1, 1.1, 1.05, 0.55));
    batch.push_back(obs(0, 1, 0, 1.0, 0.00, 0.00));
    batch.push_back(obs(0, 1, 1, 1.1, 0.10, 0.05));
    batch.push_back(obs(1, 1, 0, 1.0, 1.00, 0.50));
    engine.submit(batch);

    std::puts("\n== strict batch containing a duplicate and a rollback ==");
    std::vector<Observation> bad;
    bad.push_back(obs(0, 1, 2, 1.2, 0.20, 0.10));
    bad.push_back(obs(0, 1, 2, 1.2, 0.20, 0.10));
    bad.push_back(obs(0, 1, 3, 0.9, 0.30, 0.15));
    CommitResult result = engine.submit(bad);
    std::printf("committed=%d applied=%zu rejected=%zu first_reject=%s\n",
                static_cast<int>(result.committed), result.applied,
                result.rejected, to_string(result.rejects.front().reason));

    std::puts("\n== same records resubmitted cleanly ==");
    std::vector<Observation> clean;
    clean.push_back(obs(0, 1, 2, 1.2, 0.20, 0.10));
    clean.push_back(obs(0, 1, 3, 1.3, 0.30, 0.15));
    engine.submit(clean);

    std::puts("\n== sensor reconnects with a fresh generation ==");
    engine.remove_member(1);
    engine.add_member(1, 0.09);
    std::vector<Observation> reconnected;
    reconnected.push_back(obs(1, 2, 0, 2.0, 1.50, 0.80));
    CommitResult rejoin = engine.submit(reconnected);
    std::printf("reconnected applied=%zu committed=%d\n",
                rejoin.applied, static_cast<int>(rejoin.committed));
    return 0;
}
