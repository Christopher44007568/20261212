#include "fusion/types.hpp"

namespace fusion {

const char* to_string(RejectReason reason) {
    switch (reason) {
        case RejectReason::Accepted: return "accepted";
        case RejectReason::DuplicateVersion: return "duplicate_version";
        case RejectReason::ClockRollback: return "clock_rollback";
        case RejectReason::StaleGeneration: return "stale_generation";
        case RejectReason::OutOfWindow: return "out_of_window";
        case RejectReason::UnknownSensor: return "unknown_sensor";
    }
    return "unknown";
}

}  // namespace fusion
