// High-throughput identity/side reconciliation kernel for paired binary audit.
//
// The ABI accepts canonical long events:
//   identity: UTF-8 stable user identity
//   side:     0 = A/before/first, 1 = B/after/second
//   value:    0 or 1
//
// State is one entry per observed identity.  Side values are stored as a
// two-bit mask so exact duplicate submissions do not create more state,
// while conflicting values are visible as mask == 3.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "pb_core.h"

namespace {

struct SideState {
    uint32_t mask = 0;
    int64_t count = 0;
};

struct IdentityState {
    SideState sides[2];
};

int popcount32(uint32_t value) {
    return __builtin_popcount(static_cast<unsigned>(value));
}

char* duplicate_c_string(const std::string& value) {
    char* result = static_cast<char*>(std::malloc(value.size() + 1));
    if (result == nullptr) return nullptr;
    std::memcpy(result, value.data(), value.size());
    result[value.size()] = '\0';
    return result;
}

}  // namespace

extern "C" {

int pb_tally_records(const PbRecordC* records, size_t count, PbTallyC* out) {
    if (out == nullptr) return 2;
    std::memset(out, 0, sizeof(*out));
    if (records == nullptr && count != 0) return 2;

    std::unordered_map<std::string, IdentityState> states;
    states.reserve(count > 0 ? count / 2 + 1 : 1);

    for (size_t i = 0; i < count; ++i) {
        const PbRecordC& record = records[i];
        if (record.identity == nullptr || record.identity[0] == '\0') return 2;
        if (record.side != 0 && record.side != 1) return 2;
        if (record.value != 0 && record.value != 1) return 2;

        std::string identity(record.identity);
        IdentityState& state = states[identity];
        SideState& side = state.sides[record.side];
        side.mask |= (1u << static_cast<unsigned>(record.value));
        side.count += 1;
        out->input_records += 1;
    }

    std::set<std::string> anomaly_ids;
    std::unordered_map<std::string, std::string> anomaly_reasons;

    for (const auto& entry : states) {
        const std::string& identity = entry.first;
        const IdentityState& state = entry.second;
        const SideState& a = state.sides[0];
        const SideState& b = state.sides[1];

        bool has_a = a.mask != 0;
        bool has_b = b.mask != 0;
        bool unique_a = a.mask == 1 || a.mask == 2;
        bool unique_b = b.mask == 1 || b.mask == 2;
        bool conflict_a = a.mask == 3;
        bool conflict_b = b.mask == 3;

        int64_t redundant_a = has_a ? std::max<int64_t>(0, a.count - popcount32(a.mask)) : 0;
        int64_t redundant_b = has_b ? std::max<int64_t>(0, b.count - popcount32(b.mask)) : 0;
        int64_t redundant = redundant_a + redundant_b;
        out->duplicate_side_records += redundant;
        if (redundant > 0) out->duplicate_identities += 1;

        bool valid = has_a && has_b && unique_a && unique_b;
        if (valid) {
            int a_value = (a.mask == 1) ? 0 : 1;
            int b_value = (b.mask == 1) ? 0 : 1;
            out->valid_pairs += 1;
            if (a_value == b_value) {
                out->concordant_pairs += 1;
                if (a_value == 0) out->both_zero_pairs += 1;
                else out->both_one_pairs += 1;
            } else if (a_value == 0 && b_value == 1) {
                out->a0_b1_increase += 1;
            } else {
                out->a1_b0_decrease += 1;
            }
            continue;
        }

        out->anomalous_identities += 1;
        std::string reasons;
        if (conflict_a) reasons += "conflicting_duplicate_A;";
        if (conflict_b) reasons += "conflicting_duplicate_B;";
        if (conflict_a || conflict_b) out->conflicting_identities += 1;
        if (!has_a) reasons += "missing_side_A;";
        if (!has_b) reasons += "missing_side_B;";
        if (!conflict_a && !conflict_b &&
            ((has_a && !has_b) || (has_b && !has_a))) {
            out->one_sided_missing_identities += 1;
        }
        if (reasons.empty()) reasons = "unusable_pair;";
        anomaly_ids.insert(identity);
        anomaly_reasons.emplace(identity, reasons);
    }

    out->identity_count = static_cast<int64_t>(states.size());

    if (out->valid_pairs == 0) {
        out->direction = 0;
        out->direction_kind = states.empty() ? 0 : 1;
    } else if (out->a0_b1_increase > out->a1_b0_decrease) {
        out->direction = 1;
        out->direction_kind = 3;
    } else if (out->a1_b0_decrease > out->a0_b1_increase) {
        out->direction = -1;
        out->direction_kind = 3;
    } else if (out->a0_b1_increase > 0) {
        out->direction = 0;
        out->direction_kind = 2;
    } else {
        out->direction = 0;
        out->direction_kind = 1;
    }

    if (!anomaly_ids.empty()) {
        const std::string& first = *anomaly_ids.begin();
        out->first_anomaly_identity = duplicate_c_string(first);
        auto reason = anomaly_reasons.find(first);
        if (reason != anomaly_reasons.end()) {
            out->first_anomaly_reason = duplicate_c_string(reason->second);
        }
    }
    return 0;
}

void pb_free_tally(PbTallyC* out) {
    if (out == nullptr) return;
    std::free(const_cast<char*>(out->first_anomaly_identity));
    std::free(const_cast<char*>(out->first_anomaly_reason));
    out->first_anomaly_identity = nullptr;
    out->first_anomaly_reason = nullptr;
}

}  // extern "C"
