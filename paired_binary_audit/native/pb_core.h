#ifndef PAIRED_BINARY_AUDIT_PB_CORE_H
#define PAIRED_BINARY_AUDIT_PB_CORE_H

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PbRecordC {
    const char* identity;
    int32_t side;   /* 0 = A/before/first, 1 = B/after/second */
    int32_t value;  /* 0 or 1 */
} PbRecordC;

typedef struct PbTallyC {
    int64_t input_records;
    int64_t identity_count;
    int64_t valid_pairs;
    int64_t concordant_pairs;
    int64_t both_zero_pairs;
    int64_t both_one_pairs;
    int64_t a0_b1_increase;
    int64_t a1_b0_decrease;
    int64_t one_sided_missing_identities;
    int64_t conflicting_identities;
    int64_t anomalous_identities;
    int64_t duplicate_side_records;
    int64_t duplicate_identities;
    int direction;         /* -1 negative, 0 balanced/stable/empty, 1 positive */
    int direction_kind;    /* 0 empty, 1 stable, 2 balanced, 3 signed */
    const char* first_anomaly_identity;
    const char* first_anomaly_reason;
} PbTallyC;

int pb_tally_records(const PbRecordC* records, size_t count, PbTallyC* out);
void pb_free_tally(PbTallyC* out);

#ifdef __cplusplus
}
#endif

#endif
