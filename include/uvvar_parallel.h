#ifndef UVVAR_PARALLEL_H
#define UVVAR_PARALLEL_H

#include "uvvar.h"

#ifdef __cplusplus
extern "C" {
#endif

#define UVVAR_MT_AUTO 0u
#define UVVAR_MT_MAX_WORKERS 64u

/*
 * Record-aligned parallel batch operations.
 *
 * Encoding partitions the value array by count and first measures each
 * partition's exact canonical length. Decoding partitions the byte stream at
 * terminator boundaries, so no worker receives a half record. Workers write
 * disjoint output ranges. The strict serial API remains the reference for
 * fail-fast report semantics; the parallel decoder merges the earliest global
 * error and returns the same strict prefix count.
 */
uvvar_status_t uvvar_encode_batch_mt(const uint64_t *values,
                                     size_t count,
                                     uint8_t *output,
                                     size_t output_capacity,
                                     size_t *written,
                                     unsigned workers);

uvvar_status_t uvvar_decode_batch_values_mt(const uint8_t *input,
                                             size_t input_length,
                                             uint64_t *values,
                                             size_t value_capacity,
                                             uvvar_batch_report_t *report,
                                             unsigned workers);

/* Conservative bounded stack/worker storage used by the parallel entry points. */
size_t uvvar_mt_scratch_bytes(void);

#ifdef __cplusplus
}
#endif

#endif
