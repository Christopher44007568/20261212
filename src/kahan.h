#ifndef KAHAN_H
#define KAHAN_H

/*
 * Compensated (Kahan) summation. The batch path and the naive per-segment
 * path use the identical accumulator so their totals agree exactly; the
 * Python Decimal reference is the high-precision oracle checked in tests.
 */
typedef struct {
    double sum;
    double correction;
} Kahan;

static inline void kahan_init(Kahan *k)
{
    k->sum = 0.0;
    k->correction = 0.0;
}

static inline void kahan_add(Kahan *k, double value)
{
    double adjusted = value - k->correction;
    double next = k->sum + adjusted;
    k->correction = (next - k->sum) - adjusted;
    k->sum = next;
}

#endif
