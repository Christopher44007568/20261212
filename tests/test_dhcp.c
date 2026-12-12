#include "../dhcp_parser.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
static int checks;

#define CHECK(cond, ...)                          \
    do {                                          \
        checks++;                                 \
        if (!(cond)) {                            \
            failures++;                           \
            printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            printf(__VA_ARGS__);                  \
            printf("\n");                         \
        }                                         \
    } while (0)

_Static_assert(sizeof(dhcp_parser_t) < 64 * 1024,
               "per-message parser state must stay below 64 KB");

/* ---- message builder ---- */

typedef struct {
    uint8_t buf[8192];
    size_t len;
} msg_t;

static void msg_begin(msg_t *m) {
    m->len = 0;
    for (size_t i = 0; i < DHCP_HEADER_LEN; i++)
        m->buf[m->len++] = (uint8_t)(i * 31 + 7); /* deterministic header */
    static const uint8_t cookie[4] = {99, 130, 83, 99};
    memcpy(m->buf + m->len, cookie, 4);
    m->len += 4;
}

static void msg_opt(msg_t *m, uint8_t code, const uint8_t *val, uint8_t len) {
    m->buf[m->len++] = code;
    m->buf[m->len++] = len;
    if (len)
        memcpy(m->buf + m->len, val, len);
    m->len += len;
}

static void msg_end(msg_t *m) { m->buf[m->len++] = DHCP_OPT_END; }

static void msg_pad(msg_t *m, size_t n) {
    for (size_t i = 0; i < n; i++)
        m->buf[m->len++] = DHCP_OPT_PAD;
}

/* ---- parse helpers ---- */

static void parse_whole(const msg_t *m, dhcp_result_t *out) {
    dhcp_parser_t p;
    dhcp_parser_init(&p);
    size_t used = dhcp_parser_feed(&p, m->buf, m->len);
    dhcp_parser_finish(&p);
    (void)used;
    *out = p.result; /* transfer ownership */
}

static void parse_chunked(const msg_t *m, const size_t *cuts, size_t ncuts,
                          dhcp_result_t *out) {
    dhcp_parser_t p;
    dhcp_parser_init(&p);
    size_t off = 0;
    for (size_t i = 0; i < ncuts && off < m->len; i++) {
        size_t n = cuts[i];
        if (n > m->len - off)
            n = m->len - off;
        dhcp_parser_feed(&p, m->buf + off, n);
        off += n;
    }
    if (off < m->len)
        dhcp_parser_feed(&p, m->buf + off, m->len - off);
    dhcp_parser_finish(&p);
    *out = p.result;
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static uint64_t rng_next(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

/* Chunked parse with every chunking must equal whole-buffer parse. */
static void expect_equiv(const char *name, const msg_t *m) {
    dhcp_result_t want;
    parse_whole(m, &want);

    /* every two-way split */
    for (size_t cut = 0; cut <= m->len; cut++) {
        size_t cuts[1] = {cut};
        dhcp_result_t got;
        parse_chunked(m, cuts, 1, &got);
        if (!dhcp_result_equal(&want, &got)) {
            CHECK(0, "%s: mismatch at split %zu", name, cut);
            dhcp_result_free(&got);
            break;
        }
        dhcp_result_free(&got);
        checks++;
    }
    /* fixed small chunk sizes */
    static const size_t sizes[] = {1, 2, 3, 5, 7, 16, 64, 255};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        size_t cuts[512];
        size_t n = 0;
        while (n < 512 && (size_t)n * sizes[s] < m->len) {
            cuts[n] = sizes[s];
            n++;
        }
        dhcp_result_t got;
        parse_chunked(m, cuts, n, &got);
        CHECK(dhcp_result_equal(&want, &got), "%s: mismatch chunk=%zu",
              name, sizes[s]);
        dhcp_result_free(&got);
    }
    /* random chunkings */
    for (int t = 0; t < 200; t++) {
        size_t cuts[512];
        size_t n = 0, off = 0;
        while (off < m->len && n < 512) {
            size_t c = 1 + (size_t)(rng_next() % 37);
            cuts[n++] = c;
            off += c;
        }
        dhcp_result_t got;
        parse_chunked(m, cuts, n, &got);
        CHECK(dhcp_result_equal(&want, &got), "%s: random chunking %d",
              name, t);
        dhcp_result_free(&got);
    }
    dhcp_result_free(&want);
}

/* ---- corpus ---- */

static void build_discover(msg_t *m) {
    msg_begin(m);
    uint8_t one = 1, four = 4;
    uint8_t ip[4] = {192, 168, 0, 1};
    uint8_t plist[6] = {1, 3, 6, 15, 51, 54};
    msg_opt(m, 53, &one, 1);          /* DHCPDISCOVER */
    msg_opt(m, 55, plist, sizeof plist);
    msg_opt(m, 1, ip, 4);
    msg_opt(m, 3, ip, 4);
    msg_opt(m, 51, &four, 1);
    msg_end(m);
}

static void build_zero_len(msg_t *m) {
    msg_begin(m);
    uint8_t one = 3;
    msg_opt(m, 53, &one, 1);
    msg_opt(m, 43, NULL, 0);          /* zero-length vendor block, valid */
    msg_opt(m, 77, NULL, 0);
    msg_opt(m, 12, (const uint8_t *)"host", 4);
    msg_end(m);
}

static void build_dup_vendor_ab(msg_t *m) {
    msg_begin(m);
    uint8_t one = 1;
    uint8_t va[3] = {0xaa, 0xbb, 0xcc};
    uint8_t vb[5] = {1, 2, 3, 4, 5};
    msg_opt(m, 53, &one, 1);
    msg_opt(m, 43, va, sizeof va);    /* vendor block A first */
    msg_opt(m, 43, vb, sizeof vb);    /* vendor block B second */
    msg_end(m);
}

static void build_dup_vendor_ba(msg_t *m) {
    msg_begin(m);
    uint8_t one = 1;
    uint8_t va[3] = {0xaa, 0xbb, 0xcc};
    uint8_t vb[5] = {1, 2, 3, 4, 5};
    msg_opt(m, 53, &one, 1);
    msg_opt(m, 43, vb, sizeof vb);    /* reversed order */
    msg_opt(m, 43, va, sizeof va);
    msg_end(m);
}

static void build_dup_msgtype(msg_t *m) {
    msg_begin(m);
    uint8_t one = 1, three = 3;
    msg_opt(m, 53, &one, 1);          /* first occurrence must win */
    msg_opt(m, 53, &three, 1);        /* duplicate kept, not overwriting */
    msg_end(m);
}

static void build_concat_value(msg_t *m) {
    msg_begin(m);
    uint8_t one = 1;
    uint8_t part1[4] = {'a', 'b', 'c', 'd'};
    uint8_t part2[4] = {'e', 'f', 'g', 'h'};
    msg_opt(m, 53, &one, 1);
    msg_opt(m, 12, part1, 4);         /* value split across two options */
    msg_opt(m, 12, part2, 4);         /* stays two occurrences, unmerged */
    msg_end(m);
}

static void build_padded(msg_t *m) {
    msg_begin(m);
    uint8_t five = 5;
    msg_pad(m, 3);
    msg_opt(m, 53, &five, 1);
    msg_pad(m, 2);
    msg_end(m);
    msg_pad(m, 10);                   /* trailing padding after END */
}

static void build_max_value(msg_t *m) {
    msg_begin(m);
    uint8_t one = 1;
    uint8_t big[255];
    for (int i = 0; i < 255; i++)
        big[i] = (uint8_t)i;
    msg_opt(m, 53, &one, 1);
    msg_opt(m, 43, big, 255);         /* overlong-but-legal 255-byte value */
    msg_end(m);
}

/* ---- semantic tests ---- */

static void test_msg_type(void) {
    msg_t m;
    build_discover(&m);
    dhcp_result_t r;
    parse_whole(&m, &r);
    CHECK(r.has_msg_type && r.msg_type == 1, "msg type = 1 (discover)");
    CHECK(r.error_count == 0, "no errors");
    CHECK(r.option_count == 5, "5 options, got %zu", r.option_count);
    for (size_t i = 0; i < r.option_count; i++) {
        CHECK(r.options[i].seq == i, "seq %zu", i);
        CHECK(r.options[i].end == r.options[i].start + 2 + r.options[i].len,
              "range %zu", i);
    }
    CHECK(r.options[0].start == DHCP_FIXED_LEN, "first option at 240");
    dhcp_result_free(&r);
}

static void test_zero_len_kept(void) {
    msg_t m;
    build_zero_len(&m);
    dhcp_result_t r;
    parse_whole(&m, &r);
    CHECK(r.option_count == 4, "zero-length options kept, got %zu",
          r.option_count);
    CHECK(r.options[1].code == 43 && r.options[1].len == 0, "opt43 len 0");
    CHECK(r.options[1].end == r.options[1].start + 2, "zero-len range");
    CHECK(r.options[2].code == 77 && r.options[2].len == 0, "opt77 len 0");
    dhcp_result_free(&r);
}

static void test_duplicates_ordered(void) {
    msg_t m;
    build_dup_vendor_ab(&m);
    dhcp_result_t r;
    parse_whole(&m, &r);
    CHECK(r.option_count == 3, "dup vendor count");
    CHECK(r.options[1].code == 43 && r.options[1].len == 3 &&
              r.options[1].value[0] == 0xaa,
          "first vendor block kept first");
    CHECK(r.options[2].code == 43 && r.options[2].len == 5 &&
              r.options[2].value[0] == 1,
          "second vendor block kept second, not overwritten");
    dhcp_result_free(&r);

    build_dup_vendor_ba(&m);
    parse_whole(&m, &r);
    CHECK(r.options[1].len == 5 && r.options[2].len == 3,
          "reversed order preserved");
    dhcp_result_free(&r);
}

static void test_first_msgtype_wins(void) {
    msg_t m;
    build_dup_msgtype(&m);
    dhcp_result_t r;
    parse_whole(&m, &r);
    CHECK(r.option_count == 2, "both option 53 kept");
    CHECK(r.has_msg_type && r.msg_type == 1,
          "first msg type wins, got %u", r.msg_type);
    dhcp_result_free(&r);
}

static void test_concat_not_merged(void) {
    msg_t m;
    build_concat_value(&m);
    dhcp_result_t r;
    parse_whole(&m, &r);
    CHECK(r.option_count == 3, "split value stays two options");
    CHECK(r.options[1].len == 4 && r.options[1].value[0] == 'a',
          "first fragment intact");
    CHECK(r.options[2].len == 4 && r.options[2].value[0] == 'e',
          "second fragment intact");
    dhcp_result_free(&r);
}

static void test_truncation_offsets(void) {
    msg_t m;
    build_discover(&m);
    /* cut inside every option value / header: error offset must be the
     * incomplete option's code offset, and no byte crosses the boundary */
    for (size_t cut = DHCP_FIXED_LEN + 1; cut < m.len - 1; cut++) {
        msg_t t = m;
        t.len = cut;
        dhcp_result_t r;
        parse_whole(&t, &r);
        if (r.error_count == 0) {
            /* cut landed exactly on an option boundary: legal */
            dhcp_result_free(&r);
            continue;
        }
        CHECK(r.errors[r.error_count - 1].code == DHCP_ERR_TRUNCATED,
              "cut %zu: truncated code", cut);
        uint64_t off = r.errors[r.error_count - 1].offset;
        CHECK(off >= DHCP_FIXED_LEN && off < cut,
              "cut %zu: error offset %llu inside message", cut,
              (unsigned long long)off);
        CHECK(m.buf[off] != DHCP_OPT_PAD && m.buf[off] != DHCP_OPT_END,
              "cut %zu: offset points at an option code", cut);
        dhcp_result_free(&r);
    }
    /* truncated fixed header */
    msg_t t;
    msg_begin(&t);
    t.len = 100;
    dhcp_result_t r;
    parse_whole(&t, &r);
    CHECK(r.error_count == 1 && r.errors[0].code == DHCP_ERR_TRUNCATED &&
              r.errors[0].offset == 0,
          "short header error at 0");
    dhcp_result_free(&r);
}

static void test_no_cross_boundary(void) {
    /* truncated msg1 followed by msg2 in one stream: msg1 reports
     * truncation, msg2 parses cleanly from its own boundary */
    msg_t m1, m2;
    build_discover(&m1);
    build_zero_len(&m2);
    m1.len -= 3; /* cut mid-option */

    dhcp_parser_t p;
    dhcp_parser_init(&p);
    dhcp_parser_feed(&p, m1.buf, m1.len);
    dhcp_parser_finish(&p);
    CHECK(p.result.error_count == 1 &&
              p.result.errors[0].code == DHCP_ERR_TRUNCATED,
          "truncated msg1 flagged");
    dhcp_result_free(&p.result);

    dhcp_result_t r2;
    parse_whole(&m2, &r2);
    CHECK(r2.error_count == 0 && r2.option_count == 4,
          "msg2 unaffected by truncated msg1");
    dhcp_result_free(&r2);
}

static void test_end_stops_consumption(void) {
    /* bytes after END belong to the next message, never glued on */
    msg_t m1, m2, cat;
    build_discover(&m1);
    build_zero_len(&m2);
    memcpy(cat.buf, m1.buf, m1.len);
    memcpy(cat.buf + m1.len, m2.buf, m2.len);
    cat.len = m1.len + m2.len;

    dhcp_parser_t p;
    dhcp_parser_init(&p);
    size_t used = dhcp_parser_feed(&p, cat.buf, cat.len);
    dhcp_parser_finish(&p);
    CHECK(used == m1.len, "consumed exactly msg1 (%zu of %zu)", used, cat.len);
    CHECK(p.result.option_count == 5, "msg1 options only");
    dhcp_result_free(&p.result);

    dhcp_parser_init(&p);
    used = dhcp_parser_feed(&p, cat.buf + m1.len, cat.len - m1.len);
    dhcp_parser_finish(&p);
    CHECK(used == m2.len && p.result.option_count == 4,
          "msg2 parsed from boundary");
    CHECK(p.result.has_msg_type && p.result.msg_type == 3, "msg2 type");
    dhcp_result_free(&p.result);
}

static void test_bad_cookie(void) {
    msg_t m;
    build_discover(&m);
    m.buf[DHCP_HEADER_LEN] = 1; /* corrupt cookie */
    dhcp_result_t r;
    parse_whole(&m, &r);
    CHECK(r.error_count >= 1 && r.errors[0].code == DHCP_ERR_BAD_COOKIE &&
              r.errors[0].offset == DHCP_HEADER_LEN,
          "bad cookie error at 236");
    dhcp_result_free(&r);
}

static void test_comparator_semantics(void) {
    /* same value set, different order or ranges must NOT compare equal */
    msg_t ab, ba;
    build_dup_vendor_ab(&ab);
    build_dup_vendor_ba(&ba);
    dhcp_result_t ra, rb;
    parse_whole(&ab, &ra);
    parse_whole(&ba, &rb);
    CHECK(!dhcp_result_equal(&ra, &rb), "order change detected");
    dhcp_result_free(&rb);

    msg_t shifted;
    build_dup_vendor_ab(&shifted);
    memmove(shifted.buf + DHCP_FIXED_LEN + 1,
            shifted.buf + DHCP_FIXED_LEN,
            shifted.len - DHCP_FIXED_LEN);
    shifted.buf[DHCP_FIXED_LEN] = DHCP_OPT_PAD; /* shift ranges by one pad */
    shifted.len++;
    parse_whole(&shifted, &rb);
    CHECK(!dhcp_result_equal(&ra, &rb), "range shift detected");
    CHECK(dhcp_result_equal(&ra, &ra), "reflexive equality");
    dhcp_result_free(&ra);
    dhcp_result_free(&rb);
}

static void test_equivalence(void) {
    msg_t m;
    build_discover(&m);
    expect_equiv("discover", &m);
    build_zero_len(&m);
    expect_equiv("zero_len", &m);
    build_dup_vendor_ab(&m);
    expect_equiv("dup_vendor_ab", &m);
    build_dup_vendor_ba(&m);
    expect_equiv("dup_vendor_ba", &m);
    build_dup_msgtype(&m);
    expect_equiv("dup_msgtype", &m);
    build_concat_value(&m);
    expect_equiv("concat_value", &m);
    build_padded(&m);
    expect_equiv("padded", &m);
    build_max_value(&m);
    expect_equiv("max_value", &m);
    /* truncated variants must also be chunk-invariant */
    build_discover(&m);
    for (size_t cut = DHCP_FIXED_LEN; cut < m.len; cut += 17) {
        msg_t t = m;
        t.len = cut;
        expect_equiv("truncated", &t);
    }
}

int main(void) {
    test_msg_type();
    test_zero_len_kept();
    test_duplicates_ordered();
    test_first_msgtype_wins();
    test_concat_not_merged();
    test_truncation_offsets();
    test_no_cross_boundary();
    test_end_stops_consumption();
    test_bad_cookie();
    test_comparator_semantics();
    test_equivalence();
    printf("%d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
