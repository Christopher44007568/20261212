#ifndef DHCP_PARSER_H
#define DHCP_PARSER_H

#include <stddef.h>
#include <stdint.h>

#define DHCP_HEADER_LEN 236u
#define DHCP_COOKIE_LEN 4u
#define DHCP_FIXED_LEN (DHCP_HEADER_LEN + DHCP_COOKIE_LEN)
#define DHCP_OPT_PAD 0u
#define DHCP_OPT_END 255u
#define DHCP_OPT_MSG_TYPE 53u
#define DHCP_OPT_MAX_VALUE 255u

typedef enum {
    DHCP_OK = 0,
    DHCP_ERR_BAD_COOKIE,    /* magic cookie mismatch; offset = cookie start */
    DHCP_ERR_TRUNCATED      /* option header/value cut off by message end;
                               offset = offset of the incomplete option code */
} dhcp_error_code_t;

typedef struct {
    dhcp_error_code_t code;
    uint64_t offset;        /* absolute offset within the message */
} dhcp_error_t;

typedef struct {
    uint8_t code;           /* option code (pad/end never reported) */
    uint32_t seq;           /* occurrence order, 0-based, parse order */
    uint64_t start;         /* offset of the code byte */
    uint64_t end;           /* offset one past the last value byte */
    uint16_t len;           /* value length, 0 is valid and kept */
    uint8_t value[DHCP_OPT_MAX_VALUE];
} dhcp_option_t;

typedef struct {
    dhcp_option_t *options; /* caller-owned growable array */
    size_t option_count;
    size_t option_cap;
    dhcp_error_t *errors;
    size_t error_count;
    size_t error_cap;
    int has_msg_type;       /* first occurrence of option 53 seen */
    uint8_t msg_type;       /* value[0] of first option 53 */
} dhcp_result_t;

/* Per-message streaming parser state. Kept well under 64 KB:
 * fixed header stash + one in-flight option value. */
typedef struct {
    uint8_t header[DHCP_FIXED_LEN];
    uint16_t header_have;
    uint8_t stage;          /* 0=header 1=code 2=len 3=value 4=done */
    uint8_t cur_code;
    uint16_t cur_len;
    uint16_t cur_have;
    uint64_t cur_start;     /* offset of current option code byte */
    uint64_t pos;           /* absolute offset of next byte to consume */
    uint32_t seq;           /* next occurrence index */
    uint8_t value[DHCP_OPT_MAX_VALUE];
    dhcp_result_t result;
} dhcp_parser_t;

void dhcp_result_init(dhcp_result_t *r);
void dhcp_result_free(dhcp_result_t *r);

void dhcp_parser_init(dhcp_parser_t *p);

/* Feed the next fragment of one message. Fragments may be split at any
 * byte boundary. Returns the number of bytes consumed. Once the END
 * option is seen the parser stops consuming, so bytes past the message
 * boundary are left for the next message and never glued onto this one. */
size_t dhcp_parser_feed(dhcp_parser_t *p, const uint8_t *data, size_t len);

/* Signal end of this message. Reports DHCP_ERR_TRUNCATED if an option
 * (or the fixed header) is incomplete, so a truncated message never
 * bleeds into the next message's bytes. */
void dhcp_parser_finish(dhcp_parser_t *p);

/* Deep compare: equal only when msg type, option sequence (code, seq,
 * range, value bytes) and error list all match. Same value set with
 * different ranges or order is NOT equal. */
int dhcp_result_equal(const dhcp_result_t *a, const dhcp_result_t *b);

#endif
