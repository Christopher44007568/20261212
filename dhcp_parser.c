#include "dhcp_parser.h"

#include <stdlib.h>
#include <string.h>

static const uint8_t kCookie[DHCP_COOKIE_LEN] = {99, 130, 83, 99};

void dhcp_result_init(dhcp_result_t *r) {
    memset(r, 0, sizeof(*r));
}

void dhcp_result_free(dhcp_result_t *r) {
    free(r->options);
    free(r->errors);
    dhcp_result_init(r);
}

static void push_error(dhcp_result_t *r, dhcp_error_code_t code, uint64_t off) {
    if (r->error_count == r->error_cap) {
        size_t cap = r->error_cap ? r->error_cap * 2 : 4;
        r->errors = realloc(r->errors, cap * sizeof(*r->errors));
        r->error_cap = cap;
    }
    r->errors[r->error_count].code = code;
    r->errors[r->error_count].offset = off;
    r->error_count++;
}

static void push_option(dhcp_parser_t *p) {
    dhcp_result_t *r = &p->result;
    if (r->option_count == r->option_cap) {
        size_t cap = r->option_cap ? r->option_cap * 2 : 8;
        r->options = realloc(r->options, cap * sizeof(*r->options));
        r->option_cap = cap;
    }
    dhcp_option_t *o = &r->options[r->option_count++];
    o->code = p->cur_code;
    o->seq = p->seq++;
    o->start = p->cur_start;
    o->end = p->cur_start + 2 + p->cur_len;
    o->len = p->cur_len;
    if (p->cur_len)
        memcpy(o->value, p->value, p->cur_len);
    /* First occurrence of option 53 wins; later duplicates are kept as
     * options but never overwrite the recorded message type. */
    if (!r->has_msg_type && p->cur_code == DHCP_OPT_MSG_TYPE && p->cur_len >= 1) {
        r->has_msg_type = 1;
        r->msg_type = p->value[0];
    }
}

void dhcp_parser_init(dhcp_parser_t *p) {
    memset(p, 0, sizeof(*p));
    dhcp_result_init(&p->result);
}

size_t dhcp_parser_feed(dhcp_parser_t *p, const uint8_t *data, size_t len) {
    size_t left = len;
    while (left) {
        switch (p->stage) {
        case 0: { /* fixed BOOTP header + magic cookie */
            size_t need = DHCP_FIXED_LEN - p->header_have;
            size_t take = need < left ? need : left;
            memcpy(p->header + p->header_have, data, take);
            p->header_have += (uint16_t)take;
            p->pos += take;
            data += take;
            left -= take;
            if (p->header_have == DHCP_FIXED_LEN) {
                if (memcmp(p->header + DHCP_HEADER_LEN, kCookie, DHCP_COOKIE_LEN) != 0)
                    push_error(&p->result, DHCP_ERR_BAD_COOKIE, DHCP_HEADER_LEN);
                p->stage = 1;
            }
            break;
        }
        case 1: /* option code byte */
            if (*data == DHCP_OPT_PAD) {
                p->pos++;
                data++;
                left--;
                break;
            }
            if (*data == DHCP_OPT_END) {
                p->pos++;
                data++;
                left--;
                p->stage = 4; /* end marker: message boundary reached */
                break;
            }
            p->cur_code = *data;
            p->cur_start = p->pos;
            p->pos++;
            data++;
            left--;
            p->stage = 2;
            break;
        case 2: /* option length byte */
            p->cur_len = *data;
            p->cur_have = 0;
            p->pos++;
            data++;
            left--;
            if (p->cur_len == 0) {
                push_option(p); /* zero-length value is a valid entry */
                p->stage = 1;
            } else {
                p->stage = 3;
            }
            break;
        case 3: { /* option value bytes */
            size_t need = p->cur_len - p->cur_have;
            size_t take = need < left ? need : left;
            memcpy(p->value + p->cur_have, data, take);
            p->cur_have += (uint16_t)take;
            p->pos += take;
            data += take;
            left -= take;
            if (p->cur_have == p->cur_len) {
                push_option(p);
                p->stage = 1;
            }
            break;
        }
        default: /* stage 4: past end marker, leave rest to next message */
            return len - left;
        }
    }
    return len - left;
}

void dhcp_parser_finish(dhcp_parser_t *p) {
    switch (p->stage) {
    case 0:
        /* fixed header itself is incomplete */
        push_error(&p->result, DHCP_ERR_TRUNCATED, 0);
        break;
    case 2:
    case 3:
        /* option header or value cut off: report at the option's offset
         * and stop; nothing crosses into the next message */
        push_error(&p->result, DHCP_ERR_TRUNCATED, p->cur_start);
        break;
    default:
        break;
    }
    p->stage = 4;
}

int dhcp_result_equal(const dhcp_result_t *a, const dhcp_result_t *b) {
    if (a->has_msg_type != b->has_msg_type)
        return 0;
    if (a->has_msg_type && a->msg_type != b->msg_type)
        return 0;
    if (a->option_count != b->option_count || a->error_count != b->error_count)
        return 0;
    for (size_t i = 0; i < a->option_count; i++) {
        const dhcp_option_t *x = &a->options[i];
        const dhcp_option_t *y = &b->options[i];
        if (x->code != y->code || x->seq != y->seq ||
            x->start != y->start || x->end != y->end || x->len != y->len)
            return 0;
        if (x->len && memcmp(x->value, y->value, x->len) != 0)
            return 0;
    }
    for (size_t i = 0; i < a->error_count; i++)
        if (a->errors[i].code != b->errors[i].code ||
            a->errors[i].offset != b->errors[i].offset)
            return 0;
    return 1;
}
