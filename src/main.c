#include "icoreader.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static const char *image_type_name(int t) {
    switch (t) {
    case ICO_IMG_PNG: return "png";
    case ICO_IMG_BMP: return "bmp";
    case ICO_IMG_UNKNOWN: return "unknown";
    default: return "none";
    }
}

static void print_errors(const IcoError *errs, int n) {
    putchar('[');
    for (int i = 0; i < n; i++) {
        if (i) {
            putchar(',');
        }
        printf("{\"code\":\"%s\",\"position\":%" PRIu64
               ",\"message\":\"%s\"}",
               errs[i].code, errs[i].position, errs[i].message);
    }
    putchar(']');
}

static void print_header(const IcoHeader *h) {
    const char *ft = h->type_raw == 1 ? "ico" : h->type_raw == 2 ? "cur"
                                                                  : "unknown";
    printf("{\"kind\":\"header\",\"file_size\":%" PRIu64
           ",\"file_type\":\"%s\",\"entry_count\":%u,\"errors\":",
           h->file_size, ft, (unsigned)h->count);
    print_errors(h->errors, h->n_errors);
    printf("}\n");
}

static void print_entry(const IcoHeader *h, const IcoEntry *e) {
    unsigned w = e->width_raw == 0 ? 256 : e->width_raw;
    unsigned ht = e->height_raw == 0 ? 256 : e->height_raw;
    printf("{\"kind\":\"entry\",\"index\":%" PRIu32
           ",\"width\":%u,\"height\":%u,\"color_count\":%u",
           e->index, w, ht, (unsigned)e->color_count);
    printf(",\"image_type\":\"%s\"", image_type_name(e->image_type));
    if (e->has_bit_depth) {
        printf(",\"bit_depth\":%" PRIu32, e->bit_depth);
    } else {
        printf(",\"bit_depth\":null");
    }
    if (e->has_image_dims) {
        printf(",\"image_width\":%" PRIu32 ",\"image_height\":%" PRIu32,
               e->image_width, e->image_height);
    } else {
        printf(",\"image_width\":null,\"image_height\":null");
    }
    printf(",\"data\":{\"offset\":%" PRIu32 ",\"size\":%" PRIu32
           ",\"end\":%" PRIu64 "}",
           e->offset, e->size, (uint64_t)e->offset + e->size);
    if (h->type_raw == 2) {
        printf(",\"hotspot\":{\"x\":%u,\"y\":%u}",
               (unsigned)e->planes_or_hotspot_x,
               (unsigned)e->bitcount_or_hotspot_y);
    } else {
        printf(",\"planes\":%u,\"dir_bit_count\":%u",
               (unsigned)e->planes_or_hotspot_x,
               (unsigned)e->bitcount_or_hotspot_y);
    }
    printf(",\"errors\":");
    print_errors(e->errors, e->n_errors);
    printf("}\n");
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--state-size") == 0) {
        printf("%zu\n", sizeof(IcoReader));
        return 0;
    }
    if (argc != 2) {
        fprintf(stderr, "usage: icodump <file.ico|file.cur>\n");
        return 2;
    }
    IcoReader r;
    if (ico_open(&r, argv[1]) != 0) {
        fprintf(stderr, "icodump: cannot open %s\n", argv[1]);
        return 2;
    }
    IcoHeader h;
    ico_read_header(&r, &h);
    print_header(&h);
    uint64_t total_errors = h.n_errors;
    uint32_t entries_with_errors = 0;
    for (uint32_t i = 0; i < h.count; i++) {
        IcoEntry e;
        ico_read_entry(&r, i, &e);
        print_entry(&h, &e);
        total_errors += e.n_errors;
        if (e.n_errors > 0) {
            entries_with_errors++;
        }
    }
    printf("{\"kind\":\"summary\",\"entries_reported\":%u"
           ",\"entries_with_errors\":%" PRIu32
           ",\"total_errors\":%" PRIu64 "}\n",
           (unsigned)h.count, entries_with_errors, total_errors);
    ico_close(&r);
    return 0;
}
