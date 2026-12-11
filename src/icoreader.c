#define _POSIX_C_SOURCE 200809L

#include "icoreader.h"

#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void add_error(IcoError *errs, int *n, uint64_t pos,
                      const char *code, const char *msg) {
    if (*n >= ICO_MAX_ERRORS) {
        return;
    }
    IcoError *e = &errs[*n];
    e->position = pos;
    snprintf(e->code, ICO_CODE_LEN, "%s", code);
    snprintf(e->message, ICO_MSG_LEN, "%s", msg);
    (*n)++;
}

static uint16_t le16(const uint8_t *p) {
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint32_t be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static int read_at(IcoReader *r, uint64_t off, void *dst, size_t n) {
    if (off > r->file_size || (uint64_t)n > r->file_size - off) {
        return -1;
    }
    uint8_t *out = (uint8_t *)dst;
    size_t got = 0;
    while (got < n) {
        ssize_t k = pread(r->fd, out + got, n - got, (off_t)(off + got));
        if (k <= 0) {
            return -1;
        }
        got += (size_t)k;
    }
    return 0;
}

int ico_open(IcoReader *r, const char *path) {
    memset(r, 0, sizeof(*r));
    r->fd = open(path, O_RDONLY);
    if (r->fd < 0) {
        return -1;
    }
    struct stat st;
    if (fstat(r->fd, &st) != 0 || st.st_size < 0) {
        close(r->fd);
        r->fd = -1;
        return -1;
    }
    r->file_size = (uint64_t)st.st_size;
    return 0;
}

void ico_close(IcoReader *r) {
    if (r->fd >= 0) {
        close(r->fd);
        r->fd = -1;
    }
}

void ico_read_header(IcoReader *r, IcoHeader *h) {
    memset(h, 0, sizeof(*h));
    h->file_size = r->file_size;
    uint8_t b[6];
    if (read_at(r, 0, b, 6) != 0) {
        h->header_truncated = 1;
        add_error(h->errors, &h->n_errors, r->file_size,
                  "TRUNCATED_HEADER",
                  "file is smaller than the 6-byte icon directory header");
        return;
    }
    h->type_raw = le16(b + 2);
    h->count = le16(b + 4);
    if (le16(b) != 0) {
        add_error(h->errors, &h->n_errors, 0,
                  "BAD_RESERVED", "reserved field must be 0");
    }
    if (h->type_raw != 1 && h->type_raw != 2) {
        add_error(h->errors, &h->n_errors, 2,
                  "BAD_TYPE", "type must be 1 (ICO) or 2 (CUR)");
    }
    uint64_t dir_end = 6 + (uint64_t)h->count * 16;
    if (dir_end > r->file_size) {
        add_error(h->errors, &h->n_errors, r->file_size,
                  "DIRECTORY_TRUNCATED",
                  "directory extends past end of file");
    }
}

static int dib_size_valid(uint32_t d) {
    return d == 12 || d == 40 || d == 52 || d == 56 || d == 108 || d == 124;
}

static void png_check(IcoReader *r, IcoEntry *e) {
    uint64_t base = e->offset;
    uint64_t limit = base + (uint64_t)e->size;
    uint64_t p = base + 8; /* signature already matched */
    for (;;) {
        if (p + 8 > limit) {
            if (p == limit) {
                add_error(e->errors, &e->n_errors, p,
                          "PNG_NO_IEND",
                          "png IEND chunk not found within image data");
            } else {
                add_error(e->errors, &e->n_errors, p,
                          "TRUNCATED_PNG",
                          "partial png chunk header at end of image data");
            }
            return;
        }
        uint8_t ch[8];
        if (read_at(r, p, ch, 8) != 0) {
            add_error(e->errors, &e->n_errors, p,
                      "TRUNCATED_PNG", "png chunk header is unreadable");
            return;
        }
        uint32_t len = be32(ch);
        uint64_t cend = p + 12 + (uint64_t)len;
        if (cend > limit) {
            add_error(e->errors, &e->n_errors, p,
                      "TRUNCATED_PNG", "png chunk overruns image data");
            return;
        }
        if (memcmp(ch + 4, "IHDR", 4) == 0) {
            if (len != 13) {
                add_error(e->errors, &e->n_errors, p,
                          "PNG_BAD_IHDR", "png IHDR chunk length is not 13");
                return;
            }
            uint8_t ihdr[13];
            if (read_at(r, p + 8, ihdr, 13) != 0) {
                add_error(e->errors, &e->n_errors, p,
                          "TRUNCATED_PNG", "png IHDR data is unreadable");
                return;
            }
            e->has_image_dims = 1;
            e->image_width = be32(ihdr);
            e->image_height = be32(ihdr + 4);
            uint32_t depth = ihdr[8];
            uint32_t ct = ihdr[9];
            uint32_t samples = 0;
            switch (ct) {
            case 0: samples = 1; break;
            case 2: samples = 3; break;
            case 3: samples = 1; break;
            case 4: samples = 2; break;
            case 6: samples = 4; break;
            default: samples = 0; break;
            }
            if (samples != 0) {
                e->has_bit_depth = 1;
                e->bit_depth = depth * samples;
            }
        } else if (memcmp(ch + 4, "IEND", 4) == 0) {
            return;
        }
        p = cend;
    }
}

static void bmp_check(IcoEntry *e, const uint8_t *head,
                      size_t n) {
    uint32_t d = le32(head);
    if (n < 16) {
        add_error(e->errors, &e->n_errors,
                  (uint64_t)e->offset + e->size,
                  "BMP_HEADER_TRUNCATED",
                  "bitmap info header extends past image data");
        return;
    }
    e->has_bit_depth = 1;
    e->has_image_dims = 1;
    if (d == 12) {
        /* BITMAPCOREHEADER: u16 width/height, bitcount at 10 */
        e->bit_depth = le16(head + 10);
        e->image_width = le16(head + 4);
        e->image_height = (uint32_t)(le16(head + 6) / 2);
    } else {
        e->bit_depth = le16(head + 14);
        e->image_width = le32(head + 4);
        e->image_height = (uint32_t)((int32_t)le32(head + 8) / 2);
    }
}

static void probe_image(IcoReader *r, IcoEntry *e) {
    static const uint8_t png_sig[8] =
        {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    uint8_t head[16];
    size_t n = e->size < 16 ? e->size : 16;
    if (read_at(r, e->offset, head, n) != 0) {
        e->image_type = ICO_IMG_UNKNOWN;
        add_error(e->errors, &e->n_errors, e->offset,
                  "IMAGE_UNREADABLE", "image data could not be read");
        return;
    }
    if (n >= 8 && memcmp(head, png_sig, 8) == 0) {
        e->image_type = ICO_IMG_PNG;
        png_check(r, e);
        return;
    }
    if (n >= 4 && dib_size_valid(le32(head))) {
        e->image_type = ICO_IMG_BMP;
        bmp_check(e, head, n);
        return;
    }
    e->image_type = ICO_IMG_UNKNOWN;
    add_error(e->errors, &e->n_errors, e->offset,
              "UNKNOWN_IMAGE_TYPE", "image data is neither PNG nor DIB");
}

void ico_read_entry(IcoReader *r, uint32_t index,
                    IcoEntry *e) {
    memset(e, 0, sizeof(*e));
    e->index = index;
    e->image_type = ICO_IMG_NONE;
    uint64_t rec = 6 + (uint64_t)index * 16;
    uint8_t b[16];
    memset(b, 0, sizeof(b));
    if (rec + 16 > r->file_size) {
        uint64_t avail = rec < r->file_size ? r->file_size - rec : 0;
        if (avail > 0) {
            read_at(r, rec, b, (size_t)avail);
        }
        e->width_raw = b[0];
        e->height_raw = b[1];
        e->color_count = b[2];
        e->reserved = b[3];
        e->planes_or_hotspot_x = le16(b + 4);
        e->bitcount_or_hotspot_y = le16(b + 6);
        e->size = le32(b + 8);
        e->offset = le32(b + 12);
        add_error(e->errors, &e->n_errors, rec,
                  "TRUNCATED_ENTRY",
                  "directory entry extends past end of file");
        return;
    }
    if (read_at(r, rec, b, 16) != 0) {
        add_error(e->errors, &e->n_errors, rec,
                  "ENTRY_UNREADABLE", "directory entry could not be read");
        return;
    }
    e->width_raw = b[0];
    e->height_raw = b[1];
    e->color_count = b[2];
    e->reserved = b[3];
    e->planes_or_hotspot_x = le16(b + 4);
    e->bitcount_or_hotspot_y = le16(b + 6);
    e->size = le32(b + 8);
    e->offset = le32(b + 12);
    if (e->reserved != 0) {
        add_error(e->errors, &e->n_errors, rec + 3,
                  "ENTRY_RESERVED_NONZERO", "entry reserved byte must be 0");
    }
    if (e->size == 0) {
        add_error(e->errors, &e->n_errors, rec + 8,
                  "EMPTY_IMAGE", "image data size is 0");
        return;
    }
    if ((int32_t)e->offset < 0) {
        add_error(e->errors, &e->n_errors, rec + 12,
                  "NEGATIVE_OFFSET",
                  "image offset is negative when read as int32");
        return;
    }
    uint64_t end = (uint64_t)e->offset + e->size;
    if (end > r->file_size) {
        add_error(e->errors, &e->n_errors, rec + 12,
                  "RANGE_OVERFLOW",
                  "image data range extends past end of file");
        return;
    }
    probe_image(r, e);
}
